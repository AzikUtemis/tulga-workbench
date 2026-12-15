"""
Tulga AI Workbench — Этап 3A: Персистентная база чатов SQLite и трехфакторная
эпизодическая память с полнотекстовым поиском FTS5 (без тяжелых ORM).

Таблицы:
- chats: метаданные, досье персонажа, режим модели и mood_state_json.
- messages: история сообщений с метриками TTFT, TPS и активными весами LoRA.
- episodes + episodes_fts (FTS5): важные эпизоды/факты диалога.
- reflections: долгосрочные обобщения стиля общения, сарказма и отношений.
"""

import re
import math
import json
import uuid
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "tulga_history.db"

DEFAULT_MOOD_STATE: dict[str, Any] = {
    "mood": "нейтральный",
    "trust": 50,
    "sarcasm_detected": False,
    "subtext_note": "Диалог только начался.",
    "relationship_stage": "знакомство",
    "last_reflection_msg_count": 0,
}

STATIC_ROLEPLAY_RULES = (
    "Отвечай строго от первого лица в характере и эмоциях своего персонажа, "
    "без вежливых клише ИИ-ассистента (\"спасибо за вопрос\", \"я понимаю ваше желание\", \"я не могу помочь\"). "
    "Отвечай на том же языке, на котором написана последняя реплика собеседника. "
    "Пиши живо и лаконично (2–4 законченных предложения)."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def encode_vector(vec: np.ndarray | bytes | None) -> bytes | None:
    """Кодирует 1D numpy float32-вектор в компактный BLOB для хранения в SQLite."""
    if vec is None:
        return None
    if isinstance(vec, (bytes, bytearray, memoryview)):
        return bytes(vec)
    arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float32).ravel())
    if arr.size == 0:
        return None
    return arr.tobytes()


def decode_vector(blob: bytes | bytearray | memoryview | np.ndarray | None, dim: int = 0) -> np.ndarray | None:
    """Декодирует BLOB из SQLite обратно в 1D np.float32 вектор."""
    if blob is None:
        return None
    if isinstance(blob, np.ndarray):
        arr = np.asarray(blob, dtype=np.float32).ravel()
    else:
        raw = bytes(blob)
        if not raw or (len(raw) % 4 != 0):
            return None
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    if dim > 0 and arr.shape[0] != dim:
        return None
    return arr


@contextmanager
def _connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    path = _resolve_db_path(db_path)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Создает таблицы SQLite и виртуальный индекс FTS5 при первом обращении."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                character_name TEXT NOT NULL DEFAULT '',
                universe TEXT NOT NULL DEFAULT '',
                system_prompt TEXT NOT NULL DEFAULT '',
                model_mode TEXT NOT NULL DEFAULT 'llama_multi_lora',
                mood_state_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                model_used TEXT NOT NULL DEFAULT '',
                lora_weights_json TEXT NOT NULL DEFAULT '{}',
                ttft_ms REAL NOT NULL DEFAULT 0.0,
                tps REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id, id);

            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                importance INTEGER NOT NULL DEFAULT 5,
                start_msg_id INTEGER NOT NULL DEFAULT 0,
                end_msg_id INTEGER NOT NULL DEFAULT 0,
                keywords TEXT NOT NULL DEFAULT '',
                embedding BLOB,
                embedding_dim INTEGER NOT NULL DEFAULT 0,
                embedding_model TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_episodes_chat_id ON episodes(chat_id, id);

            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                summary,
                keywords,
                content='episodes',
                content_rowid='id',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                INSERT INTO episodes_fts(rowid, summary, keywords)
                VALUES (new.id, new.summary, new.keywords);
            END;

            CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                INSERT INTO episodes_fts(episodes_fts, rowid, summary, keywords)
                VALUES ('delete', old.id, old.summary, old.keywords);
            END;

            CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE ON episodes BEGIN
                INSERT INTO episodes_fts(episodes_fts, rowid, summary, keywords)
                VALUES ('delete', old.id, old.summary, old.keywords);
                INSERT INTO episodes_fts(rowid, summary, keywords)
                VALUES (new.id, new.summary, new.keywords);
            END;

            CREATE TABLE IF NOT EXISTS reflections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                insight TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'relationship',
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_reflections_chat_id ON reflections(chat_id, id);

            CREATE TABLE IF NOT EXISTS dpo_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                message_id INTEGER NOT NULL UNIQUE,
                rating TEXT NOT NULL,
                hint TEXT DEFAULT '',
                rejected_text TEXT DEFAULT '',
                chosen_text TEXT DEFAULT '',
                applied_to_chat INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_dpo_feedback_chat_id ON dpo_feedback(chat_id, message_id);
            """
        )

        # Мягкая миграция для уже существующих БД (data/tulga_history.db):
        # добавляем колонки эмбеддингов, если их еще нет.
        ep_cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(episodes)").fetchall()
        }
        if "embedding" not in ep_cols:
            conn.execute("ALTER TABLE episodes ADD COLUMN embedding BLOB")
        if "embedding_dim" not in ep_cols:
            conn.execute("ALTER TABLE episodes ADD COLUMN embedding_dim INTEGER DEFAULT 0")
        if "embedding_model" not in ep_cols:
            conn.execute("ALTER TABLE episodes ADD COLUMN embedding_model TEXT DEFAULT ''")


def _row_to_chat_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        mood = json.loads(d.get("mood_state_json") or "{}")
    except json.JSONDecodeError:
        mood = dict(DEFAULT_MOOD_STATE)
    merged_mood = dict(DEFAULT_MOOD_STATE)
    merged_mood.update(mood)
    d["mood_state"] = merged_mood
    return d


def _row_to_msg_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["lora_weights"] = json.loads(d.get("lora_weights_json") or "{}")
    except json.JSONDecodeError:
        d["lora_weights"] = {}

    if "dpo_rating" in d:
        dpo_rating = d.pop("dpo_rating")
        dpo_chosen = d.pop("dpo_chosen_text", "") or ""
        dpo_hint = d.pop("dpo_hint", "") or ""
        dpo_applied = bool(d.pop("dpo_applied_to_chat", 0))
        if dpo_rating is not None:
            d["dpo_feedback"] = {
                "rating": dpo_rating,
                "chosen_text": dpo_chosen,
                "hint": dpo_hint,
                "applied_to_chat": dpo_applied,
            }
        else:
            d["dpo_feedback"] = None
    return d


def create_chat(
    title: str = "Новый диалог",
    character_name: str = "",
    universe: str = "",
    system_prompt: str = "",
    model_mode: str = "llama_multi_lora",
    mood_state: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Создает новый чат в SQLite и возвращает его полную запись."""
    init_db(db_path)
    chat_id = uuid.uuid4().hex[:12]
    now = _utc_now_iso()
    state = dict(DEFAULT_MOOD_STATE)
    if mood_state:
        state.update(mood_state)

    clean_title = (title or "").strip() or (character_name.strip() if character_name else "Новый диалог")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chats(id, title, character_name, universe, system_prompt, model_mode, mood_state_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_id,
                clean_title,
                (character_name or "").strip(),
                (universe or "").strip(),
                (system_prompt or "").strip(),
                (model_mode or "llama_multi_lora").strip(),
                json.dumps(state, ensure_ascii=False),
                now,
                now,
            ),
        )
    return get_chat(chat_id, db_path=db_path)  # type: ignore[return-value]


def list_chats(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Возвращает список всех чатов, отсортированный по времени последнего обновления."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.*, COUNT(m.id) AS message_count
            FROM chats c
            LEFT JOIN messages m ON m.chat_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC
            """
        ).fetchall()
    return [_row_to_chat_dict(r) for r in rows]


def get_chat_messages(chat_id: str, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Возвращает все сообщения чата с присоединенным DPO-фидбэком (LEFT JOIN dpo_feedback)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        msg_rows = conn.execute(
            """
            SELECT m.*,
                   d.rating AS dpo_rating,
                   d.chosen_text AS dpo_chosen_text,
                   d.hint AS dpo_hint,
                   d.applied_to_chat AS dpo_applied_to_chat
            FROM messages m
            LEFT JOIN dpo_feedback d ON d.message_id = m.id
            WHERE m.chat_id = ?
            ORDER BY m.id ASC
            """,
            (chat_id,),
        ).fetchall()
    return [_row_to_msg_dict(m) for m in msg_rows]


def get_chat(chat_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Возвращает метаданные чата и все его сообщения (включая dpo_feedback)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None:
            return None

    chat_dict = _row_to_chat_dict(row)
    chat_dict["messages"] = get_chat_messages(chat_id, db_path=db_path)
    return chat_dict


def update_chat_fields(
    chat_id: str,
    title: str | None = None,
    system_prompt: str | None = None,
    model_mode: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Обновляет базовые поля чата и updated_at."""
    init_db(db_path)
    updates = ["updated_at = ?"]
    params: list[Any] = [_utc_now_iso()]
    if title is not None:
        updates.append("title = ?")
        params.append(title.strip())
    if system_prompt is not None:
        updates.append("system_prompt = ?")
        params.append(system_prompt.strip())
    if model_mode is not None:
        updates.append("model_mode = ?")
        params.append(model_mode.strip())
    params.append(chat_id)

    with _connect(db_path) as conn:
        conn.execute(f"UPDATE chats SET {', '.join(updates)} WHERE id = ?", params)


def update_mood_state(
    chat_id: str,
    mood_patch: dict[str, Any],
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Обновляет mood_state_json чата, сохраняя существующие поля (например, last_reflection_msg_count)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT mood_state_json FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None:
            return None
        try:
            current = json.loads(row["mood_state_json"] or "{}")
        except json.JSONDecodeError:
            current = {}
        merged = dict(DEFAULT_MOOD_STATE)
        merged.update(current)
        merged.update(mood_patch)
        if "trust" in merged:
            merged["trust"] = max(0, min(100, int(merged["trust"])))
        conn.execute(
            "UPDATE chats SET mood_state_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(merged, ensure_ascii=False), _utc_now_iso(), chat_id),
        )
        return merged


def delete_chat(chat_id: str, db_path: str | Path | None = None) -> bool:
    """Удаляет чат и все связанные сообщения, эпизоды (с синхронизацией FTS5) и рефлексии."""
    init_db(db_path)
    with _connect(db_path) as conn:
        existing = conn.execute("SELECT id FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if existing is None:
            return False
        # Явно удаляем episodes и dpo_feedback, чтобы AFTER DELETE триггер гарантированно очистил episodes_fts
        conn.execute("DELETE FROM dpo_feedback WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM episodes WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM reflections WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return True


def save_dpo_feedback(
    chat_id: str,
    message_id: int,
    rating: str,
    hint: str = "",
    rejected_text: str = "",
    chosen_text: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Сохраняет или обновляет DPO-фидбэк по message_id (ON CONFLICT(message_id) DO UPDATE),
    не плодя дубликаты и сохраняя исходный rejected_text при повторном исправлении.
    """
    init_db(db_path)
    now = _utc_now_iso()
    clean_rating = (rating or "down").strip().lower()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO dpo_feedback(
                chat_id, message_id, rating, hint, rejected_text, chosen_text, applied_to_chat, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT(message_id) DO UPDATE SET
                rating = excluded.rating,
                hint = excluded.hint,
                rejected_text = CASE
                    WHEN dpo_feedback.rejected_text != '' THEN dpo_feedback.rejected_text
                    ELSE excluded.rejected_text
                END,
                chosen_text = excluded.chosen_text,
                applied_to_chat = 0,
                created_at = excluded.created_at
            """,
            (
                chat_id,
                int(message_id),
                clean_rating,
                (hint or "").strip(),
                rejected_text or "",
                chosen_text or "",
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM dpo_feedback WHERE message_id = ?",
            (int(message_id),),
        ).fetchone()
    return dict(row) if row is not None else {}


def apply_chosen_to_message(
    chat_id: str,
    message_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """
    Заменяет текст сообщения ассистента на эталонный chosen_text и помечает applied_to_chat = 1.
    КРИТИЧНО: поле dpo_feedback.rejected_text НЕ изменяется, сохраняя исходную ошибку для DPO.
    """
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, chosen_text, rejected_text
            FROM dpo_feedback
            WHERE chat_id = ? AND message_id = ?
            """,
            (chat_id, int(message_id)),
        ).fetchone()
        if row is None or not (row["chosen_text"] or "").strip():
            return None

        chosen_text = row["chosen_text"]
        cur = conn.execute(
            "UPDATE messages SET content = ? WHERE id = ? AND chat_id = ?",
            (chosen_text, int(message_id), chat_id),
        )
        if cur.rowcount == 0:
            return None

        conn.execute(
            "UPDATE dpo_feedback SET applied_to_chat = 1 WHERE chat_id = ? AND message_id = ?",
            (chat_id, int(message_id)),
        )
        conn.execute(
            "UPDATE chats SET updated_at = ? WHERE id = ?",
            (_utc_now_iso(), chat_id),
        )

    return {
        "chat_id": chat_id,
        "message_id": int(message_id),
        "new_content": chosen_text,
        "applied_to_chat": True,
    }


def clone_chat(chat_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Создает точную ветку (клон) чата вместе с сообщениями, эпизодами и рефлексиями."""
    init_db(db_path)
    with _connect(db_path) as conn:
        src_chat = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if src_chat is None:
            return None

        new_chat_id = uuid.uuid4().hex[:12]
        now = _utc_now_iso()
        new_title = f"{src_chat['title']} (ветка)"

        conn.execute(
            """
            INSERT INTO chats(id, title, character_name, universe, system_prompt, model_mode, mood_state_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_chat_id,
                new_title,
                src_chat["character_name"],
                src_chat["universe"],
                src_chat["system_prompt"],
                src_chat["model_mode"],
                src_chat["mood_state_json"],
                now,
                now,
            ),
        )

        # Копируем сообщения и запоминаем карту старый_id -> новый_id для корректного пересчета эпизодов
        msg_id_map: dict[int, int] = {}
        msg_rows = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY id ASC",
            (chat_id,),
        ).fetchall()
        for m in msg_rows:
            cur = conn.execute(
                """
                INSERT INTO messages(chat_id, role, content, model_used, lora_weights_json, ttft_ms, tps, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_chat_id,
                    m["role"],
                    m["content"],
                    m["model_used"],
                    m["lora_weights_json"],
                    m["ttft_ms"],
                    m["tps"],
                    m["created_at"],
                ),
            )
            msg_id_map[int(m["id"])] = int(cur.lastrowid)

        ep_rows = conn.execute(
            "SELECT * FROM episodes WHERE chat_id = ? ORDER BY id ASC",
            (chat_id,),
        ).fetchall()
        for ep in ep_rows:
            new_start = msg_id_map.get(int(ep["start_msg_id"]), 0)
            new_end = msg_id_map.get(int(ep["end_msg_id"]), 0)
            conn.execute(
                """
                INSERT INTO episodes(chat_id, summary, importance, start_msg_id, end_msg_id, keywords, embedding, embedding_dim, embedding_model, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_chat_id,
                    ep["summary"],
                    ep["importance"],
                    new_start,
                    new_end,
                    ep["keywords"],
                    ep["embedding"],
                    int(ep["embedding_dim"] or 0),
                    str(ep["embedding_model"] or ""),
                    ep["created_at"],
                ),
            )

        ref_rows = conn.execute(
            "SELECT * FROM reflections WHERE chat_id = ? ORDER BY id ASC",
            (chat_id,),
        ).fetchall()
        for ref in ref_rows:
            conn.execute(
                """
                INSERT INTO reflections(chat_id, insight, category, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (new_chat_id, ref["insight"], ref["category"], ref["created_at"]),
            )

    return get_chat(new_chat_id, db_path=db_path)


def add_message(
    chat_id: str,
    role: str,
    content: str,
    model_used: str = "",
    lora_weights: dict[str, float] | None = None,
    ttft_ms: float = 0.0,
    tps: float = 0.0,
    db_path: str | Path | None = None,
) -> int:
    """Добавляет сообщение в чат и возвращает его ID."""
    init_db(db_path)
    now = _utc_now_iso()
    weights_json = json.dumps(lora_weights or {}, ensure_ascii=False)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO messages(chat_id, role, content, model_used, lora_weights_json, ttft_ms, tps, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (chat_id, role, content, model_used, weights_json, float(ttft_ms), float(tps), now),
        )
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        return int(cur.lastrowid)


def get_message(msg_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Возвращает одно сообщение по ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
    return _row_to_msg_dict(row) if row is not None else None


def get_recent_messages(
    chat_id: str,
    limit: int = 8,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Возвращает последние `limit` сообщений чата в хронологическом порядке (от старых к новым)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, int(limit)),
        ).fetchall()
    return [_row_to_msg_dict(r) for r in reversed(rows)]


def count_messages(chat_id: str, db_path: str | Path | None = None) -> int:
    """Возвращает общее число сообщений в чате."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM messages WHERE chat_id = ?", (chat_id,)).fetchone()
    return int(row["cnt"]) if row else 0


def add_episode(
    chat_id: str,
    summary: str,
    importance: int,
    start_msg_id: int,
    end_msg_id: int,
    keywords: str = "",
    created_at: str | None = None,
    embedding: bytes | np.ndarray | None = None,
    embedding_dim: int = 0,
    embedding_model: str = "",
    db_path: str | Path | None = None,
) -> int:
    """Добавляет эпизод в SQLite (триггер автоматически индексирует его в episodes_fts)."""
    init_db(db_path)
    imp_clamped = max(1, min(10, int(importance)))
    now = created_at or _utc_now_iso()

    emb_blob = encode_vector(embedding)
    emb_dim = int(embedding_dim)
    if emb_blob is not None and emb_dim <= 0:
        emb_dim = len(emb_blob) // 4
    emb_model = (embedding_model or "").strip() if emb_blob is not None else ""

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO episodes(chat_id, summary, importance, start_msg_id, end_msg_id, keywords, embedding, embedding_dim, embedding_model, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_id,
                summary.strip(),
                imp_clamped,
                int(start_msg_id),
                int(end_msg_id),
                keywords.strip(),
                emb_blob,
                emb_dim,
                emb_model,
                now,
            ),
        )
        return int(cur.lastrowid)


save_episode = add_episode


def add_reflection(
    chat_id: str,
    insight: str,
    category: str = "relationship",
    db_path: str | Path | None = None,
) -> int:
    """Сохраняет долгосрочную рефлексию в таблицу reflections."""
    init_db(db_path)
    allowed = {"sarcasm_style", "relationship", "slang", "lore"}
    cat = category if category in allowed else "relationship"
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO reflections(chat_id, insight, category, created_at) VALUES (?, ?, ?, ?)",
            (chat_id, insight.strip(), cat, _utc_now_iso()),
        )
        return int(cur.lastrowid)


def get_chat_memory(chat_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Возвращает полное состояние памяти чата: mood_state, episodes и reflections."""
    init_db(db_path)
    with _connect(db_path) as conn:
        chat_row = conn.execute("SELECT mood_state_json FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if chat_row is None:
            return None
        ep_rows = conn.execute(
            "SELECT * FROM episodes WHERE chat_id = ? ORDER BY id DESC",
            (chat_id,),
        ).fetchall()
        ref_rows = conn.execute(
            "SELECT * FROM reflections WHERE chat_id = ? ORDER BY id DESC",
            (chat_id,),
        ).fetchall()

    try:
        mood = json.loads(chat_row["mood_state_json"] or "{}")
    except json.JSONDecodeError:
        mood = {}
    merged_mood = dict(DEFAULT_MOOD_STATE)
    merged_mood.update(mood)

    clean_eps: list[dict[str, Any]] = []
    for r in ep_rows:
        ep_dict = dict(r)
        raw_blob = ep_dict.pop("embedding", None)
        ep_dict["has_embedding"] = raw_blob is not None and len(raw_blob) > 0
        clean_eps.append(ep_dict)

    return {
        "mood_state": merged_mood,
        "episodes": clean_eps,
        "reflections": [dict(r) for r in ref_rows],
    }


def _tokenize_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Zа-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ0-9]+", (text or "").lower()) if len(w) >= 2]


def _lexical_relevance(query_tokens: list[str], target_text: str) -> float:
    """Лексическая/префиксная релевантность [0.0, 1.0], устойчивая к падежам RU/KZ."""
    if not query_tokens or not target_text:
        return 0.0
    target_tokens = _tokenize_words(target_text)
    if not target_tokens:
        return 0.0

    matched = 0.0
    for qt in set(query_tokens):
        stem = qt[:4] if len(qt) >= 5 else qt
        if any(tt == qt for tt in target_tokens):
            matched += 1.0
        elif len(stem) >= 3 and any(tt.startswith(stem) or qt.startswith(tt[:4]) for tt in target_tokens if len(tt) >= 3):
            matched += 0.75

    return min(1.0, matched / max(len(set(query_tokens)), 1))


def _resolve_min_recent_id(
    conn: sqlite3.Connection,
    chat_id: str,
    exclude_msg_ids: set[int] | list[int] | None = None,
    exclude_recent_window: int = 8,
) -> tuple[int | None, set[int]]:
    """Вычисляет границу активного окна сообщений, за пределами которого лежат архивные эпизоды."""
    exclude_set: set[int] = set()
    if exclude_msg_ids is not None:
        exclude_set = {int(x) for x in exclude_msg_ids}
        if exclude_set:
            return min(exclude_set), exclude_set
        return None, exclude_set

    if exclude_recent_window > 0:
        win_rows = conn.execute(
            "SELECT id FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, int(exclude_recent_window)),
        ).fetchall()
        if win_rows:
            exclude_set = {int(r["id"]) for r in win_rows}
            return min(exclude_set), exclude_set
    return None, exclude_set


def has_archived_episodes(
    chat_id: str,
    exclude_msg_ids: set[int] | list[int] | None = None,
    exclude_recent_window: int = 8,
    db_path: str | Path | None = None,
) -> bool:
    """
    Gated Retrieval: мгновенная проверка (<0.1 ms), есть ли у чата хотя бы один
    архивный эпизод за пределами текущего скользящего окна сообщений.
    Если нет — вычисление эмбеддинга запроса пропускается (0 ms оверхеда).
    """
    init_db(db_path)
    with _connect(db_path) as conn:
        min_recent_id, exclude_set = _resolve_min_recent_id(
            conn, chat_id, exclude_msg_ids=exclude_msg_ids, exclude_recent_window=exclude_recent_window
        )
        if min_recent_id is not None:
            row = conn.execute(
                "SELECT 1 FROM episodes WHERE chat_id = ? AND end_msg_id < ? LIMIT 1",
                (chat_id, int(min_recent_id)),
            ).fetchone()
            return row is not None

        if exclude_set:
            placeholders = ",".join("?" for _ in exclude_set)
            row = conn.execute(
                f"SELECT 1 FROM episodes WHERE chat_id = ? AND end_msg_id NOT IN ({placeholders}) LIMIT 1",
                [chat_id, *sorted(exclude_set)],
            ).fetchone()
            return row is not None

        row = conn.execute(
            "SELECT 1 FROM episodes WHERE chat_id = ? LIMIT 1",
            (chat_id,),
        ).fetchone()
        return row is not None


def retrieve_episodic_memory(
    chat_id: str,
    query: str,
    top_k: int = 3,
    exclude_recent_window: int = 8,
    exclude_msg_ids: set[int] | list[int] | None = None,
    query_embedding: np.ndarray | bytes | None = None,
    query_embedding_model: str = "",
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Гибридный поиск архивных эпизодов (FTS5 BM25 + Dense Vector CosSim -> RRF k=60)
    с трехфакторным итоговым скорингом:
        rrf(e) = 1/(60 + rank_bm25(e)) + 1/(60 + rank_vec(e)), нормализованный к [0, 1] через 2/61
        final_score = 0.25 * recency + 0.35 * (importance / 10) + 0.40 * rrf_norm

    Эпизоды внутри текущего скользящего окна сообщений исключаются.
    Для каждого отобранного эпизода подгружаются соседние сообщения (start_msg_id - 2 .. end_msg_id + 2).
    """
    init_db(db_path)
    rrf_k = 60.0
    max_rrf = 2.0 / (rrf_k + 1.0)

    q_vec = decode_vector(query_embedding)
    if q_vec is not None:
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12:
            q_vec = (q_vec / q_norm).astype(np.float32, copy=False)
        else:
            q_vec = None
    clean_q_model = (query_embedding_model or "").strip()

    with _connect(db_path) as conn:
        ep_rows = conn.execute(
            "SELECT * FROM episodes WHERE chat_id = ? ORDER BY id ASC",
            (chat_id,),
        ).fetchall()
        if not ep_rows:
            return []

        max_msg_row = conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS max_id FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        latest_msg_id = int(max_msg_row["max_id"]) if max_msg_row else 0

        min_recent_id, exclude_set = _resolve_min_recent_id(
            conn, chat_id, exclude_msg_ids=exclude_msg_ids, exclude_recent_window=exclude_recent_window
        )

        # Отбираем только архивные эпизоды (строго за пределами текущего окна)
        archived_eps: list[dict[str, Any]] = []
        archived_ids: set[int] = set()
        for row in ep_rows:
            ep = dict(row)
            end_msg_id = int(ep.get("end_msg_id") or 0)
            if min_recent_id is not None and end_msg_id >= min_recent_id:
                continue
            if exclude_set and end_msg_id in exclude_set:
                continue
            archived_eps.append(ep)
            archived_ids.add(int(ep["id"]))

        if not archived_eps:
            return []

        # 1) Лексический кандидатный список: SQLite FTS5 BM25
        query_tokens = _tokenize_words(query)
        bm25_ranks: dict[int, int] = {}
        if query_tokens:
            fts_terms = []
            for tok in dict.fromkeys(query_tokens):
                stem = tok[:5] if len(tok) > 5 else tok
                fts_terms.append(f"{stem}*")
            fts_query = " OR ".join(fts_terms[:12])
            try:
                fts_rows = conn.execute(
                    """
                    SELECT e.id, bm25(episodes_fts) AS rank_score
                    FROM episodes_fts
                    JOIN episodes e ON e.id = episodes_fts.rowid
                    WHERE episodes_fts MATCH ? AND e.chat_id = ?
                    ORDER BY rank_score ASC
                    """,
                    (fts_query, chat_id),
                ).fetchall()
                rank_pos = 1
                for fr in fts_rows:
                    eid = int(fr["id"])
                    if eid in archived_ids:
                        bm25_ranks[eid] = rank_pos
                        rank_pos += 1
            except sqlite3.OperationalError:
                pass

        # 2) Векторный кандидатный список: косинусное сходство (np.dot по L2-нормированным векторам)
        vec_sims: dict[int, float] = {}
        vec_ranks: dict[int, int] = {}
        if q_vec is not None:
            q_dim = int(q_vec.shape[0])
            eligible_sims: list[tuple[int, float]] = []
            for ep in archived_eps:
                eid = int(ep["id"])
                ep_model = str(ep.get("embedding_model") or "").strip()
                if clean_q_model and ep_model and ep_model != clean_q_model:
                    continue
                if clean_q_model and not ep_model:
                    continue
                ep_vec = decode_vector(ep.get("embedding"), dim=int(ep.get("embedding_dim") or 0))
                if ep_vec is None or ep_vec.shape[0] != q_dim:
                    continue
                ep_norm = float(np.linalg.norm(ep_vec))
                if ep_norm > 1e-12:
                    sim = float(np.dot(q_vec, ep_vec) / ep_norm)
                else:
                    sim = 0.0
                vec_sims[eid] = sim
                eligible_sims.append((eid, sim))

            if eligible_sims:
                eligible_sims.sort(key=lambda x: x[1], reverse=True)
                best_sim = eligible_sims[0][1]
                # Адаптивный порог отсечения шума: в RRF попадают только действительно семантически
                # близкие кандидаты (работает и для local_char_hash, и для gemini-embedding-001).
                if best_sim >= 0.15:
                    sim_cutoff = max(0.15, best_sim - 0.14)
                    vec_pool_limit = max(int(top_k) * 2, 5)
                    rank_pos = 1
                    for eid, sim in eligible_sims[:vec_pool_limit]:
                        if sim >= sim_cutoff:
                            vec_ranks[eid] = rank_pos
                            rank_pos += 1

        # 3) Reciprocal Rank Fusion (k=60) + 3-факторная формула Recency / Importance / RRF
        now_dt = datetime.now(timezone.utc)
        scored_episodes: list[dict[str, Any]] = []

        for ep in archived_eps:
            ep_id = int(ep["id"])
            importance = max(1, min(10, int(ep["importance"])))
            end_msg_id = int(ep["end_msg_id"] or 0)

            # Убираем сырой BLOB из возвращаемого словаря (JSON-совместимость)
            raw_emb = ep.pop("embedding", None)
            ep["has_embedding"] = raw_emb is not None and len(raw_emb) > 0

            # Recency: экспоненциальное затухание по шагу сообщений и по времени
            step_delta = max(0, latest_msg_id - end_msg_id) if latest_msg_id > 0 and end_msg_id > 0 else 0
            step_recency = math.exp(-0.08 * step_delta)
            try:
                ep_dt = datetime.fromisoformat(str(ep["created_at"]))
                if ep_dt.tzinfo is None:
                    ep_dt = ep_dt.replace(tzinfo=timezone.utc)
                age_hours = max(0.0, (now_dt - ep_dt).total_seconds() / 3600.0)
            except Exception:
                age_hours = 0.0
            time_recency = math.exp(-0.01 * age_hours)
            recency = round(step_recency * time_recency, 4)

            imp_norm = round(importance / 10.0, 4)

            r_bm25 = bm25_ranks.get(ep_id)
            r_vec = vec_ranks.get(ep_id)
            rrf_raw = 0.0
            if r_bm25 is not None:
                rrf_raw += 1.0 / (rrf_k + float(r_bm25))
            if r_vec is not None:
                rrf_raw += 1.0 / (rrf_k + float(r_vec))
            rrf_norm = round(min(1.0, rrf_raw / max_rrf), 4)

            final_score = round(0.25 * recency + 0.35 * imp_norm + 0.40 * rrf_norm, 4)

            ep["bm25_rank"] = r_bm25
            ep["vec_rank"] = r_vec
            ep["vec_sim"] = round(float(vec_sims.get(ep_id, 0.0)), 4)
            ep["rrf_score"] = rrf_norm
            ep["relevance"] = rrf_norm
            ep["recency"] = recency
            ep["final_score"] = final_score
            ep["score"] = final_score
            scored_episodes.append(ep)

        scored_episodes.sort(
            key=lambda x: (x["final_score"], x["rrf_score"], x["vec_sim"]),
            reverse=True,
        )
        selected = scored_episodes[:max(1, int(top_k))]

        # Подгружаем соседние сообщения (start_msg_id - 2 .. end_msg_id + 2) для каждого отобранного эпизода
        for ep in selected:
            s_id = int(ep.get("start_msg_id") or 0)
            e_id = int(ep.get("end_msg_id") or 0)
            if s_id > 0 and e_id >= s_id:
                low_id = max(1, s_id - 2)
                high_id = e_id + 2
                ctx_rows = conn.execute(
                    """
                    SELECT id, role, content, created_at
                    FROM messages
                    WHERE chat_id = ? AND id BETWEEN ? AND ?
                    ORDER BY id ASC
                    """,
                    (chat_id, low_id, high_id),
                ).fetchall()
                ep["context_messages"] = [dict(cr) for cr in ctx_rows]
            else:
                ep["context_messages"] = []

    return selected


def assemble_chat_context(
    chat_id: str,
    current_query: str,
    system_prompt_override: str | None = None,
    window_size: int = 8,
    top_k_episodes: int = 3,
    query_embedding: np.ndarray | bytes | None = None,
    query_embedding_model: str = "",
    db_path: str | Path | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """
    Собирает ChatML-сообщения с 100% сохранением префиксного KV-Cache в llama-server:
    1) messages[0] (system) СТРОГО СТАТИЧЕН на протяжении всего чата: только досье + STATIC_ROLEPLAY_RULES;
    2) Далее следует скользящее окно последних `window_size` (8) реплик без малейшего изменения текста user_i;
    3) Gated Retrieval: если архивных эпизодов за пределами окна нет, поиск не выполняется (0 ms оверхеда).
    4) Если есть старые эпизоды, рефлексии или явный подтекст/сарказм, они добавляются
       отдельным коротким `system`-сообщением прямо перед последним `user`-сообщением.
    Возвращает `(messages, retrieved_episodes)`.
    """
    init_db(db_path)
    chat = get_chat(chat_id, db_path=db_path)
    base_system = (system_prompt_override or "").strip()
    if not base_system and chat:
        base_system = (chat.get("system_prompt") or "").strip()

    static_sys_parts = [p for p in (base_system, STATIC_ROLEPLAY_RULES) if p]
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(static_sys_parts)}
    ]

    recent = get_recent_messages(chat_id, limit=window_size, db_path=db_path) if chat else []
    exclude_ids = {int(m["id"]) for m in recent}
    for m in recent:
        role = m["role"] if m["role"] in ("user", "assistant", "system") else "user"
        messages.append({"role": role, "content": m["content"]})

    clean_query = (current_query or "").strip()
    if clean_query:
        if not recent or recent[-1]["role"] != "user" or recent[-1]["content"].strip() != clean_query:
            messages.append({"role": "user", "content": clean_query})

    memory = get_chat_memory(chat_id, db_path=db_path) if chat else None
    episodes: list[dict[str, Any]] = []
    if chat and has_archived_episodes(chat_id, exclude_msg_ids=exclude_ids, db_path=db_path):
        episodes = retrieve_episodic_memory(
            chat_id,
            current_query,
            top_k=top_k_episodes,
            exclude_msg_ids=exclude_ids,
            query_embedding=query_embedding,
            query_embedding_model=query_embedding_model,
            db_path=db_path,
        )

    ignored_notes = {
        "",
        "Диалог только начался.",
        "Прямой диалог без скрытой иронии.",
    }
    dynamic_hints: list[str] = []
    if memory:
        mood = memory.get("mood_state", DEFAULT_MOOD_STATE)
        sarcasm_flag = bool(mood.get("sarcasm_detected"))
        note_val = (mood.get("subtext_note") or "").strip()
        if sarcasm_flag:
            dynamic_hints.append("Подтекст: собеседник иронизирует или дразнит.")
        if note_val and note_val not in ignored_notes:
            dynamic_hints.append(f"Подтекст: {note_val}")

        refs = memory.get("reflections", [])[:2]
        if refs:
            ref_txt = "; ".join(r["insight"] for r in refs if r.get("insight"))
            if ref_txt:
                dynamic_hints.append(f"Выводы о стиле собеседника: {ref_txt}")

    if episodes:
        ep_texts = [ep["summary"] for ep in episodes if ep.get("summary")]
        if ep_texts:
            dynamic_hints.append("Давние события этого диалога: " + " | ".join(ep_texts))

    if dynamic_hints:
        dyn_msg = {
            "role": "system",
            "content": "Внутренние воспоминания (учти незаметно, не упоминай цифры и не ломай роль):\n" + "\n".join(dynamic_hints),
        }
        inserted = False
        for idx in range(len(messages) - 1, 0, -1):
            if messages[idx]["role"] == "user":
                messages.insert(idx, dyn_msg)
                inserted = True
                break
        if not inserted:
            messages.append(dyn_msg)

    return messages, episodes
