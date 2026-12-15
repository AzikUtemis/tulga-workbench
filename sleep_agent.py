"""
Tulga AI Workbench — Этап 3A: Фоновый Sleep-Time Агент (рефлексии, эпизодическая память,
трекер сарказма/настроения) и сбор датасета DPO (data/experience_dpo.jsonl).

Особенности:
- Работает строго в фоне (asyncio.create_task / BackgroundTasks) ПОСЛЕ выдачи ответа,
  добавляя 0 мс к задержке TTFT/TPS пользователя.
- Использует Google Gemini API (gemini-2.5-flash) через urllib (0 МБ локальной VRAM),
  а при отсутствии ключа — быструю локальную эвристику на CPU.
- Автоматически санитизирует API-ключ, даже если пользователь вставил команду curl целиком.
"""

import os
import re
import json
import asyncio
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import embeddings
import memory_db

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DPO_PATH = PROJECT_ROOT / "data" / "experience_dpo.jsonl"

GEMINI_HTTP_TIMEOUT = 35
GEMINI_MODEL_CANDIDATES = (
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
)
_CACHED_GEMINI_MODEL: dict[str, str] = {}
_BLACKLISTED_404_MODELS: set[str] = set()


def sanitize_gemini_api_key(raw: str | None) -> str:
    """
    Очищает API-ключ Gemini от пробелов, переносов строк, кавычек.
    Если пользователь случайно вставил целую команду `curl ...` или URL,
    аккуратно извлекает сам токен (AIza... или AQ.... или key=/x-goog-api-key).
    """
    if not raw:
        return ""
    text = str(raw).strip()
    if not text:
        return ""

    # 1. Явный формат Google AI Studio ключей (AIza...) или новых токенов (AQ....)
    m_aiza = re.search(r"(AIza[0-9A-Za-z\-_]{20,})", text)
    if m_aiza:
        return m_aiza.group(1)

    m_aq = re.search(r"(AQ\.[0-9A-Za-z\-_=.]{18,})", text)
    if m_aq:
        return m_aq.group(1)

    # 2. Если передана команда curl или URL с параметром ?key=... или заголовком x-goog-api-key
    m_hdr = re.search(r"x-goog-api-key\s*[:=]\s*['\"]?([A-Za-z0-9\-_.=]{16,})['\"]?", text, re.IGNORECASE)
    if m_hdr:
        return m_hdr.group(1)

    m_q = re.search(r"[?&]key=([A-Za-z0-9\-_.=]{16,})", text, re.IGNORECASE)
    if m_q:
        return m_q.group(1)

    # 3. Обычная строка: убираем внешние кавычки, пробелы и переносы
    cleaned = re.sub(r"[\r\n\t\"'`]+", "", text).strip()
    if "curl " in cleaned.lower() or "http://" in cleaned.lower() or "https://" in cleaned.lower():
        return ""
    return cleaned


def resolve_gemini_api_key(raw: str | None = None) -> str:
    """Санитизирует переданный ключ или берет ключ из переменных окружения."""
    key = sanitize_gemini_api_key(raw)
    if key:
        return key
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_val = sanitize_gemini_api_key(os.environ.get(env_name, ""))
        if env_val:
            return env_val
    return ""


def _discover_flash_model(clean_key: str, exclude_models: set[str] | None = None) -> str:
    """
    Автообнаружение первой доступной flash-модели с поддержкой generateContent
    через GET /v1beta/models (с заголовком X-goog-api-key).
    Исключает модели, уже вернувшие HTTP 404 в текущем запуске.
    """
    excluded = set(_BLACKLISTED_404_MODELS)
    if exclude_models:
        excluded.update(exclude_models)

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "X-goog-api-key": clean_key,
                "Content-Type": "application/json",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=GEMINI_HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data.get("models", []):
            name = str(item.get("name", ""))
            methods = item.get("supportedGenerationMethods") or []
            short_name = name.split("/")[-1]
            if (
                "flash" in short_name.lower()
                and "generateContent" in methods
                and short_name not in excluded
            ):
                _CACHED_GEMINI_MODEL[clean_key] = short_name
                print(f"[Gemini API] Автообнаружена модель: {short_name}")
                return short_name
    except Exception as exc:
        print(f"[Gemini API] Ошибка автообнаружения моделей: {exc}")
    return ""


def call_gemini_text(
    api_key: str,
    user_prompt: str,
    system_instruction: str = "",
    temperature: float = 0.3,
    max_tokens: int = 350,
    json_mode: bool = False,
) -> str:
    """
    Прямой вызов Google Gemini API через urllib (0 МБ VRAM, timeout=35с).
    Передает ключ в заголовке X-goog-api-key, плавно переключается между
    gemini-flash-latest <-> gemini-flash-lite-latest при 503/таймаутах и
    исключает 404-модели при автообнаружении через /v1beta/models.
    """
    clean_key = resolve_gemini_api_key(api_key)
    if not clean_key:
        return ""

    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": user_prompt.strip()}]}],
        "generationConfig": gen_cfg,
    }
    if system_instruction.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_instruction.strip()}]}

    data_bytes = json.dumps(payload).encode("utf-8")

    # Порядок перебора: сначала кэшированная модель (если не в 404-блэклисте), затем алиасы
    models_to_try: list[str] = []
    cached = _CACHED_GEMINI_MODEL.get(clean_key)
    if cached and cached not in _BLACKLISTED_404_MODELS:
        models_to_try.append(cached)
    for m in GEMINI_MODEL_CANDIDATES:
        if m not in models_to_try and m not in _BLACKLISTED_404_MODELS:
            models_to_try.append(m)

    def _try_model(model_id: str) -> tuple[str | None, int | None]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        try:
            req = urllib.request.Request(
                url,
                data=data_bytes,
                headers={
                    "Content-Type": "application/json",
                    "X-goog-api-key": clean_key,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=GEMINI_HTTP_TIMEOUT) as resp:
                res_data = json.loads(resp.read().decode("utf-8"))
                candidates = res_data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        _CACHED_GEMINI_MODEL[clean_key] = model_id
                        return parts[0]["text"].strip(), 200
                return "", 200
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="ignore")
            print(f"[Gemini API] Модель {model_id} вернула HTTP {he.code}: {err_body[:140]}")
            return None, he.code
        except Exception as exc:
            print(f"[Gemini API] Ошибка/таймаут {model_id}: {exc}")
            return None, None

    saw_404 = False
    tried_models: set[str] = set()
    for model_id in models_to_try:
        tried_models.add(model_id)
        res_text, code = _try_model(model_id)
        if res_text is not None:
            return res_text
        if code == 404:
            saw_404 = True
            _BLACKLISTED_404_MODELS.add(model_id)
            if _CACHED_GEMINI_MODEL.get(clean_key) == model_id:
                _CACHED_GEMINI_MODEL.pop(clean_key, None)
        # При 503 или таймауте цикл плавно переходит к следующей модели (flash-lite <-> flash-latest)

    if saw_404:
        discovered = _discover_flash_model(clean_key, exclude_models=tried_models)
        if discovered:
            res_text, code = _try_model(discovered)
            if res_text is not None:
                return res_text
            if code == 404:
                _BLACKLISTED_404_MODELS.add(discovered)

    return ""


_call_gemini_text = call_gemini_text


def call_gemini_json(
    api_key: str,
    user_prompt: str,
    system_instruction: str = "",
) -> tuple[dict[str, Any] | None, str]:
    """
    Вызывает Gemini API (max_tokens=1536, чтобы internal thinking не обрезал JSON)
    и безопасно парсит JSON. При сбое делает запасную попытку без json_mode.
    Возвращает `(parsed_dict | None, error_reason)`.
    """
    for use_json_mode in (True, False):
        raw_text = call_gemini_text(
            api_key=api_key,
            user_prompt=user_prompt,
            system_instruction=system_instruction,
            temperature=0.25,
            max_tokens=1536,
            json_mode=use_json_mode,
        )
        if not raw_text:
            continue

        cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip())
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed, ""
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        return parsed, ""
                except json.JSONDecodeError:
                    pass
        print(f"[SleepAgent Gemini JSON] Невалидный JSON (json_mode={use_json_mode}): {raw_text[:180]}")

    return None, "Gemini API вернул пустой или невалидный JSON-ответ"


STOP_WORDS_RU_EN = {
    # EN
    "what", "would", "happen", "were", "start", "this", "that", "with", "from",
    "have", "your", "about", "there", "their", "which", "when", "where", "they",
    "will", "been", "could", "should", "just", "like", "then", "than", "into",
    "some", "only", "very", "more", "know", "think", "tell", "right", "here",
    # RU
    "чтобы", "если", "когда", "почему", "просто", "очень", "меня", "тебя", "тебе",
    "мне", "этот", "этого", "этой", "какой", "какая", "какие", "который", "себя",
    "свой", "твоя", "твой", "надо", "можно", "было", "быть", "будет", "буду",
    "скажи", "привет", "дела", "делаешь", "сейчас", "здесь", "теперь", "давай",
}


def _heuristic_sleep_analysis(
    recent_msgs: list[dict[str, Any]],
    current_mood: dict[str, Any],
    need_reflection: bool,
) -> dict[str, Any]:
    """Локальный легковесный fallback Sleep-агента на CPU, если Gemini недоступен."""
    user_msgs = [m for m in recent_msgs if m.get("role") == "user"]
    last_user = user_msgs[-1]["content"] if user_msgs else ""
    last_user_low = last_user.lower()

    trivial_only = {
        "привет", "здравствуй", "здрасте", "как дела", "салют", "хай", "hello", "hi",
        "сәлем", "қалайсың", "ок", "понял", "ясно", "да", "нет", "ага", "угу",
    }
    trivial_phrases = ("как дела", "что делаешь", "как ты", "кто ты", "how are you")
    words = re.findall(r"[\w\-]+", last_user_low, re.UNICODE)
    meaningful_words = [
        w for w in words
        if len(w) >= 4 and w not in STOP_WORDS_RU_EN and w not in trivial_only
    ]

    is_short_question = last_user.strip().endswith("?") and len(words) <= 8
    is_trivial = (
        len(words) <= 3 and all(w in trivial_only or len(w) <= 2 for w in words)
    ) or (len(words) <= 4 and any(tp in last_user_low for tp in trivial_phrases)) or is_short_question

    sarcasm_markers = ("конечно", "ну да", "прям", "сарказм", "ха-ха", "))", "😏", "sarcasm")
    hostile_markers = ("враг", "убью", "сразись", "шайқас", "дуэль", "предател", "глуп", "трус")
    warm_markers = ("спасибо", "рахмет", "помоги", "көмек", "друг", "доверяю", "сенім", "чай", "честь")

    sarcasm_detected = any(m in last_user_low for m in sarcasm_markers)
    trust = int(current_mood.get("trust", 50))
    mood = current_mood.get("mood", "нейтральный")
    stage = current_mood.get("relationship_stage", "знакомство")
    subtext_note = ""

    if sarcasm_detected:
        mood = "настороженно-ироничный"
        subtext_note = "Замечена ирония или подколка со стороны собеседника."
    elif any(m in last_user_low for m in hostile_markers):
        mood = "боевая готовность"
        trust = max(0, trust - 5)
        subtext_note = "Собеседник настроен конфликтно или вызывает на противостояние."
    elif any(m in last_user_low for m in warm_markers):
        mood = "уважительный"
        trust = min(100, trust + 4)
        if trust >= 65:
            stage = "доверие"

    episode_data = None
    if not is_trivial and len(last_user) >= 45 and len(meaningful_words) >= 4:
        keywords = ", ".join(dict.fromkeys(meaningful_words))[:120]
        clean_fact = re.sub(r"\s+", " ", last_user[:160]).strip()
        is_significant = any(m in last_user_low for m in hostile_markers + warm_markers) or len(meaningful_words) >= 6
        importance = 6 if is_significant else 4
        summary_text = f"Обсуждение темы: «{clean_fact}»."
        episode_data = {
            "summary": summary_text,
            "importance": importance,
            "keywords": keywords,
        }

    reflections_data: list[dict[str, str]] = []
    if need_reflection:
        if sarcasm_detected:
            reflections_data.append({
                "category": "sarcasm_style",
                "insight": "Собеседник периодически использует иронию; персонажу стоит отвечать с достоинством и легкой колкостью.",
            })
        else:
            reflections_data.append({
                "category": "relationship",
                "insight": f"Диалог развивается в ключе «{mood}» (уровень доверия {trust}/100, этап: {stage}).",
            })

    return {
        "episode": episode_data,
        "mood_update": {
            "mood": mood,
            "trust": trust,
            "sarcasm_detected": sarcasm_detected,
            "subtext_note": subtext_note,
            "relationship_stage": stage,
        },
        "reflections": reflections_data,
    }


def run_sleep_time_cycle(
    chat_id: str,
    api_key: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Синхронный шаг Sleep-Time агента:
    1) Извлекает значимый эпизод из последних 2–4 реплик (игнорирует тривиальное при importance <= 2);
    2) Анализирует подтекст/сарказм и обновляет mood_state_json;
    3) Каждые 10 сообщений формирует 1–2 обобщенные записи в reflections.
    """
    chat = memory_db.get_chat(chat_id, db_path=db_path)
    if chat is None:
        return {"status": "chat_not_found"}

    recent_msgs = memory_db.get_recent_messages(chat_id, limit=4, db_path=db_path)
    if not recent_msgs:
        return {"status": "empty_chat"}

    total_msgs = memory_db.count_messages(chat_id, db_path=db_path)
    current_mood = chat.get("mood_state", dict(memory_db.DEFAULT_MOOD_STATE))
    last_ref_bucket = int(current_mood.get("last_reflection_msg_count", 0))
    current_bucket = (total_msgs // 10) * 10
    need_reflection = current_bucket >= 10 and current_bucket > last_ref_bucket

    clean_key = resolve_gemini_api_key(api_key)
    analysis: dict[str, Any] | None = None
    fallback_reason = ""
    used_gemini = False

    if clean_key:
        transcript = "\n".join(
            f"[msg_id={m['id']}] {m['role']}: {m['content']}" for m in recent_msgs
        )
        ref_prompt_part = (
            "Также сформируй 1-2 глубокие рефлексии (reflections) с категорией строго из списка: "
            "'sarcasm_style', 'relationship', 'slang', 'lore'."
            if need_reflection
            else "Поле reflections оставь пустым списком []."
        )
        prompt = (
            f"Персонаж: {chat.get('character_name') or 'Ролевой герой'} ({chat.get('universe') or 'свободный мир'}).\n"
            f"Текущее состояние: {json.dumps(current_mood, ensure_ascii=False)}\n\n"
            f"Последние реплики диалога:\n{transcript}\n\n"
            "Проанализируй фрагмент и верни СТРОГО JSON следующей структуры:\n"
            "{\n"
            '  "episode": {"summary": "нейтральный факт от 3-го лица без слов Игрок/Персонаж", "importance": 1..10, "keywords": "ключевые слова через запятую"} | null,\n'
            '  "mood_update": {"mood": "строка", "trust": 0..100, "sarcasm_detected": true/false, "subtext_note": "кратко про подтекст/сарказм", "relationship_stage": "строка"},\n'
            '  "reflections": [{"category": "sarcasm_style|relationship|slang|lore", "insight": "обобщение"}]\n'
            "}\n"
            "Правила: для тривиальных фраз ('привет', 'как дела', 'что делаешь') ставь importance <= 3 или episode = null. "
            "В summary описывай только факты от 3-го лица и НИКОГДА не используй слова «Игрок:» и «Персонаж ответил:».\n"
            f"{ref_prompt_part}"
        )
        analysis, err_reason = call_gemini_json(clean_key, prompt)
        if analysis is not None:
            used_gemini = True
        else:
            fallback_reason = err_reason or "неизвестная ошибка Gemini API"
    else:
        fallback_reason = "не передан Gemini API Key"

    if analysis is None:
        print(f"[SleepAgent Fallback] chat={chat_id}, причина: {fallback_reason}")
        analysis = _heuristic_sleep_analysis(recent_msgs, current_mood, need_reflection)
    else:
        print(f"[SleepAgent Gemini] chat={chat_id}: цикл памяти успешно выполнен")

    saved_episode_id = None
    ep = analysis.get("episode")
    if isinstance(ep, dict) and ep.get("summary"):
        imp = int(ep.get("importance", 1))
        if imp > 3:
            start_id = int(recent_msgs[0]["id"])
            end_id = int(recent_msgs[-1]["id"])
            ep_summary = str(ep["summary"]).strip()
            ep_keywords = str(ep.get("keywords", "")).strip()
            ep_vec, ep_emb_model = embeddings.embed_text(
                f"{ep_summary} {ep_keywords}".strip(),
                api_key=clean_key,
                task_type="RETRIEVAL_DOCUMENT",
                timeout=10.0,
            )
            saved_episode_id = memory_db.add_episode(
                chat_id=chat_id,
                summary=ep_summary,
                importance=imp,
                start_msg_id=start_id,
                end_msg_id=end_id,
                keywords=ep_keywords,
                embedding=ep_vec,
                embedding_dim=int(ep_vec.shape[0]),
                embedding_model=ep_emb_model,
                db_path=db_path,
            )

    mood_patch = analysis.get("mood_update")
    if not isinstance(mood_patch, dict):
        mood_patch = {}
    if need_reflection:
        mood_patch["last_reflection_msg_count"] = current_bucket
    updated_mood = memory_db.update_mood_state(chat_id, mood_patch, db_path=db_path)

    saved_reflections: list[int] = []
    if need_reflection:
        refs = analysis.get("reflections") or []
        for item in refs[:2]:
            if isinstance(item, dict) and item.get("insight"):
                rid = memory_db.add_reflection(
                    chat_id=chat_id,
                    insight=str(item["insight"]),
                    category=str(item.get("category", "relationship")),
                    db_path=db_path,
                )
                saved_reflections.append(rid)

    return {
        "status": "ok",
        "episode_id": saved_episode_id,
        "mood_state": updated_mood,
        "reflection_ids": saved_reflections,
        "used_gemini": used_gemini,
        "fallback_reason": fallback_reason,
    }


async def run_sleep_time_cycle_async(
    chat_id: str,
    api_key: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Асинхронная обертка для запуска Sleep-Time агента в фоне через asyncio.create_task."""
    try:
        return await asyncio.to_thread(run_sleep_time_cycle, chat_id, api_key, db_path)
    except Exception as exc:
        print(f"[SleepAgent Async Error] {exc}")
        return {"status": "error", "error": str(exc)}


def count_dpo_pairs(dpo_path: str | Path | None = None) -> int:
    """Возвращает количество сохраненных DPO-пар в experience_dpo.jsonl."""
    path = Path(dpo_path) if dpo_path is not None else DEFAULT_DPO_PATH
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


DPO_MAX_TOKENS = 1400


def build_dpo_teacher_prompt(
    sys_prompt: str,
    prompt_text: str,
    rejected_text: str,
    feedback_clean: str,
) -> str:
    """Формирует строгий промпт для DPO-учителя с защитой чистоты языка и без обрыва мысли."""
    return (
        f"Системное досье персонажа:\n{sys_prompt}\n\n"
        f"Последняя реплика пользователя: {prompt_text}\n"
        f"Неудачный ответ модели (rejected): {rejected_text}\n"
        f"Замечание пользователя: {feedback_clean or 'Ответ должен точнее соответствовать характеру, фактам и языку запроса.'}\n\n"
        "ЖЁСТКИЕ ПРАВИЛА ДЛЯ ЭТАЛОННОГО ОТВЕТА (chosen):\n"
        "1. Язык всего ответа И всех сценических ремарок в *звездочках* должен на 100% совпадать с языком последней реплики пользователя: "
        "если пользователь написал по-казахски — и речь, и *іс-әрекеттер* строго на естественном живом казахском, без единого русского слова в звездочках; "
        "если по-русски — полностью на русском; если по-английски — полностью на английском.\n"
        "2. Длина и структура: ровно 2–4 выразительных законченных предложения с 1–2 короткими *действиями*, без обрыва мысли.\n"
        "3. Отвечай строго от первого лица в образе персонажа, без клише ИИ-ассистента и без пояснений вне роли."
    )


def generate_dpo_correction(
    chat_id: str,
    msg_id: int,
    user_feedback: str = "",
    api_key: str = "",
    rating: str = "down",
    db_path: str | Path | None = None,
    dpo_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Обрабатывает пользовательский фидбэк ('up'/'down'):
    - Сохраняет запись в SQLite (dpo_feedback) через ON CONFLICT(message_id) DO UPDATE.
    - При 'down' находит исходный запрос (prompt) и неудачный ответ (rejected),
      генерирует эталонный ответ (chosen) через Gemini API (max_tokens=1400)
      и дописывает DPO-пару в data/experience_dpo.jsonl.
    """
    target_dpo = Path(dpo_path) if dpo_path is not None else DEFAULT_DPO_PATH
    target_dpo.parent.mkdir(parents=True, exist_ok=True)

    chat = memory_db.get_chat(chat_id, db_path=db_path)
    if chat is None:
        raise ValueError(f"Чат '{chat_id}' не найден.")

    target_msg = memory_db.get_message(msg_id, db_path=db_path)
    if target_msg is None or target_msg["chat_id"] != chat_id:
        raise ValueError(f"Сообщение id={msg_id} в чате '{chat_id}' не найдено.")

    clean_rating = (rating or "down").strip().lower()
    if clean_rating == "up":
        memory_db.save_dpo_feedback(
            chat_id=chat_id,
            message_id=int(msg_id),
            rating="up",
            hint="",
            rejected_text="",
            chosen_text="",
            db_path=db_path,
        )
        return {
            "status": "ok",
            "message_id": int(msg_id),
            "rating": "up",
            "chosen": "",
            "applied_to_chat": False,
            "saved_dpo": False,
            "total_dpo_pairs": count_dpo_pairs(target_dpo),
        }

    all_msgs = chat.get("messages", [])
    prompt_text = ""
    for m in all_msgs:
        if int(m["id"]) < int(msg_id) and m["role"] == "user":
            prompt_text = m["content"]

    rejected_text = target_msg["content"]
    character = chat.get("character_name") or "Персонаж"
    sys_prompt = chat.get("system_prompt") or ""
    feedback_clean = (user_feedback or "").strip()

    clean_key = resolve_gemini_api_key(api_key)
    chosen_text = ""
    if clean_key:
        dpo_instruction = build_dpo_teacher_prompt(
            sys_prompt=sys_prompt,
            prompt_text=prompt_text,
            rejected_text=rejected_text,
            feedback_clean=feedback_clean,
        )
        chosen_text = call_gemini_text(
            api_key=clean_key,
            user_prompt=dpo_instruction,
            temperature=0.4,
            max_tokens=DPO_MAX_TOKENS,
            json_mode=False,
        )

    if not chosen_text:
        if feedback_clean:
            chosen_text = (
                f"[{character}, исправлено по замечанию: «{feedback_clean}»] "
                f"Отвечаю строго в характере на твой запрос: «{prompt_text[:120]}»."
            )
        else:
            chosen_text = (
                f"[{character}, эталон DPO] Отвечаю строго в каноне и на языке собеседника "
                f"по сути вопроса: «{prompt_text[:120]}»."
            )

    record = {
        "prompt": prompt_text,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "chat_id": chat_id,
        "message_id": int(msg_id),
        "character": character,
        "feedback": feedback_clean,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(target_dpo, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    memory_db.save_dpo_feedback(
        chat_id=chat_id,
        message_id=int(msg_id),
        rating="down",
        hint=feedback_clean,
        rejected_text=rejected_text,
        chosen_text=chosen_text,
        db_path=db_path,
    )

    return {
        "status": "ok",
        "message_id": int(msg_id),
        "rating": "down",
        "saved_dpo": True,
        "chosen": chosen_text,
        "applied_to_chat": False,
        "total_dpo_pairs": count_dpo_pairs(target_dpo),
    }

