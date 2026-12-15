"""
Tulga AI Workbench — Спринт 2: Кросс-язычные эмбеддинги (Gemini Embedding API +
детерминированный офлайн-фолбэк local_char_hash на 0 MB VRAM).

Единый интерфейс:
    embed_text(text, api_key="", task_type="RETRIEVAL_DOCUMENT", timeout=2.0)
        -> (l2_normalized_float32_vector, model_name)
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Any

import numpy as np

LOCAL_EMBED_DIM = 256
LOCAL_MODEL_NAME = "local_char_hash"
EMBED_CACHE_MAXSIZE = 256

GEMINI_EMBED_CANDIDATES: tuple[str, ...] = (
    "gemini-embedding-001",
    "text-embedding-004",
)

_CACHED_EMBED_MODEL: dict[str, str] = {}
_BLACKLISTED_EMBED_404: set[str] = set()

_LRU_LOCK = threading.Lock()
_LRU_CACHE: OrderedDict[tuple[str, str, str], tuple[np.ndarray, str]] = OrderedDict()

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ0-9]+", re.UNICODE)

# Таблица фонетической нормализации казахских букв к базовой кириллице для
# выравнивания имен собственных (Қайрат <-> Кайрат, Қаратау <-> Каратау, Тарбағатай <-> Тарбагатай).
_KZ_TO_BASE_CYR = str.maketrans({
    "ә": "а", "і": "и", "ң": "н", "ғ": "г",
    "ү": "у", "ұ": "у", "қ": "к", "ө": "о", "һ": "х", "ё": "е",
})

# Кросс-язычный словарь базовых семантических якорей (RU / KZ / EN) для офлайн-векторов.
# Каждая запись сопоставляет множество основ/префиксов единому concept_id.
_MULTILINGUAL_CONCEPT_ANCHORS: dict[str, tuple[str, ...]] = {
    "concept_sword_weapon": (
        "меч", "клинок", "клинк", "катана", "сабл", "кинжал", "оружи",
        "қылыш", "кылыш", "семсер", "қанжар", "канжар", "қару", "кару",
        "sword", "blade", "katana", "dagger", "weapon",
    ),
    "concept_secret_city": (
        "город", "столиц", "тайный", "тайн", "скрыт", "крепост", "цитадел", "замок", "поселен",
        "қала", "кала", "жасырын", "қорған", "корган", "қамал", "камал", "астана",
        "city", "hidden", "secret", "fortress", "citadel", "castle",
    ),
    "concept_allergy_herb": (
        "аллерг", "трав", "растен", "пыльц", "яд", "отрав", "зель", "лекарств", "полын", "шафран", "крапив",
        "шөп", "шоп", "өсімдік", "осимдик", "улы", "дәрі", "дари", "жусан",
        "allergy", "allergic", "herb", "plant", "poison", "pollen", "medicine",
    ),
    "concept_mentor_teacher": (
        "наставник", "учител", "мастер", "сэнсэй", "сенсей", "тренер", "обучал", "научил", "ученик",
        "ұстаз", "устаз", "тәлімгер", "талимгер", "үйрет", "уйрет", "шәкірт", "шакирт",
        "mentor", "teacher", "master", "sensei", "taught", "student",
    ),
    "concept_password_gate": (
        "парол", "кодов", "шифр", "ворота", "ворот", "врат", "двер", "вход", "пропуск", "замок",
        "құпия сөз", "купия соз", "құпия", "купия", "қақпа", "какпа", "есік", "есик", "кілт", "килт",
        "password", "passphrase", "codeword", "gate", "door", "entrance", "key",
    ),
    "concept_scar_wound": (
        "шрам", "рана", "ранен", "ожог", "увеч", "лиц",
        "тыртық", "тыртык", "жара", "күйік", "куйик", "беті", "бети",
        "scar", "wound", "burn", "injury",
    ),
    "concept_tea_drink": (
        "чай", "чайн", "жасмин", "напиток", "завар", "кружк",
        "шай", "шайхана", "сусын", "демде", "кесе",
        "tea", "jasmine", "teahouse", "brew", "drink",
    ),
    "concept_oath_promise": (
        "клятв", "обещан", "обет", "договор", "союз", "слово",
        "уәде", "уаде", "серт", "ант", "келісім", "келисим",
        "oath", "promise", "vow", "pact", "alliance",
    ),
    "concept_family_kin": (
        "отц", "отец", "мать", "матер", "брат", "сестр", "семья", "семь", "дяд", "родн",
        "әке", "аке", "ана", "шеше", "бауыр", "аға", "ага", "қарындас", "карындас", "отбасы", "туыс",
        "father", "mother", "brother", "sister", "family", "uncle",
    ),
    "concept_artifact_ring": (
        "артефакт", "реликв", "кольц", "перстен", "амулет", "медальон", "кристалл", "свиток", "книг",
        "жәдігер", "жадигер", "сақина", "сакина", "жүзік", "жузик", "тұмар", "тумар", "кітап", "китап",
        "artifact", "relic", "ring", "amulet", "medallion", "crystal", "scroll", "book",
    ),
    "concept_dragon_beast": (
        "дракон", "волк", "орел", "орёл", "конь", "лошад", "звер", "титан", "грифон", "змей",
        "айдаһар", "айдахар", "қасқыр", "каскыр", "бүркіт", "буркит", "жылқы", "жылкы", "тұлпар", "тулпар",
        "dragon", "wolf", "eagle", "horse", "beast", "titan", "serpent",
    ),
    "concept_battle_duel": (
        "бой", "битв", "дуэл", "сражен", "поедин", "атак", "штурм", "войн", "засад",
        "шайқас", "шайкас", "жекпе", "соғыс", "согыс", "шабуыл", "ұрыс", "урыс",
        "battle", "duel", "fight", "combat", "ambush", "war",
    ),
    "concept_betrayal_enemy": (
        "предат", "измен", "враг", "противник", "шпион", "заговор", "ловушк",
        "сатқын", "саткын", "жау", "дұшпан", "душпан", "тұзақ", "тузак", "қастандық",
        "betray", "traitor", "enemy", "spy", "conspiracy", "trap",
    ),
    "concept_mountain_nature": (
        "гор", "перевал", "ущель", "пещер", "лес", "рек", "мор", "пустын", "степ", "озер",
        "тау", "шатқал", "шаткал", "үңгір", "унгир", "орман", "өзен", "озен", "теңіз", "тениз", "шөл", "дала", "көл",
        "mountain", "pass", "canyon", "cave", "forest", "river", "sea", "desert", "steppe", "lake",
    ),
    "concept_gold_bounty": (
        "золот", "серебр", "наград", "монет", "сокровищ", "деньг", "долг", "клад",
        "алтын", "күміс", "кумис", "сыйақы", "сыйакы", "қазына", "казына", "ақша", "акша", "қарыз",
        "gold", "silver", "bounty", "reward", "treasure", "coin", "debt",
    ),
    "concept_name_identity": (
        "имя", "имен", "зовут", "назван", "кличк", "прозвищ", "титул",
        "аты", "есім", "есим", "атауы", "лақап", "лакап",
        "name", "named", "called", "title", "nickname",
    ),
    "concept_fire_magic": (
        "огон", "огн", "плам", "молн", "маги", "заклинан", "стихи", "чар",
        "от", "жалын", "найзағай", "найзагай", "сиқыр", "сикыр", "дуа",
        "fire", "flame", "lightning", "magic", "spell", "element",
    ),
    "concept_letter_map": (
        "письм", "послан", "карт", "дневник", "записк", "шифровк", "архив",
        "хат", "жолдау", "карта", "күнделік", "кунделик", "жазба",
        "letter", "message", "map", "diary", "note", "cipher",
    ),
    "concept_honor_trust": (
        "чест", "довер", "верност", "долг", "смелост", "страх", "вина", "месть",
        "намыс", "сенім", "сеним", "адалдық", "адалдык", "қорқыныш", "кек",
        "honor", "trust", "loyalty", "courage", "fear", "guilt", "revenge",
    ),
    "concept_ship_travel": (
        "корабл", "порт", "гаван", "капитан", "парус", "поездк", "дорог", "путь",
        "кеме", "айлақ", "айлак", "сапар", "жол", "жолаушы",
        "ship", "harbor", "port", "captain", "voyage", "journey", "road",
    ),
}


def _sanitize_key(raw: str | None) -> str:
    """Локальная санитизация Gemini API ключа без циклического импорта sleep_agent."""
    if not raw:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    m_aiza = re.search(r"(AIza[0-9A-Za-z\-_]{20,})", text)
    if m_aiza:
        return m_aiza.group(1)
    m_aq = re.search(r"(AQ\.[0-9A-Za-z\-_=.]{18,})", text)
    if m_aq:
        return m_aq.group(1)
    m_hdr = re.search(r"x-goog-api-key\s*[:=]\s*['\"]?([A-Za-z0-9\-_.=]{16,})['\"]?", text, re.IGNORECASE)
    if m_hdr:
        return m_hdr.group(1)
    cleaned = re.sub(r"[\r\n\t\"'`]+", "", text).strip()
    if "curl " in cleaned.lower() or "http://" in cleaned.lower() or "https://" in cleaned.lower():
        return ""
    return cleaned


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def _signed_hash_slot(feature: str, dim: int = LOCAL_EMBED_DIM) -> tuple[int, float]:
    """Детерминированное signed feature hashing на базе blake2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    bucket = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return bucket, sign


def embed_local_char_hash(text: str, dim: int = LOCAL_EMBED_DIM) -> np.ndarray:
    """
    Детерминированный офлайн-эмбеддинг (float32, dim=256, L2-нормализованный, 0 MB VRAM):
    - Signed hashing char 3-grams (исходный и фонетически выровненный RU/KZ текст);
    - Словесные токены;
    - Кросс-язычные семантические концепт-якоря (RU/KZ/EN).
    """
    vec = np.zeros(dim, dtype=np.float32)
    clean = (text or "").strip().lower()
    if not clean:
        return vec

    tokens = _TOKEN_RE.findall(clean)
    if not tokens:
        return vec

    # 1. Char 3-grams исходного и фонетически выровненного текста (для имен собственных Қайрат <-> Кайрат)
    norm_tokens = [tok.translate(_KZ_TO_BASE_CYR) for tok in tokens]
    for tok in tokens:
        padded = f"<{tok}>"
        for i in range(len(padded) - 2):
            b, s = _signed_hash_slot(f"c3:{padded[i:i+3]}", dim)
            vec[b] += s * 0.75

    for ntok in norm_tokens:
        if len(ntok) >= 2:
            b, s = _signed_hash_slot(f"w:{ntok}", dim)
            vec[b] += s * 1.15
        padded = f"<{ntok}>"
        for i in range(len(padded) - 2):
            b, s = _signed_hash_slot(f"n3:{padded[i:i+3]}", dim)
            vec[b] += s * 0.90

    # 2. Кросс-язычные семантические якоря (RU / KZ / EN -> общий concept_id)
    joined_norm = " ".join(norm_tokens)
    joined_orig = " ".join(tokens)
    matched_concepts: set[str] = set()
    for concept_id, stems in _MULTILINGUAL_CONCEPT_ANCHORS.items():
        for stem in stems:
            if " " in stem:
                if stem in joined_orig or stem.translate(_KZ_TO_BASE_CYR) in joined_norm:
                    matched_concepts.add(concept_id)
                    break
            else:
                stem_norm = stem.translate(_KZ_TO_BASE_CYR)
                if len(stem_norm) <= 2:
                    if any(t == stem or nt == stem_norm for t, nt in zip(tokens, norm_tokens)):
                        matched_concepts.add(concept_id)
                        break
                else:
                    if any(t.startswith(stem) or nt.startswith(stem_norm) for t, nt in zip(tokens, norm_tokens)):
                        matched_concepts.add(concept_id)
                        break

    for cid in matched_concepts:
        # Проецируем каждый концепт на 3 ортогональных хеш-слота для устойчивости к коллизиям
        for salt in (0, 1, 2):
            b, s = _signed_hash_slot(f"anchor:{cid}:{salt}", dim)
            vec[b] += s * 2.6

    return _l2_normalize(vec)


def _discover_embedding_model(clean_key: str, timeout: float, exclude_models: set[str]) -> str:
    """Автообнаружение доступной embedding-модели через GET /v1beta/models."""
    excluded = set(_BLACKLISTED_EMBED_404) | exclude_models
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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        candidates: list[str] = []
        for item in data.get("models", []):
            methods = item.get("supportedGenerationMethods") or []
            short_name = str(item.get("name", "")).split("/")[-1]
            if "embedContent" in methods and short_name and short_name not in excluded:
                candidates.append(short_name)

        # Предпочитаем gemini-embedding / text-embedding
        candidates.sort(key=lambda m: (0 if "gemini-embedding" in m else (1 if "text-embedding" in m else 2), m))
        if candidates:
            chosen = candidates[0]
            _CACHED_EMBED_MODEL[clean_key] = chosen
            return chosen
    except Exception:
        pass
    return ""


def _call_gemini_embed(
    text: str,
    clean_key: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
    timeout: float = 2.0,
) -> tuple[np.ndarray | None, str]:
    """Вызывает Gemini Embedding REST API (:embedContent) с заголовком X-goog-api-key."""
    models_to_try: list[str] = []
    cached = _CACHED_EMBED_MODEL.get(clean_key)
    if cached and cached not in _BLACKLISTED_EMBED_404:
        models_to_try.append(cached)
    for m in GEMINI_EMBED_CANDIDATES:
        if m not in models_to_try and m not in _BLACKLISTED_EMBED_404:
            models_to_try.append(m)

    def _try_model(model_id: str) -> tuple[np.ndarray | None, int | None]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:embedContent"
        payload: dict[str, Any] = {
            "model": f"models/{model_id}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
        }
        body = json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "X-goog-api-key": clean_key,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            values = (data.get("embedding") or {}).get("values")
            if isinstance(values, list) and values:
                _CACHED_EMBED_MODEL[clean_key] = model_id
                return _l2_normalize(np.array(values, dtype=np.float32)), 200
            return None, 200
        except urllib.error.HTTPError as he:
            return None, he.code
        except Exception:
            return None, None

    saw_404 = False
    tried: set[str] = set()
    for mid in models_to_try:
        tried.add(mid)
        vec, code = _try_model(mid)
        if vec is not None:
            return vec, f"gemini:{mid}"
        if code == 404:
            saw_404 = True
            _BLACKLISTED_EMBED_404.add(mid)
            if _CACHED_EMBED_MODEL.get(clean_key) == mid:
                _CACHED_EMBED_MODEL.pop(clean_key, None)

    if saw_404:
        discovered = _discover_embedding_model(clean_key, timeout=timeout, exclude_models=tried)
        if discovered:
            vec, code = _try_model(discovered)
            if vec is not None:
                return vec, f"gemini:{discovered}"
            if code == 404:
                _BLACKLISTED_EMBED_404.add(discovered)

    return None, ""


def _cache_get(cache_key: tuple[str, str, str]) -> tuple[np.ndarray, str] | None:
    with _LRU_LOCK:
        item = _LRU_CACHE.get(cache_key)
        if item is not None:
            _LRU_CACHE.move_to_end(cache_key)
            return item[0].copy(), item[1]
    return None


def _cache_put(cache_key: tuple[str, str, str], value: tuple[np.ndarray, str]) -> None:
    with _LRU_LOCK:
        _LRU_CACHE[cache_key] = (value[0].copy(), value[1])
        _LRU_CACHE.move_to_end(cache_key)
        while len(_LRU_CACHE) > EMBED_CACHE_MAXSIZE:
            _LRU_CACHE.popitem(last=False)


def clear_embedding_cache() -> None:
    with _LRU_LOCK:
        _LRU_CACHE.clear()


def embed_text(
    text: str,
    api_key: str = "",
    task_type: str = "RETRIEVAL_DOCUMENT",
    timeout: float = 2.0,
) -> tuple[np.ndarray, str]:
    """
    Возвращает кортеж `(l2_normalized_float32_vector, model_name)`.
    - При наличии `api_key` вызывает Gemini Embedding API с LRU-кэшем (256) и автообнаружением модели.
    - При отсутствии ключа, ошибке или таймауте мгновенно переключается на `local_char_hash` (256-dim, 0 MB VRAM).
    """
    norm_text = re.sub(r"\s+", " ", (text or "").strip())
    clean_key = _sanitize_key(api_key)
    mode_bucket = f"gemini:{hashlib.sha256(clean_key.encode('utf-8')).hexdigest()[:8]}" if clean_key else LOCAL_MODEL_NAME
    cache_key = (mode_bucket, task_type, norm_text)

    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    if clean_key and norm_text:
        vec, model_name = _call_gemini_embed(
            text=norm_text,
            clean_key=clean_key,
            task_type=task_type,
            timeout=timeout,
        )
        if vec is not None and model_name:
            _cache_put(cache_key, (vec, model_name))
            return vec, model_name

    local_vec = embed_local_char_hash(norm_text, dim=LOCAL_EMBED_DIM)
    _cache_put((LOCAL_MODEL_NAME, task_type, norm_text), (local_vec, LOCAL_MODEL_NAME))
    return local_vec, LOCAL_MODEL_NAME
