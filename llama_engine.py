"""
Tulga AI Workbench — Этап 3A: Движок llama-server (C++ / CUDA) с умной маршрутизацией
4 обученных GGUF LoRA-адаптеров и поддержкой горячего переключения весов.

Особенности:
- Запускается строго с cwd=PROJECT_ROOT и относительными путями с прямыми слешами ('/'),
  что исключает баг парсера llama.cpp на двоеточиях в Windows-путях (C:\\...).
- Поддерживает горячее переключение LoRA (--lora-init-without-apply + POST /lora-adapters),
  если поддерживается бинарником llama-server.exe, либо безопасный перезапуск с --lora-scaled.
- Потребляет ~1.5 ГБ VRAM на RTX 3050 (4 ГБ VRAM) за счет модели Qwen2.5-1.5B Q4_K_M.
"""

import os
import re
import time
import json
import queue
import atexit
import asyncio
import threading
import subprocess
import urllib.request
import urllib.error
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator

import router_model

PROJECT_ROOT = Path(__file__).resolve().parent
LLAMA_SERVER_EXE = PROJECT_ROOT / "bin" / "llama-cpp" / "llama-server.exe"

MODEL_TIER_FILES: dict[str, str] = {
    "1.5b": "models_gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "3b": "models_gguf/qwen2.5-3b-instruct-q4_k_m.gguf",
}
DEFAULT_MODEL_REL = MODEL_TIER_FILES["1.5b"]

ADAPTER_ORDER_1_5B = ["lora_ru_logic", "lora_kz_native", "lora_psyche", "lora_anime_rp"]
ADAPTER_FILES_1_5B: dict[str, str] = {
    "lora_ru_logic": "checkpoints/stage1/adapters_gguf/lora_ru_logic-f16.gguf",
    "lora_kz_native": "checkpoints/stage1/adapters_gguf/lora_kz_native-f16.gguf",
    "lora_psyche": "checkpoints/stage1/adapters_gguf/lora_psyche-f16.gguf",
    "lora_anime_rp": "checkpoints/stage1/adapters_gguf/lora_anime_rp-f16.gguf",
}

ADAPTER_ORDER_3B = ["lora_ru_acting_3b", "lora_kz_acting_3b"]
# Оптимальный выбор файлов по итогам Спринта 4 (ablation_3b_adapters.py):
# - RU: DPO-адаптер (стабильная tok_acc 0.518->0.551) @ scale=0.30 (0 латинских утечек, без распада падежей)
# - KZ: SFT-адаптер (eval_loss 2.15->1.95) @ scale=0.35 (избегает DPO likelihood displacement, где reward_chosen=-2.65)
ADAPTER_FILES_3B: dict[str, str] = {
    "lora_ru_acting_3b": "checkpoints/stage3_3b/adapters_gguf/lora_ru_acting_3b-f16.gguf",
    "lora_kz_acting_3b": "checkpoints/stage3_3b/adapters_gguf/lora_kz_acting_3b_sft-f16.gguf",
}
ADAPTER_FALLBACKS_3B: dict[str, str] = {
    "lora_kz_acting_3b": "checkpoints/stage3_3b/adapters_gguf/lora_kz_acting_3b-f16.gguf",
}
TIER_3B_OPTIMAL_SCALES: dict[str, float] = {
    "lora_ru_acting_3b": 0.30,
    "lora_kz_acting_3b": 0.35,
}

# Обратная совместимость со скриптами и тестами Этапа 3A
ADAPTER_ORDER = ADAPTER_ORDER_1_5B
ADAPTER_FILES = ADAPTER_FILES_1_5B

ADAPTER_ALIASES: dict[str, str] = {
    "lora_ru_logic": "lora_ru_logic",
    "ru_logic": "lora_ru_logic",
    "ru": "lora_ru_logic",
    "logic": "lora_ru_logic",
    "lora_kz_native": "lora_kz_native",
    "kz_native": "lora_kz_native",
    "kz": "lora_kz_native",
    "lora_psyche": "lora_psyche",
    "psyche": "lora_psyche",
    "lora_anime_rp": "lora_anime_rp",
    "anime_rp": "lora_anime_rp",
    "anime": "lora_anime_rp",
    "rp": "lora_anime_rp",
    "lora_ru_acting_3b": "lora_ru_acting_3b",
    "ru_acting_3b": "lora_ru_acting_3b",
    "lora_kz_acting_3b": "lora_kz_acting_3b",
    "kz_acting_3b": "lora_kz_acting_3b",
}

LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 8092
DEFAULT_MAX_TOKENS = 260

_KZ_SPECIFIC_LETTERS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")
_KZ_MARKER_WORDS = {
    "сәлем", "сәлеметсіз", "қалай", "қалайсың", "кімсің", "көмектес", "көмек",
    "менімен", "шайқас", "жекпе-жек", "намыс", "маған", "жауап", "сен", "бірақ",
    "қазақ", "рахмет", "неге", "ақыл", "сезім", "жүрек", "қорқыныш", "тағдыр",
    "жаны", "батыр", "патша", "салем", "калай", "кимсин", "жаксы", "жок",
}
_EMOTION_PSYCHE_ROOTS = (
    "сезім", "жүрек", "қорқыныш", "қайғы", "мұң", "ренж", "ашу", "сенім",
    "тағдыр", "жаны", "страх", "боиш", "чувств", "больн", "боль", "одинок", "груст",
    "обид", "душ", "сердц", "сердеч", "психолог", "стыд", "виноват", "предат", "довер",
    "шрам", "тоск", "слез", "слёз", "жалост", "ненавист", "любов", "пережива", "раска",
    "внутрен", "тревог", "эмоц", "характер",
)
_RU_LOGIC_ROOTS = (
    "объясн", "почему работает", "как работает", "реши", "докажи", "логик",
    "факт", "в чем разница", "сравни", "алгоритм", "формул", "задач",
    "рассчитай", "сколько", "что такое", "научн", "анализ", "пошагов",
    "теорем", "математ", "физик", "програм", "код", "определени",
)
_RP_ACTION_ROOTS = (
    "сразис", "клинок", "меч", "бой", "битва", "дуэль", "атакуй", "удар",
    "магия огня", "аватар", "титан", "гильди", "квест",
)

_SERVER_CAPS_CACHE: dict[str, bool] | None = None


def detect_server_capabilities(force_refresh: bool = False) -> dict[str, bool]:
    """
    Инспектирует `llama-server.exe --help` один раз и кэширует поддерживаемые CLI-флаги:
    - hot_lora_swap: --lora-init-without-apply + /lora-adapters
    - kv_cache_quant: --cache-type-k + --cache-type-v (q8_0 KV-Cache для 3B на 4 ГБ VRAM)
    - flash_attn: --flash-attn (с режимом 'on' при синтаксисе [on|off|auto])
    """
    global _SERVER_CAPS_CACHE
    if _SERVER_CAPS_CACHE is not None and not force_refresh:
        return dict(_SERVER_CAPS_CACHE)

    caps = {
        "hot_lora_swap": False,
        "kv_cache_quant": False,
        "flash_attn": False,
        "flash_attn_takes_value": True,
    }
    if not LLAMA_SERVER_EXE.exists():
        _SERVER_CAPS_CACHE = caps
        return dict(caps)

    try:
        proc = subprocess.run(
            [str(LLAMA_SERVER_EXE), "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=10,
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        caps["hot_lora_swap"] = (
            "--lora-init-without-apply" in help_text and "/lora-adapters" in help_text
        )
        caps["kv_cache_quant"] = (
            "--cache-type-k" in help_text and "--cache-type-v" in help_text
        )
        caps["flash_attn"] = ("--flash-attn" in help_text) or ("-fa," in help_text)
        caps["flash_attn_takes_value"] = "--flash-attn [on|off|auto]" in help_text
    except Exception:
        pass

    _SERVER_CAPS_CACHE = caps
    return dict(caps)


def supports_hot_lora_swap(force_refresh: bool = False) -> bool:
    """Проверяет через `llama-server.exe --help` поддержку горячего переключения LoRA."""
    return detect_server_capabilities(force_refresh=force_refresh)["hot_lora_swap"]


def has_3b_model(project_root: Path | None = None) -> bool:
    """Проверяет наличие локального GGUF-файла Qwen2.5-3B-Instruct Q4_K_M."""
    root = project_root or PROJECT_ROOT
    return (root / MODEL_TIER_FILES["3b"]).exists()


def resolve_model_tier(
    requested_tier: str = "auto",
    project_root: Path | None = None,
) -> str:
    """
    Определяет рабочий тир модели ('3b' или '1.5b'):
    - 'auto': берет '3b', если файл models_gguf/qwen2.5-3b-instruct-q4_k_m.gguf существует, иначе '1.5b'.
    - '3b': берет '3b', если файл существует, иначе мягко откатывается на '1.5b'.
    - '1.5b': принудительно '1.5b'.
    """
    clean = (requested_tier or "auto").strip().lower()
    if clean == "1.5b":
        return "1.5b"
    if clean in ("auto", "3b"):
        return "3b" if has_3b_model(project_root=project_root) else "1.5b"
    return "1.5b"


def get_tier_adapter_spec(tier: str) -> tuple[list[str], dict[str, str]]:
    """Возвращает канонический порядок и пути адаптеров для указанного тира ('3b' или '1.5b')."""
    if tier == "3b":
        return list(ADAPTER_ORDER_3B), dict(ADAPTER_FILES_3B)
    return list(ADAPTER_ORDER_1_5B), dict(ADAPTER_FILES_1_5B)


def get_tier_available_adapters(
    tier: str = "1.5b",
    project_root: Path | None = None,
) -> dict[str, str]:
    """Возвращает реально существующие на диске относительные пути адаптеров для заданного тира."""
    root = project_root or PROJECT_ROOT
    order, files_map = get_tier_adapter_spec(tier)
    available: dict[str, str] = {}
    for name in order:
        rel = files_map[name]
        if (root / rel).exists():
            available[name] = rel.replace("\\", "/")
        elif tier == "3b" and name in ADAPTER_FALLBACKS_3B:
            fb_rel = ADAPTER_FALLBACKS_3B[name]
            if (root / fb_rel).exists():
                available[name] = fb_rel.replace("\\", "/")
    return available


def zero_weights(tier: str = "1.5b", active_adapter_names: list[str] | None = None) -> dict[str, float]:
    """Возвращает нулевую карту весов для активных адаптеров тира."""
    if active_adapter_names is not None:
        return {name: 0.0 for name in active_adapter_names}
    order, _ = get_tier_adapter_spec(tier)
    return {name: 0.0 for name in order}


def adapt_weights_for_tier(
    intent: str,
    tier: str = "1.5b",
    active_adapter_names: list[str] | set[str] | None = None,
    base_1_5b_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Адаптирует выход ML-роутера под тир модели и реально загруженные адаптеры:
    - Для '1.5b': 4 адаптера (lora_ru_logic, lora_kz_native, lora_psyche, lora_anime_rp).
    - Для '3b':
        * если загружены 3B-адаптеры:
          - kz_native -> lora_kz_acting_3b: 0.70
          - ru_acting / ru_emotional -> lora_ru_acting_3b: 0.55
          - ru_logic / en_acting -> 0.0 (чистая база Qwen2.5-3B-Instruct)
        * если 3B-адаптеров на диске еще нет -> {} (чистая 3B Base).
    """
    if tier == "3b":
        active_list = (
            list(active_adapter_names)
            if active_adapter_names is not None
            else list(get_tier_available_adapters("3b").keys())
        )
        if not active_list:
            return {}
        weights = {name: 0.0 for name in active_list}
        if intent == "kz_native" and "lora_kz_acting_3b" in weights:
            weights["lora_kz_acting_3b"] = TIER_3B_OPTIMAL_SCALES["lora_kz_acting_3b"]
        elif intent in ("ru_acting", "ru_emotional") and "lora_ru_acting_3b" in weights:
            weights["lora_ru_acting_3b"] = TIER_3B_OPTIMAL_SCALES["lora_ru_acting_3b"]
        # ru_logic и en_acting работают на чистой базе Qwen2.5-3B-Instruct (0.0)
        return weights

    if base_1_5b_weights is not None:
        return dict(base_1_5b_weights)
    return router_model.intent_to_weights(intent)


def _is_kz_weights(weights: dict[str, float], intent: str = "") -> bool:
    if intent == "kz_native":
        return True
    return (
        float(weights.get("lora_kz_native", 0.0)) > 0.0
        or float(weights.get("lora_kz_acting_3b", 0.0)) > 0.0
    )


def get_sampling_params(weights: dict[str, float], intent: str = "") -> dict[str, Any]:
    """
    Адаптивные параметры сэмплинга под язык и активные LoRA-веса:
    - Казахский (lora_kz_native / lora_kz_acting_3b > 0 или intent=='kz_native'):
      temperature=0.35, top_p=0.82, repeat_penalty=1.06, max_tokens=260.
    - Русский / базовый: temperature=0.55, top_p=0.85, repeat_penalty=1.08, max_tokens=260.
    """
    if _is_kz_weights(weights, intent=intent):
        return {
            "temperature": 0.35,
            "top_p": 0.82,
            "repeat_penalty": 1.06,
            "max_tokens": DEFAULT_MAX_TOKENS,
        }
    return {
        "temperature": 0.55,
        "top_p": 0.85,
        "repeat_penalty": 1.08,
        "max_tokens": DEFAULT_MAX_TOKENS,
    }


def _heuristic_select_lora_weights(user_text: str, system_prompt: str = "") -> dict[str, float]:
    """Запасная эвристика маршрутизации (используется, только если артефакт ML-роутера недоступен)."""
    weights = zero_weights()
    text = (user_text or "").strip()
    text_low = text.lower()
    words = re.findall(r"[\w\-]+", text_low, re.UNICODE)

    has_kz_chars = any(ch in _KZ_SPECIFIC_LETTERS for ch in text)
    has_kz_words = any(w in _KZ_MARKER_WORDS for w in words)

    if has_kz_chars or has_kz_words:
        weights["lora_kz_native"] = 0.75
        return weights

    cyrillic_cnt = len(re.findall(r"[а-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]", text))
    latin_cnt = len(re.findall(r"[a-zA-Z]", text))
    if cyrillic_cnt == 0 and latin_cnt >= 3:
        weights["lora_anime_rp"] = 0.30
        weights["lora_psyche"] = 0.25
        return weights

    is_emotional = any(root in text_low for root in _EMOTION_PSYCHE_ROOTS)
    has_rp_action = any(root in text_low for root in _RP_ACTION_ROOTS)
    has_logic = any(root in text_low for root in _RU_LOGIC_ROOTS)
    if has_logic and not has_rp_action and not is_emotional:
        weights["lora_ru_logic"] = 0.65
        return weights
    if is_emotional:
        weights["lora_psyche"] = 0.35
        weights["lora_anime_rp"] = 0.15
        return weights

    weights["lora_psyche"] = 0.25
    weights["lora_anime_rp"] = 0.25
    return weights


def route_lora_request(
    user_text: str,
    system_prompt: str = "",
    mode: str = "auto",
    model_tier: str = "1.5b",
    active_adapter_names: list[str] | None = None,
) -> dict[str, Any]:
    """
    Полная маршрутизация Multi-LoRA с метаданными и адаптацией под тир модели ('1.5b' или '3b'):
    возвращает {"weights": {...}, "intent": str, "confidence": float, "source": str, "model_tier": str}.
    В режиме 'auto' использует обученный MultiLoraMLRouter (0 MB VRAM, < 1 ms CPU),
    с прозрачным фолбэком на эвристику при отсутствии артефакта artifacts/lora_router.pkl.
    """
    clean_mode = (mode or "auto").strip().lower()
    eff_tier = "3b" if (model_tier or "").strip().lower() == "3b" else (
        resolve_model_tier("auto") if (model_tier or "").strip().lower() == "auto" else "1.5b"
    )

    if clean_mode in ("base", "none", "qwen_base", "no_lora"):
        return {
            "weights": zero_weights(tier=eff_tier, active_adapter_names=active_adapter_names),
            "intent": "manual:base",
            "confidence": 1.0,
            "source": "manual",
            "model_tier": eff_tier,
        }

    if clean_mode in ADAPTER_ALIASES:
        canonical = ADAPTER_ALIASES[clean_mode]
        weights = zero_weights(tier=eff_tier, active_adapter_names=active_adapter_names)
        if eff_tier == "3b" and canonical not in weights:
            # Мягкое сопоставление ручных 1.5B-алиасов к 3B-адаптерам при их наличии
            if canonical == "lora_kz_native" and "lora_kz_acting_3b" in weights:
                canonical = "lora_kz_acting_3b"
            elif canonical in ("lora_anime_rp", "lora_psyche") and "lora_ru_acting_3b" in weights:
                canonical = "lora_ru_acting_3b"
        if canonical in weights:
            weights[canonical] = 1.0
        return {
            "weights": weights,
            "intent": f"manual:{canonical}",
            "confidence": 1.0,
            "source": "manual",
            "model_tier": eff_tier,
        }

    ml_router = router_model.get_default_router()
    if ml_router.is_loaded or ml_router.artifact_path.exists():
        raw = ml_router.route(user_text)
        intent = raw["intent"]
        weights = adapt_weights_for_tier(
            intent=intent,
            tier=eff_tier,
            active_adapter_names=active_adapter_names,
            base_1_5b_weights=raw["weights"],
        )
        return {
            "weights": weights,
            "intent": intent,
            "confidence": raw["confidence"],
            "source": raw["source"],
            "model_tier": eff_tier,
        }

    fallback_weights = _heuristic_select_lora_weights(user_text, system_prompt)
    intent, conf = router_model.heuristic_route_intent(user_text)
    adapted = adapt_weights_for_tier(
        intent=intent,
        tier=eff_tier,
        active_adapter_names=active_adapter_names,
        base_1_5b_weights=fallback_weights,
    )
    return {
        "weights": adapted,
        "intent": intent,
        "confidence": round(float(conf), 4),
        "source": "heuristic_fallback",
        "model_tier": eff_tier,
    }


def select_lora_weights(
    user_text: str,
    system_prompt: str = "",
    mode: str = "auto",
    model_tier: str = "1.5b",
    active_adapter_names: list[str] | None = None,
) -> dict[str, float]:
    """
    Чистый маршрутизатор весов GGUF LoRA-адаптеров (в режиме 'auto' работает через MultiLoraMLRouter).
    """
    return route_lora_request(
        user_text=user_text,
        system_prompt=system_prompt,
        mode=mode,
        model_tier=model_tier,
        active_adapter_names=active_adapter_names,
    )["weights"]


def inject_kz_reminder_if_needed(
    messages: list[dict[str, str]],
    weights: dict[str, float],
    intent: str = "",
) -> list[dict[str, str]]:
    """
    При активном казахском адаптере (или казахском интенте на 3B Base) добавляет короткое
    system-напоминание непосредственно перед последним user-сообщением.
    """
    if not _is_kz_weights(weights, intent=intent) or not messages:
        return messages

    reminder_msg = {
        "role": "system",
        "content": "Жауапты тек табиғи қазақ тілінде, кейіпкердің мінезімен жаз.",
    }
    copy_msgs = [dict(m) for m in messages]
    for idx in range(len(copy_msgs) - 1, 0, -1):
        if copy_msgs[idx].get("role") == "user":
            copy_msgs.insert(idx, reminder_msg)
            return copy_msgs
    copy_msgs.append(reminder_msg)
    return copy_msgs


def _available_adapter_relpaths(tier: str = "1.5b") -> dict[str, str]:
    """Возвращает только реально существующие на диске относительные пути адаптеров (через '/')."""
    return get_tier_available_adapters(tier=tier)


class LlamaMultiLoraEngine:
    """
    Управляет единым процессом llama-server.exe на порту 8092 (RTX 3050 4GB).
    Поддерживает двойной тир моделей:
    - '3b': Qwen2.5-3B-Instruct Q4_K_M + q8_0 KV-Cache + Flash Attention (< 3.1 ГБ VRAM)
      с автоматическим подхватом 3B LoRA из checkpoints/stage3_3b/adapters_gguf/ (или Base-режим).
    - '1.5b': Qwen2.5-1.5B-Instruct Q4_K_M (~1.5 ГБ VRAM) + 4 адаптера Этапа 1.
    - 'auto': выбирает '3b' при наличии GGUF, иначе мягкий откат на '1.5b'.
    """

    def __init__(
        self,
        host: str = LLAMA_HOST,
        port: int = LLAMA_PORT,
        model_tier: str = "auto",
    ) -> None:
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self._requested_tier: str = (model_tier or "auto").strip().lower()
        self._active_tier: str = resolve_model_tier(self._requested_tier)
        self._loaded_adapters: list[str] = list(get_tier_available_adapters(self._active_tier).keys())
        self._proc: subprocess.Popen | None = None
        self._log_tail: deque[str] = deque(maxlen=80)
        self._hot_swap: bool = False
        self._adapter_ids: dict[str, int] = {}
        self._last_applied_weights: dict[str, float] | None = None
        self._async_lock: asyncio.Lock | None = None
        self._thread_lock = threading.RLock()

    @property
    def active_model_tier(self) -> str:
        if self.is_running():
            return self._active_tier
        return resolve_model_tier(self._requested_tier)

    @property
    def loaded_adapters(self) -> list[str]:
        if self.is_running():
            return list(self._loaded_adapters)
        return list(get_tier_available_adapters(self.active_model_tier).keys())

    def _get_async_lock(self) -> asyncio.Lock:
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        return self._async_lock

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _start_log_drainer(self, proc: subprocess.Popen) -> None:
        """Читает stdout/stderr llama-server.exe в фоне, чтобы Windows-пайп не переполнился и не заблокировал процесс."""
        self._log_tail.clear()
        if not proc.stdout:
            return

        def _drain() -> None:
            try:
                for line in proc.stdout:
                    cleaned = line.rstrip("\r\n")
                    if cleaned:
                        self._log_tail.append(cleaned)
            except Exception:
                pass

        threading.Thread(target=_drain, daemon=True).start()

    def _get_log_tail_text(self) -> str:
        return "\n".join(self._log_tail)[-1500:]

    def _wait_for_health(self, timeout_sec: float = 30.0) -> None:
        health_url = f"{self.base_url}/health"
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < timeout_sec:
            if self._proc is None or self._proc.poll() is not None:
                code = self._proc.returncode if self._proc else -1
                tail = self._get_log_tail_text()
                raise RuntimeError(f"llama-server завершился при запуске (код {code}):\n{tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        if data.get("status") == "ok":
                            return
            except Exception:
                pass
            time.sleep(0.25)
        tail = self._get_log_tail_text()
        self.stop()
        raise TimeoutError(f"llama-server не вышел в статус OK за {timeout_sec} сек.\nЛог:\n{tail}")

    def _fetch_loaded_adapter_ids(self, tier: str) -> dict[str, int]:
        """Запрашивает GET /lora-adapters и сопоставляет пути с каноническими именами адаптеров тира."""
        url = f"{self.base_url}/lora-adapters"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            items = json.loads(resp.read().decode("utf-8"))

        mapping: dict[str, int] = {}
        if not isinstance(items, list):
            return mapping

        _, files_map = get_tier_adapter_spec(tier)
        if tier == "3b":
            files_map = get_tier_available_adapters("3b") or files_map
        for item in items:
            aid = item.get("id")
            raw_path = str(item.get("path", "")).replace("\\", "/").lower()
            if aid is None:
                continue
            for name, rel in files_map.items():
                basename = Path(rel).name.lower()
                if basename in raw_path or name in raw_path:
                    mapping[name] = int(aid)
        return mapping

    def build_server_command(self, tier: str, extra_args: list[str] | None = None) -> list[str]:
        """Формирует точную CLI-команду запуска llama-server.exe (включая q8_0 KV-Cache и FA для 3B)."""
        model_rel = MODEL_TIER_FILES.get(tier, MODEL_TIER_FILES["1.5b"])
        cmd = [
            str(LLAMA_SERVER_EXE),
            "--host", self.host,
            "--port", str(self.port),
            "-m", model_rel,
            "-c", "2048",
            "-np", "1",
            "-ngl", "99",
        ]
        if tier == "3b":
            caps = detect_server_capabilities()
            if caps["kv_cache_quant"]:
                cmd.extend(["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
            if caps["flash_attn"]:
                if caps["flash_attn_takes_value"]:
                    cmd.extend(["--flash-attn", "on"])
                else:
                    cmd.append("-fa")
        if extra_args:
            cmd.extend(extra_args)
        return cmd

    def _spawn_server(self, tier: str, extra_args: list[str]) -> None:
        model_rel = MODEL_TIER_FILES.get(tier, MODEL_TIER_FILES["1.5b"])
        model_full = PROJECT_ROOT / model_rel
        if not LLAMA_SERVER_EXE.exists():
            raise FileNotFoundError(
                f"Не найден {LLAMA_SERVER_EXE}. Запустите setup_stage2_engine.py для установки llama.cpp."
            )
        if not model_full.exists():
            raise FileNotFoundError(
                f"Не найдена модель {model_full}. Запустите setup_stage2_engine.py или scripts/download_3b_model.py."
            )

        cmd = self.build_server_command(tier=tier, extra_args=extra_args)

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        self._start_log_drainer(self._proc)
        self._wait_for_health(timeout_sec=30.0)
        self._active_tier = tier

    def start(
        self,
        initial_weights: dict[str, float] | None = None,
        model_tier: str | None = None,
    ) -> None:
        """Запускает llama-server.exe для выбранного тира ('auto' | '3b' | '1.5b')."""
        with self._thread_lock:
            target_tier = resolve_model_tier(model_tier or self._requested_tier)
            if self.is_running():
                if self._active_tier == target_tier:
                    return
                # Освобождаем VRAM перед сменой тира модели (никогда не держим два процесса на 4 ГБ VRAM)
                self.stop()

            order, _ = get_tier_adapter_spec(target_tier)
            avail = get_tier_available_adapters(target_tier)
            hot_supported = supports_hot_lora_swap()

            # Если для тира (например, 3B Base) адаптеров на диске еще нет — запускаем чистую модель без --lora
            if not avail:
                self._spawn_server(target_tier, [])
                self._hot_swap = False
                self._adapter_ids = {}
                self._loaded_adapters = []
                self._last_applied_weights = {}
                return

            if hot_supported:
                lora_list = ",".join(avail[name] for name in order if name in avail)
                self._spawn_server(target_tier, ["--lora", lora_list, "--lora-init-without-apply"])
                self._hot_swap = True
                self._loaded_adapters = [name for name in order if name in avail]
                try:
                    self._adapter_ids = self._fetch_loaded_adapter_ids(target_tier)
                except Exception as exc:
                    print(f"[LlamaEngine] Не удалось получить /lora-adapters ({exc}), переход на --lora-scaled.")
                    self.stop()
                    self._hot_swap = False

            if not self._hot_swap:
                target_w = initial_weights or zero_weights(tier=target_tier, active_adapter_names=list(avail.keys()))
                scaled_parts = []
                for name in order:
                    w = round(float(target_w.get(name, 0.0)), 3)
                    if w > 0.0 and name in avail:
                        scaled_parts.append(f"{avail[name]}:{w:.2f}")
                extra = ["--lora-scaled", ",".join(scaled_parts)] if scaled_parts else []
                self._spawn_server(target_tier, extra)
                self._loaded_adapters = [name for name in order if name in avail and float(target_w.get(name, 0.0)) > 0.0]
                self._last_applied_weights = {k: round(float(target_w.get(k, 0.0)), 3) for k in avail}
                return

            if initial_weights:
                self.apply_lora_weights(initial_weights, model_tier=target_tier)
            else:
                self._last_applied_weights = zero_weights(tier=target_tier, active_adapter_names=self._loaded_adapters)

    def stop(self) -> None:
        """Корректно завершает процесс llama-server.exe и освобождает VRAM."""
        with self._thread_lock:
            proc = self._proc
            self._proc = None
            self._adapter_ids = {}
            self._loaded_adapters = []
            self._last_applied_weights = None
            self._hot_swap = False

            if proc is not None:
                pid = proc.pid
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=4)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                if os.name == "nt" and pid and proc.poll() is None:
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/PID", str(pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                        )
                    except Exception:
                        pass
                if proc.stdout:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass

    def apply_lora_weights(
        self,
        weights: dict[str, float],
        model_tier: str | None = None,
    ) -> dict[str, float]:
        """
        Применяет указанные веса LoRA-адаптеров для активного тира:
        - В Base-режиме (без адаптеров на диске) ничего не отправляет в /lora-adapters.
        - В hot-swap режиме отправляет POST /lora-adapters только при фактическом изменении весов.
        """
        with self._thread_lock:
            target_tier = resolve_model_tier(model_tier or self._requested_tier)
            if not self.is_running() or self._active_tier != target_tier:
                self.start(weights, model_tier=target_tier)
                if not self._hot_swap:
                    return dict(self._last_applied_weights or {})

            if not self._loaded_adapters:
                self._last_applied_weights = {}
                return {}

            normalized = {k: round(float(weights.get(k, 0.0)), 3) for k in self._loaded_adapters}
            if self._last_applied_weights == normalized:
                return dict(normalized)

            if self._hot_swap and self._adapter_ids:
                payload = []
                for name, aid in self._adapter_ids.items():
                    payload.append({"id": aid, "scale": normalized.get(name, 0.0)})
                try:
                    req = urllib.request.Request(
                        f"{self.base_url}/lora-adapters",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        if resp.status in (200, 204):
                            self._last_applied_weights = normalized
                            return dict(normalized)
                except Exception as exc:
                    print(f"[LlamaEngine] Ошибка POST /lora-adapters ({exc}), перезапуск с --lora-scaled.")

            # Fallback: перезапуск только при фактическом изменении конфигурации
            self.stop()
            order, _ = get_tier_adapter_spec(target_tier)
            avail = get_tier_available_adapters(target_tier)
            scaled_parts = [
                f"{avail[name]}:{normalized[name]:.2f}"
                for name in order
                if normalized.get(name, 0.0) > 0.0 and name in avail
            ]
            extra = ["--lora-scaled", ",".join(scaled_parts)] if scaled_parts else []
            self._spawn_server(target_tier, extra)
            self._hot_swap = False
            self._loaded_adapters = [name for name in order if normalized.get(name, 0.0) > 0.0 and name in avail]
            self._last_applied_weights = normalized
            return dict(normalized)

    async def stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        weights: dict[str, float],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
        cache_prompt: bool = True,
        model_tier: str | None = None,
        router_intent: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Асинхронный стриминг ответа от llama-server (/v1/chat/completions)
        с точным замером TTFT_ms и TPS без блокировки FastAPI event loop.
        """
        lock = self._get_async_lock()
        async with lock:
            applied_weights = await asyncio.to_thread(self.apply_lora_weights, weights, model_tier)
            active_tier = self._active_tier
            adaptive_sp = get_sampling_params(applied_weights, intent=router_intent)
            effective_messages = inject_kz_reminder_if_needed(messages, applied_weights, intent=router_intent)

            if active_tier == "3b":
                final_model_label = (
                    "Qwen2.5-3B GGUF + Multi-LoRA"
                    if any(v > 0.0 for v in applied_weights.values())
                    else "Qwen2.5-3B GGUF (Base)"
                )
            else:
                final_model_label = "Qwen2.5-1.5B GGUF + Multi-LoRA"

            payload = {
                "messages": effective_messages,
                "max_tokens": int(max_tokens if max_tokens is not None else adaptive_sp["max_tokens"]),
                "temperature": float(temperature if temperature is not None else adaptive_sp["temperature"]),
                "top_p": float(top_p if top_p is not None else adaptive_sp["top_p"]),
                "repeat_penalty": float(repeat_penalty if repeat_penalty is not None else adaptive_sp["repeat_penalty"]),
                "cache_prompt": cache_prompt,
                "stream": True,
            }
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            q: queue.Queue[tuple[str, Any]] = queue.Queue()
            t_start = time.perf_counter()

            def _reader_worker() -> None:
                first_token_time: float | None = None
                ttft_ms = 0.0
                token_count = 0
                server_timings: dict[str, Any] = {}
                full_chunks: list[str] = []

                try:
                    with urllib.request.urlopen(req, timeout=30.0) as resp:
                        for raw_line in resp:
                            line = raw_line.decode("utf-8", errors="ignore").strip()
                            if not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                packet = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue

                            if isinstance(packet.get("timings"), dict):
                                server_timings = packet["timings"]

                            choices = packet.get("choices", [])
                            if not choices:
                                continue
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                now = time.perf_counter()
                                if first_token_time is None:
                                    first_token_time = now
                                    ttft_ms = round((first_token_time - t_start) * 1000.0, 1)
                                token_count += 1
                                full_chunks.append(content)
                                gen_elapsed = max(now - (first_token_time or t_start), 1e-3)
                                live_tps = round(token_count / gen_elapsed, 1)
                                q.put((
                                    "token",
                                    {
                                        "event": "token",
                                        "token": content,
                                        "token_id": token_count,
                                        "prob": 0.95,
                                        "ttft_ms": ttft_ms,
                                        "tokens_per_sec": live_tps,
                                        "lora_weights": applied_weights,
                                        "done": False,
                                    },
                                ))

                    t_end = time.perf_counter()
                    if ttft_ms == 0.0:
                        ttft_ms = round((t_end - t_start) * 1000.0, 1)
                    if server_timings.get("predicted_per_second"):
                        final_tps = round(float(server_timings["predicted_per_second"]), 1)
                        total_tokens = int(server_timings.get("predicted_n", token_count))
                    else:
                        gen_elapsed = max(t_end - (first_token_time or t_start), 1e-3)
                        total_tokens = token_count
                        final_tps = round(total_tokens / gen_elapsed, 1)

                    q.put((
                        "done",
                        {
                            "event": "done",
                            "done": True,
                            "total_tokens": total_tokens,
                            "ttft_ms": ttft_ms,
                            "tokens_per_sec": final_tps,
                            "lora_weights": applied_weights,
                            "active_model_tier": active_tier,
                            "loaded_adapters": list(self._loaded_adapters),
                            "full_text": "".join(full_chunks),
                            "final_model": final_model_label,
                        },
                    ))
                except Exception as exc:
                    q.put(("error", str(exc)))

            worker = threading.Thread(target=_reader_worker, daemon=True)
            worker.start()

            while True:
                kind, payload_item = await asyncio.to_thread(q.get)
                if kind == "token":
                    yield payload_item
                elif kind == "done":
                    yield payload_item
                    break
                elif kind == "error":
                    raise RuntimeError(f"Ошибка стриминга llama-server: {payload_item}")


engine = LlamaMultiLoraEngine()
atexit.register(engine.stop)

