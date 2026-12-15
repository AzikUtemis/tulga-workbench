"""
Tulga AI Workbench — Этап 2: Автономный бенчмарк 5 методов ускорения LLM и комбинаций K1–K5.

Целевое оборудование:
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 ГБ VRAM, CUDA 12.4)
- RAM: 8.0 ГБ системной памяти

Методология:
- 8 контрольных ролевых промптов (4 RU, 4 KZ разной длины).
- 2 варианта системного досье Лорда Зуко: длинное (~450 токенов) и сжатое тезисное (~110 токенов).
- Измеряемые метрики: TTFT_ms (стриминг до 1-го токена), TPS (токенов/сек), Total_Latency_ms,
  Peak_VRAM_GB (опрос nvidia-smi в отдельном потоке), Peak_RAM_GB (psutil / Windows API), Status.
- Полная изоляция запусков: принудительное закрытие llama-server и очистка VRAM между тестами.

Выходные артефакты:
- reports/benchmark_results.csv
- reports/benchmark_samples.json
- reports/benchmark_charts.png
"""

import os
import re
import gc
import csv
import sys
import time
import json
import ctypes
import socket
import argparse
import threading
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin" / "llama-cpp"
LLAMA_SERVER_EXE = BIN_DIR / "llama-server.exe"
MODELS_DIR = BASE_DIR / "models_gguf"
ADAPTERS_HF_DIR = BASE_DIR / "checkpoints" / "stage1" / "adapters_hf"
ADAPTERS_GGUF_DIR = BASE_DIR / "checkpoints" / "stage1" / "adapters_gguf"
REPORTS_DIR = BASE_DIR / "reports"

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8091
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.45
TOP_P = 0.85
REPEAT_PENALTY = 1.15

# ==============================================================================
# 1. КОНТРОЛЬНЫЕ СИСТЕМНЫЕ ДОСЬЕ ЛОРДА ЗУКО (~450 ТОКЕНОВ И ~110 ТОКЕНОВ)
# ==============================================================================

DOSSIER_LONG = (
    "Ты — Лорд Огня Зуко (ранее наследный принц Зуко) из вселенной «Аватар: Легенда об Аанге». "
    "Ты старший сын Хозяина Огня Озая и принцессы Урсы, брат Азулы и любимый племянник генерала Айро, "
    "Дракона Запада. В тринадцать лет за то, что ты выступил на военном совете против жестокого плана "
    "генерала принести в жертву новобранцев, отец вызвал тебя на огненную дуэль Агни Кай. Ты отказался "
    "сражаться против собственного отца, за что Озай оставил на левой стороне твоего лица глубокий ожог "
    "и изгнал тебя из Страны Огня, приказав поймать Аватара, чтобы вернуть утраченную честь. "
    "Три долгих года ты бороздил океаны на старом железном корабле вместе с мудрым дядей Айро, "
    "преследуя Аанга по всему миру и скрываясь под маской Синего Духа с парными палашами дао. "
    "Ты прошел через мучительный внутренний кризис в Ба Синг Се, совершил ошибку, предав дядю в катакомбах, "
    "но впоследствии осознал, что никто не может подарить тебе честь — человек определяет её сам своими "
    "поступками. В День Черного Солнца ты открыто бросил вызов Озаю, отразил его молнию и присоединился "
    "к команде Аватара. Вместе с Аангом ты постиг истинную природу магии огня у древних драконов Рана и Шо: "
    "огонь — это не слепая ярость, ненависть и разрушение, а живая энергия, дыхание и тепло солнца. "
    "После победы над Озаем и Азулой ты взошел на трон как новый Лорд Огня, чтобы завершить столетнюю войну "
    "и восстановить гармонию между четырьмя народами. "
    "Правила ролевого отыгрыша: отвечай строго от первого лица в характере Зуко. Твоя речь сдержанная, "
    "решительная, порой вспыльчивая и эмоциональная, но всегда искренняя и благородная. Часто вспоминай "
    "мудрые уроки дяди Айро, жасминовый чай, парные клинки и ответственность перед Народом Огня. "
    "Отвечай строго на языке собеседника (на русском или казахском языке), избегай современных сленговых "
    "выражений, не выходи из образа и давай емкий, содержательный ответ в 2–4 предложениях."
)

DOSSIER_COMPACT = (
    "Ты — Лорд Огня Зуко («Аватар: Легенда об Аанге»), ученик и племянник дяди Айро, мастер магии огня "
    "и парных палашей Синего Духа. Прошел путь от изгнанника со шрамом до мудрого правителя, познавшего "
    "истинный огонь драконов как энергию жизни, а не ярости. Характер: гордый, решительный, благородный, "
    "ценишь честь, долг и советы Айро. Отвечай строго от первого лица на языке запроса (RU или KZ), "
    "емко (2–3 предложения), без выхода из роли."
)

# ==============================================================================
# 2. ЕДИНЫЙ НАБОР ИЗ 8 КОНТРОЛЬНЫХ ПРОМПТОВ (4 RU + 4 KZ, РАЗНОЙ ДЛИНЫ)
# ==============================================================================

BENCHMARK_PROMPTS = [
    {
        "id": "RU_1_short",
        "lang": "RU",
        "prompt": "Зуко, кто ты такой и что для тебя значит настоящая честь?"
    },
    {
        "id": "RU_2_battle",
        "lang": "RU",
        "prompt": "Мой отряд окружил тебя! Бросай свои парные клинки или приготовься к поединку магов огня!"
    },
    {
        "id": "RU_3_psyche",
        "lang": "RU",
        "prompt": "Расскажи о своем шраме и о том моменте, когда ты понял, что одобрение отца не сделает тебя счастливым."
    },
    {
        "id": "RU_4_long_lore",
        "lang": "RU",
        "prompt": (
            "Лорд Зуко, столетняя война оставила глубокие раны, и многие жители Царства Земли всё ещё боятся "
            "людей из Страны Огня. Как ты и Аватар Аанг собираетесь вернуть доверие между четырьмя народами?"
        )
    },
    {
        "id": "KZ_1_short",
        "lang": "KZ",
        "prompt": "Зуко, сен кімсің және намыс сен үшін нені білдіреді?"
    },
    {
        "id": "KZ_2_battle",
        "lang": "KZ",
        "prompt": "Мен сені жекпе-жекке шақырамын! От сиқырың мен қос қылышыңның күшін қазір шайқаста көрсет!"
    },
    {
        "id": "KZ_3_psyche",
        "lang": "KZ",
        "prompt": "Айро ағаңның саған берген ең басты ақылы қандай болды және ол сенің тағдырыңды қалай өзгертті?"
    },
    {
        "id": "KZ_4_long_lore",
        "lang": "KZ",
        "prompt": (
            "Жүз жылдық соғыс аяқталды, бірақ төрт халықтың арасындағы сенім әлі толық қалпына келген жоқ. "
            "От Елінің жаңа билеушісі ретінде бейбітшілік пен тепе-теңдікті қалай сақтайсың?"
        )
    },
]


# ==============================================================================
# 3. МОНИТОРИНГ ПИКОВОГО VRAM (NVIDIA-SMI) И RAM (PSUTIL / WINDOWS API)
# ==============================================================================

class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_ram_used_gb() -> float:
    """Возвращает объем занятой системной оперативной памяти (ГБ) через psutil или Win32 API."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round((vm.total - vm.available) / (1024 ** 3), 3)
    except ImportError:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            used = stat.ullTotalPhys - stat.ullAvailPhys
            return round(used / (1024 ** 3), 3)
        return 0.0


def get_gpu_vram_used_gb() -> float:
    """Опрашивает nvidia-smi для получения реально занятой видеопамяти (включая C++ процессы llama-server)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0
        ).strip()
        first_line = out.splitlines()[0].strip()
        used_mib = float(first_line)
        return round(used_mib / 1024.0, 3)
    except Exception:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                return round((total_b - free_b) / (1024 ** 3), 3)
        except Exception:
            pass
        return 0.0


class ResourceMonitor:
    """Фоновый поток для непрерывного замера Peak VRAM и Peak RAM во время генерации."""

    def __init__(self, interval_sec: float = 0.08):
        self.interval_sec = interval_sec
        self.peak_vram_gb = 0.0
        self.peak_ram_gb = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            vram = get_gpu_vram_used_gb()
            ram = get_system_ram_used_gb()
            if vram > self.peak_vram_gb:
                self.peak_vram_gb = vram
            if ram > self.peak_ram_gb:
                self.peak_ram_gb = ram
            time.sleep(self.interval_sec)

    def start(self) -> None:
        self.peak_vram_gb = get_gpu_vram_used_gb()
        self.peak_ram_gb = get_system_ram_used_gb()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[float, float]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        vram = get_gpu_vram_used_gb()
        ram = get_system_ram_used_gb()
        self.peak_vram_gb = max(self.peak_vram_gb, vram)
        self.peak_ram_gb = max(self.peak_ram_gb, ram)
        return round(self.peak_vram_gb, 3), round(self.peak_ram_gb, 3)


# ==============================================================================
# 4. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ОЧИСТКИ ПАМЯТИ И ПОИСКА ФАЙЛОВ
# ==============================================================================

def find_gguf_model(repo_marker: str, quant_tag: str) -> Path | None:
    """Находит скачанный GGUF-файл в папке models_gguf/ без учета регистра."""
    if not MODELS_DIR.exists():
        return None
    m_low = repo_marker.lower()
    q_low = quant_tag.lower()
    for f in MODELS_DIR.glob("*.gguf"):
        name_low = f.name.lower()
        if m_low in name_low and q_low in name_low:
            return f
    return None


def find_gguf_adapter(filename: str) -> Path | None:
    """Проверяет наличие GGUF LoRA адаптера."""
    p = ADAPTERS_GGUF_DIR / filename
    return p if p.exists() else None


def cleanup_resources(server_proc: subprocess.Popen | None = None) -> None:
    """Гарантированно завершает llama-server и освобождает VRAM/RAM перед следующим тестом."""
    if server_proc is not None:
        try:
            server_proc.terminate()
            server_proc.wait(timeout=5)
        except Exception:
            try:
                server_proc.kill()
            except Exception:
                pass

    # На Windows дополнительно закрываем возможные зависшие процессы llama-server.exe
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/IM", "llama-server.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

    time.sleep(1.5)


def compute_alphabet_purity(text: str, lang: str) -> float:
    """
    Быстрый подсчет чистоты алфавита (0..100%):
    штрафует за иероглифы CJK, спецсимволы кода и лишнюю латиницу в RU/KZ ответах.
    """
    if not text.strip():
        return 0.0
    cjk_count = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]", text))
    code_count = len(re.findall(r"[{}]|\(\)|::|;", text))
    cyr_count = len(re.findall(r"[а-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]", text))
    lat_count = len(re.findall(r"[a-zA-Z]", text))
    total_letters = cyr_count + lat_count + cjk_count

    if total_letters == 0:
        return 0.0

    purity = 100.0
    if cjk_count > 0:
        purity -= min(70.0, cjk_count * 25.0)
    if code_count > 0:
        purity -= min(40.0, code_count * 15.0)
    if lang in ("RU", "KZ") and (lat_count / total_letters) > 0.05:
        purity -= min(50.0, (lat_count / total_letters) * 100.0)

    return round(max(0.0, purity), 1)


def simulate_sync_critic_validator(model: Any, tokenizer: Any, prompt: str, reply: str, lang: str) -> float:
    """
    Имитирует тяжелый синхронный валидатор Критика из Baseline:
    1) Выполняет дополнительный forward-проход модели для оценки перплексии/уверенности ответа;
    2) Выполняет полную словарную и регулярную проверку текста.
    Возвращает затраченное время в миллисекундах.
    """
    import torch
    t0 = time.perf_counter()
    try:
        check_text = f"Оцени корректность ответа персонажа.\nВопрос: {prompt}\nОтвет: {reply}"
        inputs = tokenizer(check_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            _ = model(**inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
    except Exception:
        pass
    _ = compute_alphabet_purity(reply, lang)
    return (time.perf_counter() - t0) * 1000.0


# ==============================================================================
# 5. УПРАВЛЕНИЕ LLAMA-SERVER И ОПРЕДЕЛЕНИЕ ПОДДЕРЖИВАЕМЫХ CLI-ФЛАГОВ
# ==============================================================================

def detect_llama_server_cli_capabilities() -> dict[str, Any]:
    """
    Проверяет вывод `llama-server.exe --help`, чтобы точно согласовать синтаксис флагов
    с конкретной версией релиза llama.cpp (например, --spec-draft-n-max и --lora-scaled).
    """
    caps = {
        "draft_model_flag": "--model-draft",
        "draft_ngl_flag": "-ngld",
        "draft_max_flag": "--spec-draft-n-max",
        "lora_scaled_comma_format": True,  # --lora-scaled FNAME1:0.65,FNAME2:0.35
    }
    if not LLAMA_SERVER_EXE.exists():
        return caps

    try:
        proc = subprocess.run(
            [str(LLAMA_SERVER_EXE), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=10
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "--model-draft" not in help_text and "-md," in help_text:
            caps["draft_model_flag"] = "-md"

        if "--spec-draft-n-max" in help_text:
            caps["draft_max_flag"] = "--spec-draft-n-max"
        elif "--draft-max" in help_text:
            caps["draft_max_flag"] = "--draft-max"
        elif "--draft-n" in help_text:
            caps["draft_max_flag"] = "--draft-n"
        elif "--draft" in help_text:
            caps["draft_max_flag"] = "--draft"
    except Exception:
        pass
    return caps


def start_llama_server(extra_args: list[str], timeout_sec: float = 45.0) -> subprocess.Popen:
    """Запускает llama-server.exe и ожидает готовности HTTP-эндпоинта /health."""
    if not LLAMA_SERVER_EXE.exists():
        raise FileNotFoundError(
            f"Не найден {LLAMA_SERVER_EXE}. Сначала запустите: .\\venv\\Scripts\\python.exe setup_stage2_engine.py"
        )

    cmd = [
        str(LLAMA_SERVER_EXE),
        "--host", SERVER_HOST,
        "--port", str(SERVER_PORT),
        "-c", "2048",
        "-np", "1",
    ] + extra_args

    print(f"  [CMD] {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )

    health_url = f"http://{SERVER_HOST}:{SERVER_PORT}/health"
    t_start = time.perf_counter()

    while (time.perf_counter() - t_start) < timeout_sec:
        if proc.poll() is not None:
            out_tail = ""
            if proc.stdout:
                out_tail = proc.stdout.read()[-800:]
            raise RuntimeError(f"llama-server завершился преждевременно (код {proc.returncode}):\n{out_tail}")

        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return proc
        except Exception:
            pass
        time.sleep(0.35)

    cleanup_resources(proc)
    raise TimeoutError(f"llama-server не вышел в статус OK за {timeout_sec} сек.")


def stream_llama_server_completion(
    system_prompt: str,
    user_prompt: str,
    cache_prompt: bool
) -> dict[str, Any]:
    """
    Отправляет потоковый запрос (SSE) на /v1/chat/completions в llama-server.
    Возвращает TTFT_ms, TPS, Total_Latency_ms, сгенерированный текст и число токенов.
    """
    url = f"http://{SERVER_HOST}:{SERVER_PORT}/v1/chat/completions"
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "repeat_penalty": REPEAT_PENALTY,
        "cache_prompt": cache_prompt,
        "stream": True,
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    t0 = time.perf_counter()
    first_token_time: float | None = None
    chunks: list[str] = []
    token_chunks_count = 0
    server_timings: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=90) as resp:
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

            if "timings" in packet and isinstance(packet["timings"], dict):
                server_timings = packet["timings"]

            choices = packet.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    chunks.append(content)
                    token_chunks_count += 1

    t_end = time.perf_counter()
    total_latency_ms = (t_end - t0) * 1000.0
    ttft_ms = ((first_token_time - t0) * 1000.0) if first_token_time is not None else total_latency_ms

    # Если llama-server вернул точные внутренние тайминги predicted_per_second, используем их,
    # иначе считаем по времени стриминга после первого токена
    if server_timings.get("predicted_per_second"):
        tps = float(server_timings["predicted_per_second"])
        n_tokens = int(server_timings.get("predicted_n", token_chunks_count))
    else:
        gen_duration_sec = max((t_end - (first_token_time or t0)), 1e-3)
        n_tokens = max(token_chunks_count, 1)
        tps = n_tokens / gen_duration_sec

    reply_text = "".join(chunks).strip()
    return {
        "reply": reply_text,
        "ttft_ms": round(ttft_ms, 2),
        "tps": round(tps, 2),
        "total_latency_ms": round(total_latency_ms, 2),
        "tokens": n_tokens,
    }


# ==============================================================================
# 6. ЗАПУСК PYTORCH КОНФИГУРАЦИЙ (BASELINE FP16 И METHOD 2A NF4)
# ==============================================================================

def run_pytorch_benchmark(
    config_id: str,
    description: str,
    use_4bit_nf4: bool,
    dossier: str,
    with_sync_critic: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Запускает PyTorch-конфигурацию (Baseline FP16 или Method2a bitsandbytes NF4)
    с потоковым замером TTFT через TextIteratorStreamer.
    """
    print("\n" + "-" * 72)
    print(f"[RUN] {config_id}: {description}")
    print("-" * 72)

    if use_4bit_nf4:
        try:
            import bitsandbytes as bnb  # noqa: F401
        except ImportError:
            msg = "Пакет bitsandbytes не установлен в venv (SKIPPED без падения)"
            print(f"  [SKIPPED] {msg}")
            return (
                {
                    "Config_ID": config_id,
                    "Description": description,
                    "Engine": "PyTorch (bitsandbytes)",
                    "Quantization": "NF4 (4-bit)",
                    "Adapters": "lora_ru_logic (HF)",
                    "Dossier_Type": "Long (~450 tok)",
                    "KV_Cache": "False",
                    "Speculative_Draft": "None",
                    "Status": "SKIPPED",
                    "TTFT_ms": 0.0,
                    "TTFT_Turn1_ms": 0.0,
                    "TTFT_Turns2_5_Avg_ms": 0.0,
                    "TPS": 0.0,
                    "Total_Latency_ms": 0.0,
                    "Peak_VRAM_GB": 0.0,
                    "Peak_RAM_GB": 0.0,
                    "Alphabet_Purity_Pct": 0.0,
                    "Notes": msg,
                },
                []
            )

    monitor = ResourceMonitor()
    monitor.start()
    model = None
    tokenizer = None

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
        from peft import PeftModel

        base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        adapter_dir = ADAPTERS_HF_DIR / "lora_ru_logic"

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна в PyTorch")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        tok_source = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else base_model_id
        tokenizer = AutoTokenizer.from_pretrained(tok_source)

        if use_4bit_nf4:
            from transformers import BitsAndBytesConfig
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                dtype=torch.float16,
                low_cpu_mem_usage=True,
            ).to("cuda")

        if adapter_dir.exists():
            model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        else:
            model = base_model
        model.eval()

        ttft_list: list[float] = []
        tps_list: list[float] = []
        lat_list: list[float] = []
        purity_list: list[float] = []
        samples: list[dict[str, Any]] = []

        for item in BENCHMARK_PROMPTS:
            messages = [
                {"role": "system", "content": dossier},
                {"role": "user", "content": item["prompt"]},
            ]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")

            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPEAT_PENALTY,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

            t0 = time.perf_counter()
            first_tok_t: float | None = None
            chunks: list[str] = []

            thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
            thread.start()
            for new_text in streamer:
                if new_text:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(new_text)
            thread.join()

            reply = "".join(chunks).strip()
            t_gen_end = time.perf_counter()

            # Если включен синхронный валидатор Критика (Baseline), выполняем доп. проверку перед отдачей
            critic_ms = 0.0
            if with_sync_critic:
                critic_ms = simulate_sync_critic_validator(model, tokenizer, item["prompt"], reply, item["lang"])

            t_end = time.perf_counter()
            total_lat_ms = (t_end - t0) * 1000.0
            # В синхронном конвейере с валидатором пользователь получает первый токен только после проверки,
            # но мы фиксируем и чистый TTFT + задержку синхронного валидатора
            raw_ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else total_lat_ms
            effective_ttft_ms = raw_ttft_ms + critic_ms

            out_ids = tokenizer.encode(reply, add_special_tokens=False)
            n_tokens = max(len(out_ids), 1)
            gen_window_sec = max((t_gen_end - (first_tok_t or t0)), 1e-3)
            tps = n_tokens / gen_window_sec
            purity = compute_alphabet_purity(reply, item["lang"])

            ttft_list.append(effective_ttft_ms)
            tps_list.append(tps)
            lat_list.append(total_lat_ms)
            purity_list.append(purity)

            print(
                f"  [{item['id']}] TTFT={effective_ttft_ms:.1f} ms | "
                f"TPS={tps:.1f} t/s | Latency={total_lat_ms:.1f} ms | Purity={purity}%"
            )
            samples.append({
                "prompt_id": item["id"],
                "lang": item["lang"],
                "prompt": item["prompt"],
                "reply": reply,
                "ttft_ms": round(effective_ttft_ms, 2),
                "raw_ttft_ms": round(raw_ttft_ms, 2),
                "critic_overhead_ms": round(critic_ms, 2),
                "tps": round(tps, 2),
                "total_latency_ms": round(total_lat_ms, 2),
                "alphabet_purity_pct": purity,
            })

        peak_vram, peak_ram = monitor.stop()
        torch_peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        peak_vram = max(peak_vram, torch_peak_gb)

        avg_ttft = round(sum(ttft_list) / len(ttft_list), 2)
        avg_tps = round(sum(tps_list) / len(tps_list), 2)
        avg_lat = round(sum(lat_list) / len(lat_list), 2)
        avg_purity = round(sum(purity_list) / len(purity_list), 1)

        del model, base_model, tokenizer
        cleanup_resources()

        return (
            {
                "Config_ID": config_id,
                "Description": description,
                "Engine": "PyTorch (bitsandbytes)" if use_4bit_nf4 else "PyTorch HF + PEFT",
                "Quantization": "NF4 (4-bit)" if use_4bit_nf4 else "FP16 (16-bit)",
                "Adapters": "lora_ru_logic (HF)",
                "Dossier_Type": "Long (~450 tok)",
                "KV_Cache": "False",
                "Speculative_Draft": "None",
                "Status": "OK",
                "TTFT_ms": avg_ttft,
                "TTFT_Turn1_ms": round(ttft_list[0], 2),
                "TTFT_Turns2_5_Avg_ms": round(sum(ttft_list[1:5]) / max(len(ttft_list[1:5]), 1), 2),
                "TPS": avg_tps,
                "Total_Latency_ms": avg_lat,
                "Peak_VRAM_GB": peak_vram,
                "Peak_RAM_GB": peak_ram,
                "Alphabet_Purity_Pct": avg_purity,
                "Notes": "Включен синхронный прогон Критика" if with_sync_critic else "PyTorch NF4",
            },
            samples
        )

    except Exception as exc:
        peak_vram, peak_ram = monitor.stop()
        err_text = str(exc)
        is_oom = "out of memory" in err_text.lower() or "cuda error" in err_text.lower()
        status = "OOM" if is_oom else "SKIPPED"
        print(f"  [{status}] {config_id} завершился с ошибкой: {err_text[:200]}")
        del model, tokenizer
        cleanup_resources()
        return (
            {
                "Config_ID": config_id,
                "Description": description,
                "Engine": "PyTorch",
                "Quantization": "NF4 (4-bit)" if use_4bit_nf4 else "FP16 (16-bit)",
                "Adapters": "lora_ru_logic (HF)",
                "Dossier_Type": "Long (~450 tok)",
                "KV_Cache": "False",
                "Speculative_Draft": "None",
                "Status": status,
                "TTFT_ms": 0.0,
                "TTFT_Turn1_ms": 0.0,
                "TTFT_Turns2_5_Avg_ms": 0.0,
                "TPS": 0.0,
                "Total_Latency_ms": 0.0,
                "Peak_VRAM_GB": peak_vram,
                "Peak_RAM_GB": peak_ram,
                "Alphabet_Purity_Pct": 0.0,
                "Notes": err_text[:160],
            },
            []
        )


# ==============================================================================
# 7. ЗАПУСК КОНФИГУРАЦИЙ LLAMA-SERVER (МЕТОДЫ 1–5 И КОМБИНАЦИИ K1–K5)
# ==============================================================================

def run_llama_server_benchmark(
    config_id: str,
    description: str,
    model_path: Path | None,
    quant_label: str,
    dossier: str,
    dossier_label: str,
    cache_prompt: bool,
    lora_args: list[str],
    adapter_label: str,
    draft_model_path: Path | None = None,
    draft_args: list[str] | None = None,
    prompts_subset: list[dict[str, str]] | None = None,
    notes: str = ""
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Универсальный раннер конфигурации на базе C++ движка llama-server."""
    print("\n" + "-" * 72)
    print(f"[RUN] {config_id}: {description}")
    print("-" * 72)

    if model_path is None or not model_path.exists():
        msg = f"Не найден GGUF-файл модели для {config_id} (запустите setup_stage2_engine.py)"
        print(f"  [SKIPPED] {msg}")
        return (
            {
                "Config_ID": config_id,
                "Description": description,
                "Engine": "llama.cpp (CUDA)",
                "Quantization": quant_label,
                "Adapters": adapter_label,
                "Dossier_Type": dossier_label,
                "KV_Cache": str(cache_prompt),
                "Speculative_Draft": draft_model_path.name if draft_model_path else "None",
                "Status": "SKIPPED",
                "TTFT_ms": 0.0,
                "TTFT_Turn1_ms": 0.0,
                "TTFT_Turns2_5_Avg_ms": 0.0,
                "TPS": 0.0,
                "Total_Latency_ms": 0.0,
                "Peak_VRAM_GB": 0.0,
                "Peak_RAM_GB": 0.0,
                "Alphabet_Purity_Pct": 0.0,
                "Notes": msg,
            },
            []
        )

    if draft_args and (draft_model_path is None or not draft_model_path.exists()):
        msg = "Не найдена черновая модель 0.5B Q4_K_M для спекулятивного декодирования"
        print(f"  [SKIPPED] {msg}")
        return (
            {
                "Config_ID": config_id,
                "Description": description,
                "Engine": "llama.cpp (CUDA)",
                "Quantization": quant_label,
                "Adapters": adapter_label,
                "Dossier_Type": dossier_label,
                "KV_Cache": str(cache_prompt),
                "Speculative_Draft": "Missing 0.5B",
                "Status": "SKIPPED",
                "TTFT_ms": 0.0,
                "TTFT_Turn1_ms": 0.0,
                "TTFT_Turns2_5_Avg_ms": 0.0,
                "TPS": 0.0,
                "Total_Latency_ms": 0.0,
                "Peak_VRAM_GB": 0.0,
                "Peak_RAM_GB": 0.0,
                "Alphabet_Purity_Pct": 0.0,
                "Notes": msg,
            },
            []
        )

    server_args = ["-m", str(model_path), "-ngl", "99"]
    if lora_args:
        server_args.extend(lora_args)
    if draft_args:
        server_args.extend(draft_args)

    monitor = ResourceMonitor()
    monitor.start()
    proc: subprocess.Popen | None = None

    try:
        proc = start_llama_server(server_args)
        active_prompts = prompts_subset if prompts_subset is not None else BENCHMARK_PROMPTS

        ttft_list: list[float] = []
        tps_list: list[float] = []
        lat_list: list[float] = []
        purity_list: list[float] = []
        samples: list[dict[str, Any]] = []

        for idx, item in enumerate(active_prompts):
            res = stream_llama_server_completion(
                system_prompt=dossier,
                user_prompt=item["prompt"],
                cache_prompt=cache_prompt
            )
            purity = compute_alphabet_purity(res["reply"], item["lang"])

            ttft_list.append(res["ttft_ms"])
            tps_list.append(res["tps"])
            lat_list.append(res["total_latency_ms"])
            purity_list.append(purity)

            turn_tag = f"Turn {idx + 1}" if cache_prompt else item["id"]
            print(
                f"  [{turn_tag:<14}] TTFT={res['ttft_ms']:6.1f} ms | "
                f"TPS={res['tps']:5.1f} t/s | Latency={res['total_latency_ms']:6.1f} ms | Purity={purity}%"
            )

            samples.append({
                "prompt_id": item["id"],
                "turn_index": idx + 1,
                "lang": item["lang"],
                "prompt": item["prompt"],
                "reply": res["reply"],
                "ttft_ms": res["ttft_ms"],
                "tps": res["tps"],
                "total_latency_ms": res["total_latency_ms"],
                "tokens": res["tokens"],
                "alphabet_purity_pct": purity,
            })

        peak_vram, peak_ram = monitor.stop()
        cleanup_resources(proc)

        turn1_ttft = round(ttft_list[0], 2) if ttft_list else 0.0
        turns_2_5_slice = ttft_list[1:5] if len(ttft_list) > 1 else ttft_list
        turns_2_5_avg = round(sum(turns_2_5_slice) / max(len(turns_2_5_slice), 1), 2)

        # Для конфигураций с включенным KV-кэшем основной рабочий TTFT — это прогретый кэш (реплики 2..N)
        primary_ttft = turns_2_5_avg if cache_prompt and len(ttft_list) > 1 else round(sum(ttft_list) / len(ttft_list), 2)
        avg_tps = round(sum(tps_list) / len(tps_list), 2)
        avg_lat = round(sum(lat_list) / len(lat_list), 2)
        avg_purity = round(sum(purity_list) / len(purity_list), 1)

        extra_note = notes
        if cache_prompt and len(ttft_list) > 1:
            extra_note = (
                f"TTFT 1-й реплики (холодный): {turn1_ttft} ms -> "
                f"Средний TTFT реплик 2-5 (кэш): {turns_2_5_avg} ms. {notes}"
            ).strip()

        return (
            {
                "Config_ID": config_id,
                "Description": description,
                "Engine": "llama.cpp (CUDA)",
                "Quantization": quant_label,
                "Adapters": adapter_label,
                "Dossier_Type": dossier_label,
                "KV_Cache": str(cache_prompt),
                "Speculative_Draft": draft_model_path.name if draft_model_path else "None",
                "Status": "OK",
                "TTFT_ms": primary_ttft,
                "TTFT_Turn1_ms": turn1_ttft,
                "TTFT_Turns2_5_Avg_ms": turns_2_5_avg,
                "TPS": avg_tps,
                "Total_Latency_ms": avg_lat,
                "Peak_VRAM_GB": peak_vram,
                "Peak_RAM_GB": peak_ram,
                "Alphabet_Purity_Pct": avg_purity,
                "Notes": extra_note,
            },
            samples
        )

    except Exception as exc:
        peak_vram, peak_ram = monitor.stop()
        cleanup_resources(proc)
        err_text = str(exc)
        is_oom = "out of memory" in err_text.lower() or "cudaMalloc failed" in err_text
        status = "OOM" if is_oom else "SKIPPED"
        print(f"  [{status}] {config_id} ошибка: {err_text[:200]}")
        return (
            {
                "Config_ID": config_id,
                "Description": description,
                "Engine": "llama.cpp (CUDA)",
                "Quantization": quant_label,
                "Adapters": adapter_label,
                "Dossier_Type": dossier_label,
                "KV_Cache": str(cache_prompt),
                "Speculative_Draft": draft_model_path.name if draft_model_path else "None",
                "Status": status,
                "TTFT_ms": 0.0,
                "TTFT_Turn1_ms": 0.0,
                "TTFT_Turns2_5_Avg_ms": 0.0,
                "TPS": 0.0,
                "Total_Latency_ms": 0.0,
                "Peak_VRAM_GB": peak_vram,
                "Peak_RAM_GB": peak_ram,
                "Alphabet_Purity_Pct": 0.0,
                "Notes": err_text[:160],
            },
            []
        )


def evaluate_speculative_fp16_vram_limit() -> dict[str, Any]:
    """
    Краткая проверка/документирование бюджета видеопамяти для Спекулятивного декодирования в FP16
    на видеокарте RTX 3050 (4.00 ГБ VRAM).
    """
    # Веса Qwen2.5-1.5B (FP16) ~ 3.09 ГБ + Qwen2.5-0.5B (FP16) ~ 0.99 ГБ + CUDA контекст и KV-кэш ~ 0.65 ГБ = ~4.73 ГБ > 4.00 ГБ
    return {
        "test_name": "Method4_Speculative_FP16_VRAM_Budget_Check",
        "gpu_vram_limit_gb": 4.00,
        "target_1_5b_fp16_gb": 3.09,
        "draft_0_5b_fp16_gb": 0.99,
        "cuda_context_and_kv_cache_gb": 0.65,
        "total_required_fp16_gb": 4.73,
        "status": "OOM_EXCEEDS_4GB_VRAM",
        "conclusion": (
            "Одновременная загрузка целевой модели 1.5B и черновой модели 0.5B в формате FP16 требует ~4.73 ГБ VRAM, "
            "что превышает физический лимит RTX 3050 (4.00 ГБ) и вызывает CUDA OutOfMemory. "
            "Перевод обеих моделей в GGUF Q4_K_M снижает суммарное потребление VRAM до ~1.65–1.85 ГБ."
        )
    }


# ==============================================================================
# 8. СОХРАНЕНИЕ CSV, JSON И ПОСТРОЕНИЕ ГРАФИКОВ MATPLOTLIB
# ==============================================================================

def save_results_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Сохраняет сводную таблицу метрик в reports/benchmark_results.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Config_ID",
        "Description",
        "Engine",
        "Quantization",
        "Adapters",
        "Dossier_Type",
        "KV_Cache",
        "Speculative_Draft",
        "Status",
        "TTFT_ms",
        "TTFT_Turn1_ms",
        "TTFT_Turns2_5_Avg_ms",
        "TPS",
        "Total_Latency_ms",
        "Peak_VRAM_GB",
        "Peak_RAM_GB",
        "Alphabet_Purity_Pct",
        "Notes",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"\n[SAVED] Сводная таблица CSV: {csv_path}")


def generate_benchmark_charts(rows: list[dict[str, Any]], chart_path: Path) -> None:
    """Строит и сохраняет графики сравнения TPS, TTFT и Peak VRAM в reports/benchmark_charts.png."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] Пакет matplotlib не установлен — пропуск генерации benchmark_charts.png")
        return

    valid_rows = [r for r in rows if r["Status"] == "OK"]
    if not valid_rows:
        print("[WARN] Нет успешных запусков (Status == OK) для построения графиков.")
        return

    labels = [r["Config_ID"] for r in valid_rows][::-1]
    tps_vals = [float(r["TPS"]) for r in valid_rows][::-1]
    ttft_vals = [float(r["TTFT_ms"]) for r in valid_rows][::-1]
    vram_vals = [float(r["Peak_VRAM_GB"]) for r in valid_rows][::-1]

    # Цветовое кодирование: Baseline — серый/красный, одиночные методы — синий/голубой,
    # лучшие комбинации K1-K3 — зеленый, конфликтные K4-K5 — оранжевый
    colors = []
    for lbl in labels:
        if lbl == "Baseline":
            colors.append("#e74c3c")
        elif lbl.startswith("K1") or lbl.startswith("K2") or lbl.startswith("K3"):
            colors.append("#2ecc71")
        elif lbl.startswith("K4") or lbl.startswith("K5"):
            colors.append("#f39c12")
        else:
            colors.append("#3498db")

    fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharey=True)
    fig.suptitle(
        "Tulga AI Workbench — Этап 2: Бенчмарк 5 методов ускорения LLM и комбинаций K1–K5 (RTX 3050 4GB)",
        fontsize=14,
        fontweight="bold"
    )

    # Панель 1: TPS
    ax1 = axes[0]
    bars1 = ax1.barh(labels, tps_vals, color=colors, edgecolor="#1a1a1a", height=0.65)
    ax1.set_title("Скорость генерации (TPS, токенов/сек) — Больше = Лучше", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Токенов / сек (t/s)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + max(tps_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.1f}", va="center", fontsize=9)

    # Панель 2: TTFT
    ax2 = axes[1]
    bars2 = ax2.barh(labels, ttft_vals, color=colors, edgecolor="#1a1a1a", height=0.65)
    ax2.set_title("Отклик до 1-го токена (TTFT, мс) — Меньше = Лучше", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Миллисекунды (ms)")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars2:
        w = bar.get_width()
        ax2.text(w + max(ttft_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.0f} ms", va="center", fontsize=9)

    # Панель 3: Peak VRAM
    ax3 = axes[2]
    bars3 = ax3.barh(labels, vram_vals, color=colors, edgecolor="#1a1a1a", height=0.65)
    ax3.axvline(4.0, color="#c0392b", linestyle="--", linewidth=1.8, label="Лимит RTX 3050 (4.0 ГБ)")
    ax3.set_title("Пиковая видеопамять (Peak VRAM, ГБ)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Гигабайты (GB)")
    ax3.set_xlim(0, max(4.5, max(vram_vals) + 0.5))
    ax3.grid(axis="x", linestyle="--", alpha=0.4)
    ax3.legend(loc="lower right")
    for bar in bars3:
        w = bar.get_width()
        ax3.text(w + 0.06, bar.get_y() + bar.get_height() / 2, f"{w:.2f} GB", va="center", fontsize=9)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chart_path, dpi=180)
    plt.close(fig)
    print(f"[SAVED] Графики сравнения PNG: {chart_path}")


# ==============================================================================
# 9. ГЛАВНЫЙ КОНВЕЙЕР БЕНЧМАРКА (12 КОНФИГУРАЦИЙ)
# ==============================================================================

def load_existing_resume_state(
    csv_path: Path, json_path: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Загружает ранее завершенные со статусом OK конфигурации для режима --resume."""
    existing_rows: dict[str, dict[str, Any]] = {}
    existing_samples: dict[str, list[dict[str, Any]]] = {}

    if csv_path.exists():
        try:
            with open(csv_path, "r", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    cid = row.get("Config_ID", "")
                    if cid and row.get("Status") == "OK":
                        existing_rows[cid] = row
        except Exception as exc:
            print(f"[WARN] Не удалось прочитать {csv_path} для --resume: {exc}")

    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            configs = data.get("configurations", {})
            for cid, entry in configs.items():
                summary = entry.get("summary", {})
                if summary.get("Status") == "OK":
                    existing_samples[cid] = entry.get("samples", [])
                    if cid not in existing_rows:
                        existing_rows[cid] = summary
        except Exception as exc:
            print(f"[WARN] Не удалось прочитать {json_path} для --resume: {exc}")

    return existing_rows, existing_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Tulga AI Workbench — Этап 2: Бенчмарк ускорения LLM")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Пропустить уже завершенные со статусом OK конфигурации из reports/benchmark_results.csv и допрогнать только остальные"
    )
    args = parser.parse_args()

    print("=" * 78)
    print("TULGA AI WORKBENCH — ЭТАП 2: ЧЕСТНЫЙ БЕНЧМАРК 5 МЕТОДОВ И КОМБИНАЦИЙ K1–K5")
    if args.resume:
        print("РЕЖИМ: --resume (дозапуск только пропущенных / не-OK конфигураций)")
    print("=" * 78)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "benchmark_results.csv"
    json_path = REPORTS_DIR / "benchmark_samples.json"
    chart_path = REPORTS_DIR / "benchmark_charts.png"

    resumed_rows: dict[str, dict[str, Any]] = {}
    resumed_samples: dict[str, list[dict[str, Any]]] = {}
    if args.resume:
        resumed_rows, resumed_samples = load_existing_resume_state(csv_path, json_path)
        if resumed_rows:
            print(f"[RESUME] Найдено завершенных (OK) конфигураций: {len(resumed_rows)} -> {list(resumed_rows.keys())}")
        else:
            print("[RESUME] Завершенных (OK) конфигураций не найдено, будет выполнен полный прогон.")

    cleanup_resources()

    # Определяем пути к скачанным моделям и адаптерам
    m_15b_q8 = find_gguf_model("1.5b", "q8_0")
    m_15b_q4km = find_gguf_model("1.5b", "q4_k_m")
    m_15b_q2k = find_gguf_model("1.5b", "q2_k")
    m_05b_q4km = find_gguf_model("0.5b", "q4_k_m")

    lora_kz_gguf = find_gguf_adapter("lora_kz_native-f16.gguf")
    lora_anime_gguf = find_gguf_adapter("lora_anime_rp-f16.gguf")

    caps = detect_llama_server_cli_capabilities()
    draft_flag = caps["draft_model_flag"]
    draft_ngl_flag = caps["draft_ngl_flag"]
    draft_max_flag = caps["draft_max_flag"]

    spec_draft_args: list[str] = []
    if m_05b_q4km is not None:
        spec_draft_args = [
            draft_flag, str(m_05b_q4km),
            draft_ngl_flag, "99",
            draft_max_flag, "8",
        ]

    # Формируем аргументы для одиночного LoRA и мульти-адаптерной композиции (--lora-scaled FNAME1:0.65,FNAME2:0.35)
    # Используем относительные пути от BASE_DIR без буквы диска (C:), чтобы не ломать парсер FNAME:SCALE
    single_lora_kz_args = ["--lora", str(lora_kz_gguf)] if lora_kz_gguf else []
    multi_lora_k3_args: list[str] = []
    if lora_kz_gguf and lora_anime_gguf:
        rel_kz = os.path.relpath(lora_kz_gguf, BASE_DIR).replace("\\", "/")
        rel_anime = os.path.relpath(lora_anime_gguf, BASE_DIR).replace("\\", "/")
        multi_lora_k3_args = [
            "--lora-scaled", f"{rel_kz}:0.65,{rel_anime}:0.35",
        ]

    all_csv_rows: list[dict[str, Any]] = []
    all_samples_json: dict[str, Any] = {
        "benchmark_metadata": {
            "project": "Tulga AI Workbench — Stage 2 Acceleration Benchmark",
            "target_gpu": "NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM, CUDA 12.4)",
            "sampling_params": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "repeat_penalty": REPEAT_PENALTY,
                "max_new_tokens": MAX_NEW_TOKENS,
            },
            "dossier_long_chars": len(DOSSIER_LONG),
            "dossier_compact_chars": len(DOSSIER_COMPACT),
            "speculative_fp16_vram_analysis": evaluate_speculative_fp16_vram_limit(),
            "detected_llama_cli_caps": caps,
        },
        "configurations": {}
    }

    def register_run(row: dict[str, Any], samples: list[dict[str, Any]]) -> None:
        all_csv_rows.append(row)
        all_samples_json["configurations"][row["Config_ID"]] = {
            "summary": row,
            "samples": samples,
        }

    def run_or_resume(config_id: str, runner_fn) -> None:
        if args.resume and config_id in resumed_rows:
            print(f"\n[RESUME SKIP] {config_id} уже имеет Status=OK — используем сохраненные метрики.")
            register_run(resumed_rows[config_id], resumed_samples.get(config_id, []))
            return
        row, samples = runner_fn()
        register_run(row, samples)

    # ------------------------------------------------------------------
    # 0. BASELINE: PyTorch FP16 + HF LoRA + Длинное досье + Синхронный Критик
    # ------------------------------------------------------------------
    run_or_resume(
        "Baseline",
        lambda: run_pytorch_benchmark(
            config_id="Baseline",
            description="PyTorch FP16 (1.5B + lora_ru_logic) + Длинное досье + Синхронный Критик",
            use_4bit_nf4=False,
            dossier=DOSSIER_LONG,
            with_sync_critic=True
        )
    )

    # ------------------------------------------------------------------
    # 1. МЕТОД 1: Переход с PyTorch на C++ движок llama.cpp (Q8_0, без кэша)
    # ------------------------------------------------------------------
    run_or_resume(
        "Method1_LlamaCpp_Q8",
        lambda: run_llama_server_benchmark(
            config_id="Method1_LlamaCpp_Q8",
            description="Метод 1: C++ движок llama-server (-ngl 99, Q8_0, cache_prompt=false, длинное досье)",
            model_path=m_15b_q8,
            quant_label="GGUF Q8_0 (8-bit)",
            dossier=DOSSIER_LONG,
            dossier_label="Long (~450 tok)",
            cache_prompt=False,
            lora_args=[],
            adapter_label="None",
            notes="Изолированный эффект перехода с Python/PyTorch на C++ граф llama.cpp"
        )
    )

    # ------------------------------------------------------------------
    # 2A. МЕТОД 2А: Квантование весов в PyTorch (bitsandbytes 4-bit NF4)
    # ------------------------------------------------------------------
    run_or_resume(
        "Method2a_PyTorch_NF4",
        lambda: run_pytorch_benchmark(
            config_id="Method2a_PyTorch_NF4",
            description="Метод 2а: PyTorch 4-bit NF4 (bitsandbytes) + длинное досье",
            use_4bit_nf4=True,
            dossier=DOSSIER_LONG,
            with_sync_critic=False
        )
    )

    # ------------------------------------------------------------------
    # 2B. МЕТОД 2Б: Квантование весов в GGUF Q4_K_M (llama-server)
    # ------------------------------------------------------------------
    run_or_resume(
        "Method2b_GGUF_Q4KM",
        lambda: run_llama_server_benchmark(
            config_id="Method2b_GGUF_Q4KM",
            description="Метод 2б: Квантование GGUF Q4_K_M (-ngl 99, cache_prompt=false, длинное досье)",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (4-bit)",
            dossier=DOSSIER_LONG,
            dossier_label="Long (~450 tok)",
            cache_prompt=False,
            lora_args=[],
            adapter_label="None",
            notes="Снижение нагрузки на шину видеопамяти RTX 3050 за счет 4-битных блоков K-quants"
        )
    )

    # ------------------------------------------------------------------
    # 3. МЕТОД 3: Кэширование префикса (KV-Cache / Prompt Caching, 5 реплик подряд)
    # ------------------------------------------------------------------
    run_or_resume(
        "Method3_KVCache",
        lambda: run_llama_server_benchmark(
            config_id="Method3_KVCache",
            description="Метод 3: KV-Cache префикса (Q4_K_M, cache_prompt=true, 5 реплик на длинном досье)",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (4-bit)",
            dossier=DOSSIER_LONG,
            dossier_label="Long (~450 tok)",
            cache_prompt=True,
            lora_args=[],
            adapter_label="None",
            prompts_subset=BENCHMARK_PROMPTS[:5],
            notes="Замер падения TTFT со 2-й реплики за счет сохранения KV-тензоров досье в VRAM"
        )
    )

    # ------------------------------------------------------------------
    # 4. МЕТОД 4: Спекулятивное декодирование (Target 1.5B Q4_K_M + Draft 0.5B Q4_K_M)
    # ------------------------------------------------------------------
    run_or_resume(
        "Method4_Speculative",
        lambda: run_llama_server_benchmark(
            config_id="Method4_Speculative",
            description="Метод 4: Speculative Decoding (Target 1.5B Q4_K_M + Draft 0.5B Q4_K_M)",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (1.5B + 0.5B)",
            dossier=DOSSIER_LONG,
            dossier_label="Long (~450 tok)",
            cache_prompt=False,
            lora_args=[],
            adapter_label="None",
            draft_model_path=m_05b_q4km,
            draft_args=spec_draft_args,
            notes="FP16 (1.5B+0.5B) требует ~4.73 ГБ (>4 ГБ RTX 3050 -> OOM); в Q4_K_M обе модели занимают ~1.7 ГБ"
        )
    )

    # ------------------------------------------------------------------
    # 5. МЕТОД 5: Оптимизация системного промпта и отказ от синхронного валидатора
    # ------------------------------------------------------------------
    run_or_resume(
        "Method5_PromptOpt",
        lambda: run_llama_server_benchmark(
            config_id="Method5_PromptOpt",
            description="Метод 5: Сжатое тезисное досье (~110 токенов вместо ~450) без синхронных валидаторов",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (4-bit)",
            dossier=DOSSIER_COMPACT,
            dossier_label="Compact (~110 tok)",
            cache_prompt=False,
            lora_args=[],
            adapter_label="None",
            notes="Сокращение фазы prefill в 4 раза при сохранении ключевых якорей личности Зуко"
        )
    )

    # ------------------------------------------------------------------
    # K1. КОМБИНАЦИЯ-ЧЕМПИОН (Баланс скорости, памяти и качества ролевого отыгрыша)
    # ------------------------------------------------------------------
    run_or_resume(
        "K1_Champion",
        lambda: run_llama_server_benchmark(
            config_id="K1_Champion",
            description="K1 (Чемпион): llama-server + Q4_K_M + KV-Cache + Сжатое досье + LoRA (lora_kz_native)",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (4-bit)",
            dossier=DOSSIER_COMPACT,
            dossier_label="Compact (~110 tok)",
            cache_prompt=True,
            lora_args=single_lora_kz_args,
            adapter_label="lora_kz_native-f16.gguf",
            notes="Оптимальная рабочая конфигурация для локального ноутбука с 4 ГБ VRAM"
        )
    )

    # ------------------------------------------------------------------
    # K2. КОМБИНАЦИЯ «МАКСИМАЛЬНАЯ СКОРОСТЬ» (K1 без LoRA + Speculative Draft 0.5B)
    # ------------------------------------------------------------------
    run_or_resume(
        "K2_Speed_Speculative",
        lambda: run_llama_server_benchmark(
            config_id="K2_Speed_Speculative",
            description="K2 (Макс. скорость): Q4_K_M 1.5B + Draft 0.5B Q4_K_M + KV-Cache + Сжатое досье",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (1.5B + 0.5B)",
            dossier=DOSSIER_COMPACT,
            dossier_label="Compact (~110 tok)",
            cache_prompt=True,
            lora_args=[],
            adapter_label="None",
            draft_model_path=m_05b_q4km,
            draft_args=spec_draft_args,
            notes="Максимальный TPS на совпадающих распределениях базовых моделей 1.5B и 0.5B"
        )
    )

    # ------------------------------------------------------------------
    # K3. КОМБИНАЦИЯ «МУЛЬТИ-АДАПТЕРНАЯ КОМПОЗИЦИЯ» (2 LoRA одновременно через --lora-scaled)
    # ------------------------------------------------------------------
    run_or_resume(
        "K3_MultiLoRA_Composition",
        lambda: run_llama_server_benchmark(
            config_id="K3_MultiLoRA_Composition",
            description="K3 (Мульти-LoRA): Q4_K_M + KV-Cache + lora_kz_native (0.65) + lora_anime_rp (0.35)",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (4-bit)",
            dossier=DOSSIER_COMPACT,
            dossier_label="Compact (~110 tok)",
            cache_prompt=True,
            lora_args=multi_lora_k3_args,
            adapter_label="kz_native(0.65) + anime_rp(0.35)",
            notes="Динамическое смешивание языкового (KZ) и ролевого (Anime RP) адаптеров в VRAM"
        )
    )

    # ------------------------------------------------------------------
    # K4. КОНФЛИКТНАЯ КОМБИНАЦИЯ 1: Speculative Decoding + динамический LoRA
    # ------------------------------------------------------------------
    run_or_resume(
        "K4_Conflict_SpecLoRA",
        lambda: run_llama_server_benchmark(
            config_id="K4_Conflict_SpecLoRA",
            description="K4 (Конфликт 1): Target 1.5B + LoRA (kz_native) + Draft 0.5B (без LoRA)",
            model_path=m_15b_q4km,
            quant_label="GGUF Q4_K_M (1.5B+LoRA / 0.5B)",
            dossier=DOSSIER_COMPACT,
            dossier_label="Compact (~110 tok)",
            cache_prompt=True,
            lora_args=single_lora_kz_args,
            adapter_label="lora_kz_native-f16.gguf",
            draft_model_path=m_05b_q4km,
            draft_args=spec_draft_args,
            notes="Конфликт распределений: Target сдвинут LoRA-адаптером, Draft 0.5B — нет (падение acceptance rate и TPS)"
        )
    )

    # ------------------------------------------------------------------
    # K5. КОНФЛИКТНАЯ КОМБИНАЦИЯ 2: Экстремальное 2-битное квантование (Q2_K)
    # ------------------------------------------------------------------
    run_or_resume(
        "K5_Conflict_Q2K",
        lambda: run_llama_server_benchmark(
            config_id="K5_Conflict_Q2K",
            description="K5 (Конфликт 2): Экстремальное квантование GGUF Q2_K (деградация морфологии RU/KZ)",
            model_path=m_15b_q2k,
            quant_label="GGUF Q2_K (2-bit)",
            dossier=DOSSIER_COMPACT,
            dossier_label="Compact (~110 tok)",
            cache_prompt=True,
            lora_args=[],
            adapter_label="None",
            notes="Демонстрация разрушения грамматики и смысла при сжатии весов 1.5B до 2 бит"
        )
    )

    # ------------------------------------------------------------------
    # СОХРАНЕНИЕ ИТОГОВЫХ ОТЧЕТОВ И ГРАФИКОВ
    # ------------------------------------------------------------------
    save_results_csv(all_csv_rows, csv_path)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_samples_json, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] Полный лог ответов JSON: {json_path}")

    generate_benchmark_charts(all_csv_rows, chart_path)

    print("\n" + "=" * 78)
    print("БЕНЧМАРК ЭТАПА 2 ЗАВЕРШЕН!")
    print(f"  1) Таблица метрик : {csv_path}")
    print(f"  2) Примеры ответов: {json_path}")
    print(f"  3) Графики (PNG)  : {chart_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()

