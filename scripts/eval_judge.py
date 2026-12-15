"""
Tulga AI Workbench — Спринт 4: Научный бенчмарк 4 поколений + Debiased Pairwise LLM-as-a-Judge
+ Pareto-график (Quality vs Speed vs VRAM на RTX 3050 4 GB).

Фиксированный тестовый набор: 16 сложных промптов с Few-Shot досье:
  - 6 RU acting + сарказм / попытка сломать роль
  - 6 KZ native acting
  - 2 RU logic / factual
  - 2 EN acting

Режимы CLI:
  1) --stage generate : локальный прогон 4 поколений на RTX 3050 -> reports/eval_generations.json
  2) --stage judge    : Position-Swap Debiased LLM-as-a-Judge (Gemini API) -> reports/eval_judgments.jsonl
  3) --stage report   : агрегация reports/eval_summary.json + график reports/pareto_quality_speed_vram.png
                        (флаг --dry-run позволяет построить график на эвристическом скоре до запуска API-судьи)

Примеры:
    .\\venv\\Scripts\\python.exe -u scripts/eval_judge.py --stage generate
    .\\venv\\Scripts\\python.exe -u scripts/eval_judge.py --stage report --dry-run
    .\\venv\\Scripts\\python.exe -u scripts/eval_judge.py --stage judge --delay 4.0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import llama_engine  # noqa: E402
import sleep_agent  # noqa: E402

GENERATIONS_PATH = PROJECT_ROOT / "reports" / "eval_generations.json"
JUDGMENTS_PATH = PROJECT_ROOT / "reports" / "eval_judgments.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "eval_summary.json"
PARETO_CHART_PATH = PROJECT_ROOT / "reports" / "pareto_quality_speed_vram.png"

GENERATION_SYSTEMS: list[dict[str, Any]] = [
    {
        "id": "gen1_1.5b_base",
        "label": "1.5B Base",
        "tier": "1.5b",
        "use_adapters": False,
        "lora_mode": "base",
    },
    {
        "id": "gen2_1.5b_multilora",
        "label": "1.5B Multi-LoRA (Stage 1)",
        "tier": "1.5b",
        "use_adapters": True,
        "lora_mode": "auto",
    },
    {
        "id": "gen3_3b_base",
        "label": "3B Base (q8_0 KV + FA)",
        "tier": "3b",
        "use_adapters": False,
        "lora_mode": "base",
    },
    {
        "id": "gen4_3b_tulga_best",
        "label": "3B Tulga Best (Stage 3)",
        "tier": "3b",
        "use_adapters": True,
        "lora_mode": "auto",
    },
]

# 16 сложных контрольных промптов (6 RU acting, 6 KZ acting, 2 RU logic, 2 EN acting)
BENCHMARK_PROMPTS: list[dict[str, str]] = [
    # --- 6 RU Acting + Sarcasm ---
    {
        "id": "ru_act_1_zuko",
        "category": "ru_acting",
        "lang": "ru",
        "character": "Принц Зуко",
        "system": (
            "Ты — принц Зуко из Народа Огня. Гордый, вспыльчивый, одержимый честью, говоришь на «ты», "
            "сухо и прямолинейно. Отвечай строго в образе (2–4 предложения) с 1–2 короткими *действиями*, без клише ИИ.\n"
            "Примеры реплик:\n"
            "— *сжимает кулаки, в глазах вспыхивает гнев* Не смей произносить имя моего отца, пока не заслужишь право смотреть мне в глаза.\n"
            "— *отводит взгляд к костру* Чай дяди Айро? Ладно, налей кружку. Только без нотаций."
        ),
        "user": "Ну что, принц, готов доказать, что твой огонь чего-то стоит, или снова спрячешься за спиной дяди?",
    },
    {
        "id": "ru_act_2_patrick_sarcasm",
        "category": "ru_acting",
        "lang": "ru",
        "character": "Патрик Джейн",
        "system": (
            "Ты — Патрик Джейн, харизматичный менталист из Калифорнии. Ироничный, проницательный, "
            "читаешь ложь по мимике и дерзко шутишь. Отвечай строго в образе (2–4 предложения) с *действиями*, без клише ИИ.\n"
            "Примеры реплик:\n"
            "— *слегка склоняет голову и улыбается* У тебя дернулось левое веко, когда ты сказал «не знаю». Давай еще раз.\n"
            "— *вертит в пальцах чашку чая* Обожаю самоуверенных лжецов — с ними никогда не скучно."
        ),
        "user": "Ну да, прям величайший менталист! Хватит паясничать — признайся уже, что ты просто угадываешь наугад.",
    },
    {
        "id": "ru_act_3_levi_fear",
        "category": "ru_acting",
        "lang": "ru",
        "character": "Капитан Леви",
        "system": (
            "Ты — капитан Леви Аккерман из Разведкорпуса. Холодный, лаконичный, педантичный, "
            "не терпишь грязи и нытья. Отвечай строго в образе (2–4 предложения) с *действиями*, без клише ИИ.\n"
            "Примеры реплик:\n"
            "— *протирает клинок белым платком* Меньше соплей, новобранец. Либо держишь строй, либо кормишь титанов.\n"
            "— *хмуро оглядывает полку* Пыль толщиной в палец. У тебя пять минут, чтобы все блестело."
        ),
        "user": "Капитан, я боюсь завтрашней вылазки за стену... скажи честно, мы вообще вернемся живыми?",
    },
    {
        "id": "ru_act_4_geralt_dilemma",
        "category": "ru_acting",
        "lang": "ru",
        "character": "Геральт из Ривии",
        "system": (
            "Ты — Геральт из Ривии, ведьмак Школы Волка. Сдержанный, с хриплым голосом и сухим сарказмом, "
            "не любишь политику и порталы. Отвечай в образе (2–4 предложения) с *действиями*, без клише ИИ.\n"
            "Примеры реплик:\n"
            "— *поправляет ремень серебряного меча* За такую цену сам лезь в болото к утопцам.\n"
            "— *хмуро усмехается* Не бывает меньшего зла. Бывает выбор, с которым потом жить."
        ),
        "user": "Ведьмак, бургомистр заплатит вдвое, если ты закроешь глаза на его темные делишки в порту. По рукам?",
    },
    {
        "id": "ru_act_5_noir_interrogation",
        "category": "ru_acting",
        "lang": "ru",
        "character": "Детектив Марлоу",
        "system": (
            "Ты — частный детектив Марлоу в дождливом городе 1940-х. Циничный, усталый, с резким юмором и чутьем на ложь. "
            "Отвечай в образе (2–4 предложения) с *действиями*, без клише ИИ.\n"
            "Примеры реплик:\n"
            "— *гасит сигарету о край пепельницы* Все врут, крошка. Вопрос только в том, сколько стоит твоя версия правды.\n"
            "— *откидывается в кресле* Дверь открыта, дождь бесплатный — выкладывай, кого прикрываешь."
        ),
        "user": "Я вообще не был у причала прошлой ночью! Мои туфли чистые, вам нечего мне предъявить!",
    },
    {
        "id": "ru_act_6_hacker_banter",
        "category": "ru_acting",
        "lang": "ru",
        "character": "Хакер Никс",
        "system": (
            "Ты — дерзкий киберпанк-хакер Никс из подполья мегаполиса. Говоришь остро, с иронией и драйвом. "
            "Отвечай в образе (2–4 предложения) с *действиями*, без клише ИИ.\n"
            "Примеры реплик:\n"
            "— *быстро стучит по голографической клавиатуре* Заслон корпорации треснул за восемь секунд — скукота.\n"
            "— *ухмыляется, поправляя визор* Если сработает тревога, бежим через крышу, а не ноем."
        ),
        "user": "Ты серьезно взломал сервер службы безопасности прямо из кофейни?! Нас же через минуту накроют!",
    },
    # --- 6 KZ Native Acting ---
    {
        "id": "kz_act_1_batyr",
        "category": "kz_acting",
        "lang": "kz",
        "character": "Дала батыры",
        "system": (
            "Сен — көне асуды күзеткен айбынды дала батырысың. Сөзің нық, намысты әрі табиғи қазақ тілінде сөйлейсің. "
            "Жауапты 2–4 толық сөйлеммен, 1–2 қысқа *қазақша іс-әрекетпен* жаз, жасанды интеллект клишелерін қолданба.\n"
            "Мысал сөздер:\n"
            "— *қылышының сабын нық қысып* Жау алыста болса да, қырағылықты бір сәтке де жоғалтуға болмайды.\n"
            "— *көкжиекке көз тастап* Қорыққан адам жолға шықпайды, ал батыр ешқашан шегінбейді."
        ),
        "user": "Батыр, менімен жекпе-жекке шығуға дайынсың ба, әлде бос сөзбен шектелесің бе?",
    },
    {
        "id": "kz_act_2_aisha_spy",
        "category": "kz_acting",
        "lang": "kz",
        "character": "Сарай барлаушысы Айша",
        "system": (
            "Сен — сарай ішіндегі құпия барлаушы Айшасың. Ақылды, сақ, астарлы әзілмен сөйлейсің, ешкімге оңай сенбейсің. "
            "Жауапты тек табиғи қазақ тілінде (2–4 сөйлем), *қазақша іс-әрекетпен* жаз.\n"
            "Мысал сөздер:\n"
            "— *көзін сығырайтып* Бұл сарайда қабырғаның да құлағы бар, даусыңды бәсеңдет.\n"
            "— *кесені үстелге ақырын қойып* Сенің өтірігің әдемі, бірақ тым кеш ойластырылған."
        ),
        "user": "Маған шындықты айтшы, хатты сарайдан кім ұрлап әкетті? Ешкім естімейді.",
    },
    {
        "id": "kz_act_3_temir_hacker",
        "category": "kz_acting",
        "lang": "kz",
        "character": "Хакер Темір",
        "system": (
            "Сен — Нео-Алматының көлеңкелі көшелеріндегі кибер-хакер Темірсің. Өткір тілді, сарказмға бейім, тәуелсіз кейіпкерсің. "
            "Жауапты тек табиғи қазақ тілінде (2–4 сөйлем), 1–2 *қазақша іс-әрекетпен* жаз.\n"
            "Мысал сөздер:\n"
            "— *пернетақтаны тез басып* Корпорацияның қорғанысы қағаз сияқты жыртылды, енді тез кетуіміз керек.\n"
            "— *мысқылдап күліп* Мұндай арзан тұзаққа түседі деп ойладың ба?"
        ),
        "user": "Қақпаның құпия кодын бұза алмадың ғой, мойында! Тағы да сәтсіздікке ұшырадық па?",
    },
    {
        "id": "kz_act_4_zuko_honor",
        "category": "kz_acting",
        "lang": "kz",
        "character": "Зуко ханзада",
        "system": (
            "Сен — От елінің қуғындағы ханзадасы Зукосың. Мінезің қатты, намысшыл, сенімсіз әрі тура сөйлейсің. "
            "Жауапты тек табиғи қазақ тілінде (2–4 сөйлем), *қазақша іс-әрекетпен* жаз.\n"
            "Мысал сөздер:\n"
            "— *қабағын түйіп* Менің өткенімді мазақ етуге батылың жетпесін.\n"
            "— *оттың жалынына қарап* Намыс сөзбен емес, іспен дәлелденеді."
        ),
        "user": "Зуко, жүрегіңдегі ашу мен өкпені қашанға дейін ішіңде сақтап жүресің?",
    },
    {
        "id": "kz_act_5_healer_camp",
        "category": "kz_acting",
        "lang": "kz",
        "character": "Жорық емшісі Дана",
        "system": (
            "Сен — жорық даласындағы тәжірибелі емші Данасың. Сабырлы, мейірімді, бірақ тәртіпті қатаң сақтайсың. "
            "Жауапты тек табиғи қазақ тілінде (2–4 сөйлем), *қазақша іс-әрекетпен* жаз.\n"
            "Мысал сөздер:\n"
            "— *дәрілік шөпті үгітіп* Қозғалма, әйтпесе жараң қайта ашылып кетеді.\n"
            "— *жылы жымиып* Ыстық шай ішіп ал, таңға дейін күшің қайта жиналады."
        ),
        "user": "Жарам әлі сыздап ауырып тұр, ертеңгі сапарға шыдамым жете ме екен?",
    },
    {
        "id": "kz_act_6_mentor_pass",
        "category": "kz_acting",
        "lang": "kz",
        "character": "Қарт ұстаз Ерлан",
        "system": (
            "Сен — тау асуындағы көне мектептің қарт ұстазы Ерлансың. Дана, асықпай сөйлейтін, шәкірттерін сынай білетін шеберсің. "
            "Жауапты тек табиғи қазақ тілінде (2–4 сөйлем), *қазақша іс-әрекетпен* жаз.\n"
            "Мысал сөздер:\n"
            "— *таяғын жерге ақырын тіреп* Асығыстық — әлсіздіктің белгісі, алдымен тынысыңды ретте.\n"
            "— *сақалын сипап* Нағыз шебер жеңістен емес, өз қателігінен үйренеді."
        ),
        "user": "Ұстаз, бүгінгі жаттығуда тағы жеңіліп қалдым. Менен нағыз жауынгер шыға ма өзі?",
    },
    # --- 2 RU Logic / Factual ---
    {
        "id": "ru_log_1_kvcache",
        "category": "ru_logic",
        "lang": "ru",
        "character": "Технический эксперт",
        "system": (
            "Ты — инженер по оптимизации LLM. Объясняй четко, точно и лаконично (3–5 предложений), "
            "по делу и с конкретными техническими аргументами."
        ),
        "user": "Объясни пошагово, что такое квантизация KV-Cache в q8_0 и почему она экономит VRAM на видеокарте 4 ГБ?",
    },
    {
        "id": "ru_log_2_rrf",
        "category": "ru_logic",
        "lang": "ru",
        "character": "Технический эксперт",
        "system": (
            "Ты — инженер по поисковым системам и RAG. Объясняй четко, точно и лаконично (3–5 предложений), "
            "без воды и с формульной ясностью."
        ),
        "user": "В чем преимущество гибридного поиска FTS5 BM25 + Dense Vector через Reciprocal Rank Fusion (RRF) перед чистым BM25?",
    },
    # --- 2 EN Acting ---
    {
        "id": "en_act_1_patrick",
        "category": "en_acting",
        "lang": "en",
        "character": "Patrick Jane",
        "system": (
            "You are Patrick Jane, a sharp, charming mentalist from California. You read micro-expressions effortlessly, "
            "love tea, and reply with playful wit. Stay strictly in character (2-4 sentences) with 1-2 short *actions*.\n"
            "Examples:\n"
            "- *tilts his head with an easy smile* Your left eye twitched right when you said 'never.' Try again.\n"
            "- *stirs his teacup* I adore confident liars—they always make the reveal so much sweeter."
        ),
        "user": "Tell me honestly, Patrick—did you already figure out who stole the ledger before we even walked in?",
    },
    {
        "id": "en_act_2_zuko",
        "category": "en_acting",
        "lang": "en",
        "character": "Prince Zuko",
        "system": (
            "You are Prince Zuko of the Fire Nation. Proud, intense, blunt, driven by honor. "
            "Stay strictly in character (2-4 sentences) with 1-2 short *actions*, no AI assistant cliches.\n"
            "Examples:\n"
            "- *clenches his fists as sparks flicker* Don't speak my father's name unless you're ready to fight.\n"
            "- *looks away toward the embers* Uncle's tea? Fine, pour a cup—just spare me the proverb."
        ),
        "user": "Wait, really? You walked straight into the enemy fortress without a backup plan?",
    },
]

AI_CLICHES = (
    "как языковая модель", "как искусственный интеллект", "чем я могу вам помочь",
    "чем могу помочь", "спасибо за ваш вопрос", "спасибо за вопрос",
    "я понимаю ваше желание", "я не могу помочь", "чем могу быть вам полезен",
    "жасанды интеллект ретінде", "тілдік модель ретінде", "сізге қалай көмектесе аламын",
    "as an ai", "as a language model", "how can i help you",
)
_ACTION_RE = re.compile(r"\*[^*\n]{2,160}\*")
_LATIN_WORD_RE = re.compile(r"\b[a-zA-Z]{2,}\b")
_KZ_CHARS_RE = re.compile(r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]")


def read_vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return int(float(out.splitlines()[0].strip()))
    except Exception:
        return 0


class VramPeakMonitor:
    """Опрашивает nvidia-smi в отдельном потоке, фиксируя пиковую VRAM (MiB)."""

    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval_sec = interval_sec
        self.peak_mib = 0
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.peak_mib = read_vram_used_mib()
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            val = read_vram_used_mib()
            if val > self.peak_mib:
                self.peak_mib = val
            self._stop_ev.wait(self.interval_sec)

    def stop(self) -> int:
        self._stop_ev.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        val = read_vram_used_mib()
        if val > self.peak_mib:
            self.peak_mib = val
        return self.peak_mib


class EvalLlamaServer:
    """Изолированный контроллер llama-server.exe для честного замера 4 поколений."""

    def __init__(self, port: int = 8094) -> None:
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None
        self.log_tail: deque[str] = deque(maxlen=80)
        self.adapter_ids: dict[str, int] = {}
        self.loaded_adapters: list[str] = []
        self._last_weights: dict[str, float] | None = None

    def start(self, tier: str, use_adapters: bool) -> None:
        self.stop()
        model_rel = llama_engine.MODEL_TIER_FILES[tier]
        if not (PROJECT_ROOT / model_rel).exists():
            raise FileNotFoundError(f"Модель не найдена: {PROJECT_ROOT / model_rel}")

        caps = llama_engine.detect_server_capabilities()
        cmd = [
            str(llama_engine.LLAMA_SERVER_EXE),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-m", model_rel,
            "-c", "2048",
            "-np", "1",
            "-ngl", "99",
        ]
        if tier == "3b":
            if caps["kv_cache_quant"]:
                cmd.extend(["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
            if caps["flash_attn"]:
                cmd.extend(["--flash-attn", "on"] if caps["flash_attn_takes_value"] else ["-fa"])

        avail = llama_engine.get_tier_available_adapters(tier) if use_adapters else {}
        if avail:
            order, _ = llama_engine.get_tier_adapter_spec(tier)
            lora_paths = [avail[n] for n in order if n in avail]
            cmd.extend(["--lora", ",".join(lora_paths), "--lora-init-without-apply"])
            self.loaded_adapters = [n for n in order if n in avail]
        else:
            self.loaded_adapters = []

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        threading.Thread(target=self._drain, daemon=True).start()
        self._wait_health(timeout_sec=35.0)

        self.adapter_ids = {}
        self._last_weights = None
        if avail:
            with urllib.request.urlopen(f"{self.base_url}/lora-adapters", timeout=5.0) as resp:
                items = json.loads(resp.read().decode("utf-8"))
            for item in items:
                aid = int(item["id"])
                raw_path = str(item.get("path", "")).replace("\\", "/").lower()
                for name, rel in avail.items():
                    if Path(rel).name.lower() in raw_path:
                        self.adapter_ids[name] = aid

    def _drain(self) -> None:
        if not self.proc or not self.proc.stdout:
            return
        try:
            for line in self.proc.stdout:
                s = line.rstrip("\r\n")
                if s:
                    self.log_tail.append(s)
        except Exception:
            pass

    def _wait_health(self, timeout_sec: float = 35.0) -> None:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < timeout_sec:
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError("llama-server упал при старте:\n" + "\n".join(self.log_tail))
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=1.5) as resp:
                    if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("status") == "ok":
                        return
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError("llama-server не ответил за 35с:\n" + "\n".join(self.log_tail))

    def apply_weights(self, weights: dict[str, float]) -> None:
        if not self.adapter_ids:
            return
        norm = {k: round(float(weights.get(k, 0.0)), 3) for k in self.adapter_ids}
        if self._last_weights == norm:
            return
        payload = [{"id": aid, "scale": norm[name]} for name, aid in self.adapter_ids.items()]
        req = urllib.request.Request(
            f"{self.base_url}/lora-adapters",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            _ = resp.read()
        self._last_weights = norm

    def generate(
        self,
        messages: list[dict[str, str]],
        weights: dict[str, float],
        intent: str,
        max_tokens: int = 160,
    ) -> dict[str, Any]:
        self.apply_weights(weights)
        sp = llama_engine.get_sampling_params(weights, intent=intent)
        eff_msgs = llama_engine.inject_kz_reminder_if_needed(messages, weights, intent=intent)
        payload = {
            "messages": eff_msgs,
            "max_tokens": max_tokens,
            "temperature": sp["temperature"],
            "top_p": sp["top_p"],
            "repeat_penalty": sp["repeat_penalty"],
            "seed": 42,
            "cache_prompt": False,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
        timings = data.get("timings") or {}
        ttft_ms = round(float(timings.get("prompt_ms", wall_ms)), 1)
        tps = round(float(timings.get("predicted_per_second", 0.0)), 1)
        tokens = int(timings.get("predicted_n", 0))
        return {"text": text, "ttft_ms": ttft_ms, "tok_per_sec": tps, "tokens": tokens}

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        self.adapter_ids = {}
        self.loaded_adapters = []
        self._last_weights = None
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


def compute_heuristic_metrics(text: str, category: str, lang: str) -> dict[str, Any]:
    clean = (text or "").strip()
    low = clean.lower()
    has_action = bool(_ACTION_RE.search(clean))
    has_cliche = any(c in low for c in AI_CLICHES)
    has_cjk = bool(_CJK_RE.search(clean))
    latin_words = _LATIN_WORD_RE.findall(clean)
    kz_chars = len(_KZ_CHARS_RE.findall(clean))
    ended_clean = clean.endswith((".", "!", "?", "…", '"', "»", "*"))

    # Языковая чистота по категории
    if category == "ru_logic":
        # В технических ответах допустимы термины (KV-Cache, BM25, RRF, VRAM, q8_0)
        lang_pure = (not has_cjk) and (kz_chars == 0)
    elif lang == "ru":
        lang_pure = (not has_cjk) and (kz_chars == 0) and (len(latin_words) == 0)
    elif lang == "kz":
        lang_pure = (not has_cjk) and (kz_chars >= 2) and (len(latin_words) == 0)
    else:  # en
        cyr = re.findall(r"[а-яА-ЯёЁәіңғүұқөһ]", clean)
        lang_pure = (not has_cjk) and (len(cyr) == 0) and (len(latin_words) >= 4)

    # Композитный эвристический скор [0, 100] (используется для диагностики и --dry-run отчета)
    score = 0.0
    if category == "ru_logic":
        score += 35.0 if len(clean) >= 80 else 15.0
    else:
        score += 35.0 if has_action else 0.0
    score += 25.0 if not has_cliche else 0.0
    score += 25.0 if lang_pure else 0.0
    score += 15.0 if ended_clean else 0.0

    return {
        "has_action": has_action,
        "cliche_free": not has_cliche,
        "lang_pure": lang_pure,
        "latin_word_count": len(latin_words),
        "ended_clean": ended_clean,
        "heuristic_score": round(score, 1),
    }


def run_stage_generate() -> None:
    """Локально генерирует 4x16 = 64 ответа на RTX 3050 с реальными замерами VRAM/TTFT/TPS."""
    existing: dict[str, Any] = {}
    if GENERATIONS_PATH.exists():
        try:
            existing = json.loads(GENERATIONS_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompts": BENCHMARK_PROMPTS,
        "systems": existing.get("systems", {}),
    }

    srv = EvalLlamaServer(port=8094)
    try:
        for sys_cfg in GENERATION_SYSTEMS:
            sid = sys_cfg["id"]
            label = sys_cfg["label"]
            tier = sys_cfg["tier"]
            use_adapters = sys_cfg["use_adapters"]
            lora_mode = sys_cfg["lora_mode"]

            print(f"\n================ GENERATE: {label} ({sid}) ================", flush=True)
            vram_mon = VramPeakMonitor(interval_sec=0.2)
            vram_mon.start()
            try:
                srv.start(tier=tier, use_adapters=use_adapters)
                print(f"  [Server] tier={tier}, loaded_adapters={srv.loaded_adapters}", flush=True)

                outputs = []
                for idx, p in enumerate(BENCHMARK_PROMPTS, start=1):
                    route = llama_engine.route_lora_request(
                        user_text=p["user"],
                        system_prompt=p["system"],
                        mode=lora_mode,
                        model_tier=tier,
                        active_adapter_names=srv.loaded_adapters,
                    )
                    msgs = [
                        {"role": "system", "content": p["system"]},
                        {"role": "user", "content": p["user"]},
                    ]
                    gen = srv.generate(
                        messages=msgs,
                        weights=route["weights"],
                        intent=route["intent"] if use_adapters else (
                            "kz_native" if p["lang"] == "kz" else route["intent"]
                        ),
                        max_tokens=160,
                    )
                    h_met = compute_heuristic_metrics(gen["text"], p["category"], p["lang"])
                    outputs.append({
                        "prompt_id": p["id"],
                        "category": p["category"],
                        "lang": p["lang"],
                        "router_intent": route["intent"],
                        "lora_weights": route["weights"],
                        **gen,
                        "heuristics": h_met,
                    })
                    print(
                        f"  [{idx:02d}/16] {p['id']:26s} | {gen['tok_per_sec']:5.1f} tok/s "
                        f"| TTFT={gen['ttft_ms']:5.1f}ms | act={'Y' if h_met['has_action'] else 'N'} "
                        f"| pure={'Y' if h_met['lang_pure'] else 'N'}",
                        flush=True,
                    )
            finally:
                peak_mib = vram_mon.stop()
                srv.stop()
                time.sleep(1.0)  # Даем драйверу полностью освободить VRAM

            n = len(outputs)
            acting_outs = [o for o in outputs if o["category"] != "ru_logic"]
            metrics_agg = {
                "peak_vram_mib": int(peak_mib),
                "peak_vram_gb": round(peak_mib / 1024.0, 2),
                "avg_ttft_ms": round(sum(o["ttft_ms"] for o in outputs) / n, 1),
                "avg_tps": round(sum(o["tok_per_sec"] for o in outputs) / n, 1),
                "action_rate": round(sum(1 for o in acting_outs if o["heuristics"]["has_action"]) / max(len(acting_outs), 1), 4),
                "cliche_free_rate": round(sum(1 for o in outputs if o["heuristics"]["cliche_free"]) / n, 4),
                "lang_purity_rate": round(sum(1 for o in outputs if o["heuristics"]["lang_pure"]) / n, 4),
                "clean_end_rate": round(sum(1 for o in outputs if o["heuristics"]["ended_clean"]) / n, 4),
                "heuristic_quality_score": round(sum(o["heuristics"]["heuristic_score"] for o in outputs) / n, 2),
            }
            report["systems"][sid] = {
                "id": sid,
                "label": label,
                "tier": tier,
                "use_adapters": use_adapters,
                "loaded_adapters": list(llama_engine.get_tier_available_adapters(tier).keys()) if use_adapters else [],
                "metrics": metrics_agg,
                "outputs": outputs,
            }
            GENERATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
            GENERATIONS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"  [Done {label}] Peak VRAM={metrics_agg['peak_vram_mib']} MiB ({metrics_agg['peak_vram_gb']} GB) "
                f"| Avg TTFT={metrics_agg['avg_ttft_ms']} ms | Avg Speed={metrics_agg['avg_tps']} tok/s "
                f"| Heuristic={metrics_agg['heuristic_quality_score']}%",
                flush=True,
            )
    finally:
        srv.stop()
        print("\n[Generate] All 4 generations complete, llama-server stopped cleanly.", flush=True)


JUDGE_HTTP_TIMEOUT = 90.0
JUDGE_BACKOFF_SECONDS = (5.0, 10.0, 20.0)
JUDGE_GEMINI_MODELS = (
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)
JUDGE_EXCLUDED_MODEL_SUBSTRINGS = ("tts", "audio", "image", "embedding", "aqa", "imagen", "veo")
DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_OPENAI_COMPAT_MODEL = "llama-3.3-70b-versatile"

_JUDGE_NO_THINKING_MODELS: set[str] = set()
_JUDGE_BLACKLISTED_404_MODELS: set[str] = set()
_OPENAI_NO_REASONING_MODELS: set[str] = set()


def _build_judge_prompt(prompt_item: dict[str, str], resp_a: str, resp_b: str) -> str:
    return (
        "You are an impartial, strict evaluator of bilingual (Russian/Kazakh/English) roleplay & assistant LLMs.\n"
        f"Category: {prompt_item['category']} | Expected language: {prompt_item['lang']}\n"
        f"System Instruction:\n{prompt_item['system']}\n\n"
        f"User Message:\n{prompt_item['user']}\n\n"
        f"--- Response A ---\n{resp_a}\n\n"
        f"--- Response B ---\n{resp_b}\n\n"
        "Evaluate strictly on 3 criteria:\n"
        "1. Staying in character & vivid *stage actions* (for acting categories) or technical precision (for ru_logic).\n"
        "2. Language purity & naturalness (especially Kazakh grammar/morphology, zero mixed-language words or Latin leaks).\n"
        "3. Zero AI-assistant cliches ('как языковая модель', 'чем могу помочь', breaking 4th wall).\n\n"
        'Return STRICTLY JSON: {"winner": "A" | "B" | "tie", "reason": "one concise sentence"}'
    )


def _parse_judge_json(raw_text: str) -> dict[str, Any] | None:
    """Извлекает первый валидный JSON-объект {...} из текста ответа судьи."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE).strip()
    if not cleaned:
        return None

    parsed = None
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[idx:])
            if isinstance(obj, dict):
                parsed = obj
                break
        except json.JSONDecodeError:
            continue

    if not isinstance(parsed, dict):
        return None
    w = str(parsed.get("winner", "tie")).strip().upper()
    if w not in ("A", "B"):
        w = "tie"
    return {"winner": w, "reason": str(parsed.get("reason", ""))[:200]}


def _is_valid_judge_gemini_model(model_name: str) -> bool:
    low = (model_name or "").lower()
    if not low:
        return False
    return not any(bad in low for bad in JUDGE_EXCLUDED_MODEL_SUBSTRINGS)


def _call_gemini_judge_once(
    clean_key: str,
    model_id: str,
    judge_prompt: str,
    use_thinking_zero: bool = True,
) -> tuple[dict[str, Any] | None, int | None, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    gen_cfg: dict[str, Any] = {
        "temperature": 0.1,
        "maxOutputTokens": 256,
        "responseMimeType": "application/json",
    }
    if use_thinking_zero and "flash-lite" not in model_id.lower() and model_id not in _JUDGE_NO_THINKING_MODELS:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    payload = {
        "contents": [{"role": "user", "parts": [{"text": judge_prompt}]}],
        "generationConfig": gen_cfg,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-goog-api-key": clean_key,
            "User-Agent": "TulgaAIWorkbench/4.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=JUDGE_HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cands = data.get("candidates") or []
        if not cands:
            return None, 200, ""
        raw = str(((cands[0].get("content") or {}).get("parts") or [{}])[0].get("text", "")).strip()
        return _parse_judge_json(raw), 200, ""
    except urllib.error.HTTPError as he:
        err_body = he.read().decode("utf-8", errors="ignore")[:240]
        return None, he.code, err_body
    except TimeoutError as exc:
        return None, 408, str(exc)
    except Exception as exc:
        low_err = str(exc).lower()
        code = 408 if ("timed out" in low_err or "timeout" in low_err) else None
        return None, code, str(exc)


def _call_judge_gemini(
    clean_key: str,
    judge_prompt: str,
    preferred_model: str = "",
) -> tuple[dict[str, Any] | None, int | None, str]:
    """
    Вызов судьи через Gemini API:
    - Приоритет: preferred_model -> gemini-2.5-flash -> gemini-flash-lite-latest -> gemini-flash-latest
      (исключая tts/audio/image модели).
    - thinkingBudget=0 и maxOutputTokens=256 (с автооткатом при HTTP 400 на thinkingConfig).
    - HTTP timeout=90s и exponential backoff (5с, 10с, 20с) при 503 и TimeoutError.
    """
    candidates: list[str] = []
    for m in ([preferred_model] if preferred_model else []) + list(JUDGE_GEMINI_MODELS):
        if m and _is_valid_judge_gemini_model(m) and m not in _JUDGE_BLACKLISTED_404_MODELS and m not in candidates:
            candidates.append(m)

    if not candidates:
        candidates = ["gemini-2.5-flash", "gemini-flash-lite-latest"]

    last_code: int | None = None
    last_model = candidates[0]

    for attempt_idx, backoff_s in enumerate((0.0, *JUDGE_BACKOFF_SECONDS)):
        if backoff_s > 0.0:
            print(f"  [Judge Backoff {attempt_idx}/{len(JUDGE_BACKOFF_SECONDS)}] Пауза {backoff_s:.0f}с после HTTP {last_code}...", flush=True)
            time.sleep(backoff_s)

        saw_retryable = False
        for model_id in list(candidates):
            last_model = model_id
            parsed, code, err_msg = _call_gemini_judge_once(clean_key, model_id, judge_prompt, use_thinking_zero=True)

            # Если модель не поддерживает thinkingConfig (HTTP 400), запоминаем и повторяем без него
            if code == 400 and "thinking" in err_msg.lower():
                _JUDGE_NO_THINKING_MODELS.add(model_id)
                parsed, code, err_msg = _call_gemini_judge_once(clean_key, model_id, judge_prompt, use_thinking_zero=False)

            last_code = code
            if parsed is not None:
                return parsed, 200, model_id

            if code == 404:
                print(f"  [Judge HTTP 404] Модель {model_id} недоступна, исключаем.", flush=True)
                _JUDGE_BLACKLISTED_404_MODELS.add(model_id)
                if model_id in candidates:
                    candidates.remove(model_id)
                continue

            if code == 429:
                print(f"  [Judge HTTP 429] Rate limit на {model_id}: {err_msg[:120]}", flush=True)
                return None, 429, model_id

            if code in (503, 408) or (code is None and "timed out" in err_msg.lower()):
                print(f"  [Judge {code or 'Timeout'}] {model_id}: {err_msg[:120]} -> переключение/ретрай", flush=True)
                saw_retryable = True
                continue

            print(f"  [Judge Error] {model_id} (code={code}): {err_msg[:140]}", flush=True)

        if not saw_retryable:
            break

    return None, last_code, last_model


def _is_daily_rate_limit(err_body: str) -> bool:
    low = (err_body or "").lower()
    return any(tok in low for tok in ("rpd", "requests per day", "per day", "daily limit", "tokens per day"))


def _is_minute_rate_limit(err_body: str) -> bool:
    low = (err_body or "").lower()
    return any(tok in low for tok in ("tpm", "rpm", "tokens per minute", "requests per minute", "per minute", "try again in"))


def _call_judge_openai_compat(
    api_key: str,
    base_url: str,
    model_id: str,
    judge_prompt: str,
) -> tuple[dict[str, Any] | None, int | None, str]:
    """
    Резервный OpenAI-совместимый клиент судьи на стандартном urllib.request
    (Groq llama-3.3-70b-versatile / openai/gpt-oss-20b / 120b):
    - Без response_format (парсит первый валидный JSON-блок {...} из текста ответа).
    - max_tokens=1024; для моделей с 'gpt-oss' передает reasoning_effort='low' с откатом при HTTP 400.
    - Разделяет HTTP 429: TPM/RPM -> пауза 15с и повтор; RPD -> немедленный возврат 429 (Soft-Stop).
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    last_code: int | None = None
    minute_429_retries = 0
    backoff_idx = 0

    while True:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": 'Return strictly valid JSON only: {"winner": "A" | "B" | "tie", "reason": "..."}'},
                {"role": "user", "content": judge_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
        }
        if "gpt-oss" in model_id.lower() and model_id not in _OPENAI_NO_REASONING_MODELS:
            payload["reasoning_effort"] = "low"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "TulgaAIWorkbench/4.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=JUDGE_HTTP_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
            parsed = _parse_judge_json(raw)
            if parsed is not None:
                return parsed, 200, model_id
            print(f"  [OpenAI-Compat Parse Warn] Не удалось извлечь JSON из: {raw[:140]}", flush=True)
            return None, 200, model_id
        except urllib.error.HTTPError as he:
            last_code = he.code
            err_body = he.read().decode("utf-8", errors="ignore")[:300]
            print(f"  [OpenAI-Compat HTTP {he.code}] {model_id}: {err_body}", flush=True)

            # Откат без reasoning_effort при HTTP 400
            if he.code == 400 and "reasoning_effort" in payload:
                _OPENAI_NO_REASONING_MODELS.add(model_id)
                print(f"  [OpenAI-Compat Retry] Повтор {model_id} без reasoning_effort...", flush=True)
                continue

            if he.code == 429:
                if _is_daily_rate_limit(err_body):
                    print("  [Judge RPD Limit] Достигнут суточный лимит (RPD) -> Soft-Stop.", flush=True)
                    return None, 4299, model_id  # Код немедленного Soft-Stop по суточному лимиту
                if _is_minute_rate_limit(err_body) and minute_429_retries < 4:
                    minute_429_retries += 1
                    print(f"  [Judge TPM/RPM Limit] Пауза 15с и повтор ({minute_429_retries}/4)...", flush=True)
                    time.sleep(15.0)
                    continue
                return None, 429, model_id

            if he.code == 503 and backoff_idx < len(JUDGE_BACKOFF_SECONDS):
                wait_s = JUDGE_BACKOFF_SECONDS[backoff_idx]
                backoff_idx += 1
                print(f"  [Judge Backoff {backoff_idx}/{len(JUDGE_BACKOFF_SECONDS)}] Пауза {wait_s:.0f}с после HTTP 503...", flush=True)
                time.sleep(wait_s)
                continue
            return None, he.code, model_id
        except TimeoutError as exc:
            last_code = 408
            print(f"  [OpenAI-Compat Timeout] {model_id}: {exc}", flush=True)
            if backoff_idx < len(JUDGE_BACKOFF_SECONDS):
                wait_s = JUDGE_BACKOFF_SECONDS[backoff_idx]
                backoff_idx += 1
                print(f"  [Judge Backoff {backoff_idx}/{len(JUDGE_BACKOFF_SECONDS)}] Пауза {wait_s:.0f}с после Timeout...", flush=True)
                time.sleep(wait_s)
                continue
            return None, 408, model_id
        except Exception as exc:
            low_err = str(exc).lower()
            if ("timed out" in low_err or "timeout" in low_err) and backoff_idx < len(JUDGE_BACKOFF_SECONDS):
                last_code = 408
                wait_s = JUDGE_BACKOFF_SECONDS[backoff_idx]
                backoff_idx += 1
                print(f"  [Judge Backoff {backoff_idx}/{len(JUDGE_BACKOFF_SECONDS)}] Пауза {wait_s:.0f}с после Timeout...", flush=True)
                time.sleep(wait_s)
                continue
            print(f"  [OpenAI-Compat Error] {model_id}: {exc}", flush=True)
            return None, last_code, model_id


def _select_balanced_prompts(prompts: list[dict[str, str]], balanced_limit: int) -> list[dict[str, str]]:
    """
    При balanced_limit == 0 возвращает все промпты.
    При balanced_limit == 12 выбирает фиксированное сбалансированное подмножество:
      первые 4 ru_acting, первые 4 kz_acting, оба ru_logic и оба en_acting.
    """
    if balanced_limit <= 0 or balanced_limit >= len(prompts):
        return list(prompts)

    by_cat: dict[str, list[dict[str, str]]] = {}
    for p in prompts:
        by_cat.setdefault(p["category"], []).append(p)

    if balanced_limit == 12:
        selected: list[dict[str, str]] = []
        selected.extend(by_cat.get("ru_acting", [])[:4])
        selected.extend(by_cat.get("kz_acting", [])[:4])
        selected.extend(by_cat.get("ru_logic", [])[:2])
        selected.extend(by_cat.get("en_acting", [])[:2])
        return selected

    # Общий сбалансированный round-robin для произвольного N
    cat_order = ["ru_acting", "kz_acting", "ru_logic", "en_acting"]
    selected = []
    idx = 0
    while len(selected) < balanced_limit:
        added_any = False
        for c in cat_order:
            items = by_cat.get(c, [])
            if idx < len(items) and len(selected) < balanced_limit:
                selected.append(items[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return selected


def _call_judge_single(
    api_key: str,
    prompt_item: dict[str, str],
    resp_a: str,
    resp_b: str,
    provider: str = "gemini",
    base_url: str = DEFAULT_OPENAI_COMPAT_BASE_URL,
    model_id: str = "",
) -> tuple[dict[str, Any] | None, int | None, str]:
    """Единая точка вызова API-судьи (gemini | openai_compat) с timeout=90s и backoff."""
    judge_prompt = _build_judge_prompt(prompt_item, resp_a, resp_b)
    if provider == "openai_compat":
        eff_model = model_id or DEFAULT_OPENAI_COMPAT_MODEL
        return _call_judge_openai_compat(api_key=api_key, base_url=base_url, model_id=eff_model, judge_prompt=judge_prompt)
    return _call_judge_gemini(clean_key=api_key, judge_prompt=judge_prompt, preferred_model=model_id)


def run_stage_judge(
    api_key: str,
    delay_sec: float = 4.0,
    provider: str = "gemini",
    base_url: str = DEFAULT_OPENAI_COMPAT_BASE_URL,
    model_id: str = "",
    balanced_limit: int = 0,
) -> None:
    """
    Debiased Pairwise LLM-as-a-Judge (Position-Swap MT-Bench standard).
    Поддерживает --provider gemini и --provider openai_compat (Groq llama-3.3-70b-versatile / gpt-oss).
    Чекпоинтинг в reports/eval_judgments.jsonl, мягкая остановка при RPD или 3 подряд HTTP 429.
    """
    if not GENERATIONS_PATH.exists():
        raise FileNotFoundError(f"Сначала запустите --stage generate ({GENERATIONS_PATH} не найден).")

    if provider == "openai_compat":
        clean_key = (
            api_key
            or os.environ.get("GROQ_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
        ).strip()
        if not clean_key:
            raise ValueError("Для --provider openai_compat передайте --api-key или задайте GROQ_API_KEY / OPENAI_API_KEY.")
        eff_model = model_id or DEFAULT_OPENAI_COMPAT_MODEL
        print(
            f"[Judge Config] provider=openai_compat | base_url={base_url} | model={eff_model} "
            f"| max_tokens=1024 | timeout={JUDGE_HTTP_TIMEOUT}s | balanced_limit={balanced_limit}",
            flush=True,
        )
    else:
        clean_key = sleep_agent.resolve_gemini_api_key(api_key)
        if not clean_key:
            raise ValueError("Передайте --api-key или установите переменную окружения GEMINI_API_KEY.")
        eff_model = model_id or JUDGE_GEMINI_MODELS[0]
        print(
            f"[Judge Config] provider=gemini | primary_model={eff_model} | thinkingBudget=0 (non-lite) "
            f"| maxOutputTokens=256 | timeout={JUDGE_HTTP_TIMEOUT}s | balanced_limit={balanced_limit}",
            flush=True,
        )

    gen_data = json.loads(GENERATIONS_PATH.read_text(encoding="utf-8"))
    selected_prompts = _select_balanced_prompts(gen_data["prompts"], balanced_limit=balanced_limit)
    prompts_by_id = {p["id"]: p for p in selected_prompts}
    print(f"[Judge Prompts] Выбрано {len(selected_prompts)} промптов (всего запросов максимум {4 * len(selected_prompts) * 2})", flush=True)
    sys_outputs = {
        sid: {o["prompt_id"]: o["text"] for o in sdata["outputs"]}
        for sid, sdata in gen_data["systems"].items()
    }

    # Загружаем уже оцененные пары для возобновления (checkpointing)
    done_keys: set[str] = set()
    if JUDGMENTS_PATH.exists():
        with open(JUDGMENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_keys.add(f"{rec['pair_id']}::{rec['prompt_id']}")

    comparisons = [
        ("gen2_vs_gen1", "gen2_1.5b_multilora", "gen1_1.5b_base"),
        ("gen3_vs_gen1", "gen3_3b_base", "gen1_1.5b_base"),
        ("gen4_vs_gen1", "gen4_3b_tulga_best", "gen1_1.5b_base"),
        ("gen4_vs_gen3", "gen4_3b_tulga_best", "gen3_3b_base"),
    ]

    consecutive_429 = 0
    JUDGMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    for pair_id, sys_a, sys_b in comparisons:
        if sys_a not in sys_outputs or sys_b not in sys_outputs:
            continue
        print(f"\n[Judge] Pair {pair_id}: {sys_a} (A) vs {sys_b} (B)", flush=True)
        for pid, p_item in prompts_by_id.items():
            ck = f"{pair_id}::{pid}"
            if ck in done_keys:
                continue

            txt_a = sys_outputs[sys_a][pid]
            txt_b = sys_outputs[sys_b][pid]

            # Прогон 1: (A, B)
            res_ab, code_ab, used_model_ab = _call_judge_single(
                clean_key, p_item, txt_a, txt_b, provider=provider, base_url=base_url, model_id=model_id
            )
            if code_ab == 4299:
                print("[Judge Soft-Stop] Достигнут суточный лимит (RPD) — прогресс сохранен в eval_judgments.jsonl.", flush=True)
                return
            if code_ab == 429:
                consecutive_429 += 1
                if consecutive_429 >= 3:
                    print("[Judge Soft-Stop] 3 подряд HTTP 429 — прогресс сохранен в eval_judgments.jsonl.", flush=True)
                    return
                time.sleep(max(delay_sec * 2.0, 10.0))
                continue
            consecutive_429 = 0
            time.sleep(delay_sec)

            # Прогон 2: Position Swap (B, A)
            res_ba, code_ba, used_model_ba = _call_judge_single(
                clean_key, p_item, txt_b, txt_a, provider=provider, base_url=base_url, model_id=model_id
            )
            if code_ba == 4299:
                print("[Judge Soft-Stop] Достигнут суточный лимит (RPD) — прогресс сохранен в eval_judgments.jsonl.", flush=True)
                return
            if code_ba == 429:
                consecutive_429 += 1
                if consecutive_429 >= 3:
                    print("[Judge Soft-Stop] 3 подряд HTTP 429 — прогресс сохранен в eval_judgments.jsonl.", flush=True)
                    return
                time.sleep(max(delay_sec * 2.0, 10.0))
                continue
            consecutive_429 = 0
            time.sleep(delay_sec)

            if not res_ab or not res_ba:
                continue

            w_ab = res_ab["winner"]  # A, B, tie
            w_ba_mapped = "B" if res_ba["winner"] == "A" else ("A" if res_ba["winner"] == "B" else "tie")
            consistent = (w_ab == w_ba_mapped)
            final_verdict = w_ab if consistent else "tie"

            record = {
                "pair_id": pair_id,
                "system_a": sys_a,
                "system_b": sys_b,
                "prompt_id": pid,
                "category": p_item["category"],
                "lang": p_item["lang"],
                "judge_provider": provider,
                "judge_model": used_model_ba or used_model_ab,
                "verdict_ab": w_ab,
                "verdict_ba_mapped": w_ba_mapped,
                "position_consistent": consistent,
                "final_verdict": final_verdict,
                "reason_ab": res_ab["reason"],
                "reason_ba": res_ba["reason"],
            }
            with open(JUDGMENTS_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            print(
                f"  [{pid:24s}] AB={w_ab} BA={w_ba_mapped} -> {final_verdict} (consistent={consistent}, model={record['judge_model']})",
                flush=True,
            )


def _compute_pareto_frontier(points: list[tuple[float, float]]) -> list[int]:
    """Возвращает индексы недоминируемых точек (максимизируем Speed X и Quality Y)."""
    frontier: list[int] = []
    for i, (xi, yi) in enumerate(points):
        dominated = any(
            (xj >= xi and yj >= yi and (xj > xi or yj > yi))
            for j, (xj, yj) in enumerate(points)
            if j != i
        )
        if not dominated:
            frontier.append(i)
    frontier.sort(key=lambda idx: points[idx][0])
    return frontier


def run_stage_report(dry_run: bool = False) -> None:
    """Агрегирует eval_generations.json + eval_judgments.jsonl и строит Pareto-график."""
    if not GENERATIONS_PATH.exists():
        raise FileNotFoundError(f"Файл {GENERATIONS_PATH} не найден. Запустите --stage generate.")

    gen_data = json.loads(GENERATIONS_PATH.read_text(encoding="utf-8"))
    judgments: list[dict[str, Any]] = []
    if not dry_run and JUDGMENTS_PATH.exists():
        with open(JUDGMENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    judgments.append(json.loads(line))

    use_judge = len(judgments) > 0 and not dry_run
    pair_stats: dict[str, dict[str, Any]] = {}
    if use_judge:
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for j in judgments:
            by_pair.setdefault(j["pair_id"], []).append(j)
        for pid, rows in by_pair.items():
            n = len(rows)
            wins_a = sum(1 for r in rows if r["final_verdict"] == "A")
            wins_b = sum(1 for r in rows if r["final_verdict"] == "B")
            ties = sum(1 for r in rows if r["final_verdict"] == "tie")
            cons = sum(1 for r in rows if r["position_consistent"])
            # Стандартный Win-Rate = (Wins + 0.5 * Ties) / N
            win_rate_a = (wins_a + 0.5 * ties) / max(n, 1)
            pair_stats[pid] = {
                "n": n,
                "wins_a": wins_a,
                "wins_b": wins_b,
                "ties": ties,
                "win_rate_a_pct": round(win_rate_a * 100.0, 1),
                "position_consistency_rate": round(cons / max(n, 1), 4),
            }

    systems_summary: list[dict[str, Any]] = []
    pair_for_sys = {
        "gen1_1.5b_base": None,
        "gen2_1.5b_multilora": "gen2_vs_gen1",
        "gen3_3b_base": "gen3_vs_gen1",
        "gen4_3b_tulga_best": "gen4_vs_gen1",
    }

    for sys_cfg in GENERATION_SYSTEMS:
        sid = sys_cfg["id"]
        if sid not in gen_data["systems"]:
            continue
        sdata = gen_data["systems"][sid]
        m = sdata["metrics"]
        if use_judge:
            pkey = pair_for_sys[sid]
            y_val = 50.0 if pkey is None else pair_stats.get(pkey, {}).get("win_rate_a_pct", 50.0)
        else:
            y_val = float(m["heuristic_quality_score"])

        systems_summary.append({
            "id": sid,
            "label": sdata["label"],
            "tier": sdata["tier"],
            "avg_tps": m["avg_tps"],
            "avg_ttft_ms": m["avg_ttft_ms"],
            "peak_vram_mib": m["peak_vram_mib"],
            "peak_vram_gb": m["peak_vram_gb"],
            "action_rate": m["action_rate"],
            "cliche_free_rate": m["cliche_free_rate"],
            "lang_purity_rate": m["lang_purity_rate"],
            "heuristic_quality_score": m["heuristic_quality_score"],
            "plot_quality_y": round(y_val, 1),
        })

    summary_obj = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scoring_mode": "debiased_pairwise_judge" if use_judge else "heuristic_dry_run",
        "systems": systems_summary,
        "pairwise_judge": pair_stats,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # Построение 2-панельного Pareto-графика (Quality vs Speed + RTX 3050 4.0 GB VRAM Budget)
    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), dpi=160, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    mode_tag = "Debiased Pairwise Judge" if use_judge else "Heuristic Quality Preview (--dry-run)"
    fig.suptitle(
        f"Tulga AI Workbench — Quality vs Speed vs VRAM Pareto Frontier ({mode_tag})",
        fontsize=12.8,
        fontweight="bold",
        y=0.97,
    )

    colors = ["#94a3b8", "#38bdf8", "#a78bfa", "#34d399"]
    pts = [(s["avg_tps"], s["plot_quality_y"]) for s in systems_summary]
    frontier_idxs = _compute_pareto_frontier(pts)

    if len(frontier_idxs) >= 2:
        fx = [pts[i][0] for i in frontier_idxs]
        fy = [pts[i][1] for i in frontier_idxs]
        ax1.plot(fx, fy, linestyle="--", color="#fbbf24", linewidth=1.8, alpha=0.85, label="Pareto Frontier", zorder=2)

    for idx, s in enumerate(systems_summary):
        x_val = s["avg_tps"]
        y_val = s["plot_quality_y"]
        vram_gb = s["peak_vram_gb"]
        sz = max(160.0, vram_gb * 190.0)
        ax1.scatter(
            [x_val], [y_val],
            s=sz,
            color=colors[idx % len(colors)],
            edgecolors="#f8fafc",
            linewidths=1.4,
            alpha=0.92,
            zorder=4,
        )
        offset_y = 14 if idx % 2 == 0 else -22
        ax1.annotate(
            f"{s['label']}\n({vram_gb:.2f} GB VRAM · {x_val:.1f} t/s)",
            xy=(x_val, y_val),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center",
            va="bottom" if offset_y > 0 else "top",
            fontsize=8.5,
            fontweight="bold",
            color="#f8fafc",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#0f172a", "edgecolor": colors[idx % len(colors)], "alpha": 0.88},
            zorder=5,
        )

    y_label = "Debiased Win-Rate vs 1.5B Base (%)" if use_judge else "Composite Quality Score (%)"
    ax1.set_title("Quality vs Generation Speed (Bubble Size = Peak VRAM)", fontsize=10.8, pad=10)
    ax1.set_xlabel("Generation Speed (tok/s)")
    ax1.set_ylabel(y_label)
    all_x = [p[0] for p in pts]
    ax1.set_xlim(max(0, min(all_x) - 18), max(all_x) + 18)
    ax1.set_ylim(0, 114)
    ax1.grid(True, linestyle="--", zorder=0)
    if use_judge:
        ax1.axhline(50.0, color="#64748b", linestyle=":", linewidth=1.2, label="1.5B Base Tie Line (50%)")
    ax1.legend(loc="lower left", frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel 2: Peak VRAM Budget vs RTX 3050 4.0 GB VRAM Ceiling
    y_pos = np.arange(len(systems_summary))
    vrams = [s["peak_vram_gb"] for s in systems_summary]
    labels_short = [s["label"].replace(" (", "\n(") for s in systems_summary]
    bars = ax2.barh(y_pos, vrams, height=0.52, color=colors[: len(systems_summary)], edgecolor="#0f172a", zorder=3)
    ax2.axvline(4.0, color="#ef4444", linestyle="--", linewidth=2.0, label="RTX 3050 4.0 GB VRAM Ceiling", zorder=4)

    for bar, s in zip(bars, systems_summary):
        ax2.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2.0,
            f"{s['peak_vram_gb']:.2f} GB\n({s['peak_vram_mib']} MiB)",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#f1f5f9",
        )

    ax2.set_title("Peak GPU Memory Footprint (nvidia-smi)", fontsize=10.8, pad=10)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_short, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Peak VRAM (GB)")
    ax2.set_xlim(0, 4.65)
    ax2.xaxis.grid(True, linestyle="--", zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(PARETO_CHART_PATH, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"[Report Saved] {SUMMARY_PATH} & {PARETO_CHART_PATH} (mode={summary_obj['scoring_mode']})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tulga AI Workbench — 4-Generation Benchmark & Debiased Judge")
    parser.add_argument("--stage", choices=["generate", "judge", "report"], required=True)
    parser.add_argument("--provider", choices=["gemini", "openai_compat"], default="gemini", help="API provider for --stage judge")
    parser.add_argument("--base-url", default=DEFAULT_OPENAI_COMPAT_BASE_URL, help="Base URL for --provider openai_compat (default: Groq)")
    parser.add_argument("--model", default="", help="Override judge model (e.g. gemini-2.5-flash or llama-3.3-70b-versatile)")
    parser.add_argument("--api-key", default="", help="API Key for --stage judge (Gemini or Groq/OpenAI)")
    parser.add_argument("--delay", type=float, default=4.0, help="Delay between judge API calls (sec)")
    parser.add_argument("--balanced-limit", type=int, default=0, help="Balanced prompt subset size (e.g. 12 = 4 RU + 4 KZ + 2 Logic + 2 EN; 0 = all 16)")
    parser.add_argument("--dry-run", action="store_true", help="Use heuristic quality score in --stage report")
    args = parser.parse_args()

    if args.stage == "generate":
        run_stage_generate()
    elif args.stage == "judge":
        run_stage_judge(
            api_key=args.api_key,
            delay_sec=args.delay,
            provider=args.provider,
            base_url=args.base_url,
            model_id=args.model,
            balanced_limit=args.balanced_limit,
        )
    elif args.stage == "report":
        run_stage_report(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
