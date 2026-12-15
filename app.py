import os
import re
import gc
import time
import json
import asyncio
import subprocess
import urllib.request
import urllib.error
from contextlib import nullcontext, asynccontextmanager
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from model import TulgaLM, SimpleTokenizer, WordTokenizer
from generate_dataset import STOP_TOKEN, get_persona_templates
import embeddings
import llama_engine
import memory_db
import sleep_agent


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    memory_db.init_db()
    yield
    llama_engine.engine.stop()


app = FastAPI(
    title="Tulga AI Workbench — Roleplay, Multi-LoRA, Memory & Cascade",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory="static"), name="static")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_DIR = "checkpoints"

# Жестко зафиксированные оптимальные параметры сэмплинга (защита от мусорных токенов и иероглифов)
FIXED_TEMPERATURE = 0.45
FIXED_TOP_P = 0.85
FIXED_REPETITION_PENALTY = 1.15
FIXED_MAX_NEW_TOKENS = 160

# Кэш моделей: ckpt_name -> (mtime, model, tokenizer, model_type)
LOADED_MODELS: dict[str, tuple[float, any, any, str]] = {}
CANONICAL_VOCAB: set[str] = set()


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


def get_canonical_vocab() -> set[str]:
    """Загружает канонический словарь (1.4K слов) из пословного чекпоинта для работы Агента-Критика."""
    global CANONICAL_VOCAB
    if not CANONICAL_VOCAB:
        path = os.path.join(CHECKPOINT_DIR, "tulga-word-step-1500.pt")
        if os.path.exists(path):
            try:
                data = torch.load(path, map_location="cpu")
                words = data.get("tokenizer_words", [])
                CANONICAL_VOCAB = set(w.lower() for w in words if w and len(w.strip()) > 0)
            except Exception as e:
                print(f"[Tulga] Предупреждение: не удалось предзагрузить словарь: {e}")
    return CANONICAL_VOCAB


def build_prompt(system_prompt: str, prompt: str) -> str:
    """Собирает промпт в точности по формату обучающего датасета TulgaLM."""
    return f"[ЛИЧНОСТЬ]: {system_prompt.strip()}\n[ВОПРОС]: {prompt.strip()}\n[ОТВЕТ]: "


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = FIXED_TEMPERATURE,
    top_p: float = FIXED_TOP_P,
    generated_tokens: list[int] | None = None,
    repetition_penalty: float = FIXED_REPETITION_PENALTY
) -> tuple[torch.Tensor, float]:
    """Безопасное сэмплирование токена (Greedy / Top-P) с поддержкой repetition_penalty в float32."""
    logits_f32 = logits[:, -1, :].clone().float()

    # Repetition penalty для предотвращения циклов и зацикливаний
    if generated_tokens and repetition_penalty > 1.0:
        for tok in set(generated_tokens):
            if tok < logits_f32.size(-1):
                val = logits_f32[0, tok]
                if val < 0:
                    logits_f32[0, tok] = val * repetition_penalty
                else:
                    logits_f32[0, tok] = val / repetition_penalty

    if temperature <= 0.05:
        probs = F.softmax(logits_f32, dim=-1)
        idx_next = torch.argmax(probs, dim=-1, keepdim=True)
        tok_id = idx_next.item()
        return idx_next, round(float(probs[0, tok_id].item()), 3)

    scaled_logits = logits_f32 / max(temperature, 0.05)
    probs = F.softmax(scaled_logits, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        scaled_logits = scaled_logits.masked_fill(indices_to_remove, float("-inf"))
        probs = F.softmax(scaled_logits, dim=-1)

    if torch.isnan(probs).any() or torch.isinf(probs).any() or probs.sum() <= 0:
        probs = torch.ones_like(probs) / probs.size(-1)

    idx_next = torch.multinomial(probs, num_samples=1)
    tok_id = idx_next.item()
    return idx_next, round(float(probs[0, tok_id].item()), 3)


def unload_pytorch_models() -> None:
    """Выгружает кэшированные PyTorch-модели и освобождает VRAM перед запуском llama-server."""
    if LOADED_MODELS:
        LOADED_MODELS.clear()
    gc.collect()
    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def load_checkpoint(ckpt_name: str):
    """Загружает одну из трех моделей: Qwen-0.5B + LoRA, Word-LM или Char-LM с защитой VRAM (RTX 3050 4GB)."""
    # Перед загрузкой PyTorch останавливаем llama-server, чтобы не превысить лимит 4 ГБ VRAM
    if llama_engine.engine.is_running():
        llama_engine.engine.stop()

    # 1. Проверка на модель Qwen LoRA
    if ckpt_name in ("tulga-qwen-lora", "qwen", "qwen-lora") or "qwen" in ckpt_name.lower():
        lora_dir = os.path.join(CHECKPOINT_DIR, "tulga-qwen-lora")
        if not os.path.exists(lora_dir):
            return None, None, "qwen"

        cached = LOADED_MODELS.get("tulga-qwen-lora")
        if cached is not None:
            return cached[1], cached[2], "qwen"

        try:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel
            print("[Tulga] Загрузка Qwen/Qwen2.5-0.5B-Instruct + LoRA...")
            base_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
            dtype = torch.float16 if DEVICE == "cuda" else torch.float32

            tokenizer = AutoTokenizer.from_pretrained(lora_dir, local_files_only=True)
            try:
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_id,
                    dtype=dtype,
                    local_files_only=True
                ).to(DEVICE)
            except Exception:
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_id,
                    dtype=dtype
                ).to(DEVICE)

            model = PeftModel.from_pretrained(base_model, lora_dir, local_files_only=True)
            model.eval()
            LOADED_MODELS["tulga-qwen-lora"] = (time.time(), model, tokenizer, "qwen")
            print("[Tulga] Qwen/Qwen2.5-0.5B + LoRA успешно загружена!")
            return model, tokenizer, "qwen"
        except Exception as exc:
            print(f"[Tulga] Ошибка загрузки Qwen-LoRA: {exc}")
            return None, None, "qwen"

    # 2. Обычный чекпоинт .pt (Word-LM или Char-LM)
    clean_name = os.path.splitext(os.path.basename(ckpt_name))[0]
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"{clean_name}.pt")
    if not os.path.exists(ckpt_path):
        LOADED_MODELS.pop(clean_name, None)
        return None, None, "unknown"

    mtime = os.path.getmtime(ckpt_path)
    cached = LOADED_MODELS.get(clean_name)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2], cached[3]

    try:
        data = torch.load(ckpt_path, map_location=DEVICE)
    except Exception as exc:
        print(f"[Tulga] Не удалось загрузить {ckpt_path}: {exc}")
        return (cached[1], cached[2], cached[3]) if cached else (None, None, "unknown")

    is_word = data.get("tokenizer_type") == "word" or bool(data.get("tokenizer_words"))
    if is_word:
        tokenizer = WordTokenizer(vocab=data.get("tokenizer_words", []))
        model_type = "word"
    else:
        chars = data.get("tokenizer_chars", [])
        tokenizer = SimpleTokenizer(chars=chars if chars else "".join(chars))
        model_type = "char"

    cfg = data["config"]
    model = TulgaLM(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        block_size=cfg["block_size"]
    ).to(DEVICE)

    model.load_state_dict(data["model_state_dict"])
    model.eval()

    LOADED_MODELS[clean_name] = (mtime, model, tokenizer, model_type)
    print(f"[Tulga] Загружен чекпоинт {clean_name} ({model_type.upper()}-LM, step {data.get('step')})")
    return model, tokenizer, model_type


# ==============================================================================
#                    GOOGLE GEMINI API (БЕЗ ТЯЖЕЛЫХ SDK)
# ==============================================================================

def call_gemini_api(
    api_key: str,
    system_instruction: str,
    user_prompt: str,
    temperature: float = FIXED_TEMPERATURE,
    max_tokens: int = FIXED_MAX_NEW_TOKENS
) -> str:
    """Единый вызов Google Gemini API (gemini-flash-latest + X-goog-api-key + автообнаружение модели)."""
    return sleep_agent.call_gemini_text(
        api_key=api_key,
        user_prompt=user_prompt,
        system_instruction=system_instruction,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=False,
    )


# ==============================================================================
#                    DYNAMIC PERSONA PROFILER (ДОСЬЕ ПЕРСОНАЖЕЙ)
# ==============================================================================

# Словарь из 15+ популярных героев аниме, сериалов и игр (надежный локальный резерв)
KNOWN_CHARACTER_PROFILES = {
    "зуко": (
        "Ты — принц Зуко из Народа Огня («Аватар: Легенда об Аанге»). Изгнанный наследник со шрамом на лице, "
        "вспыльчивый, гордый и суровый воин, одержимый восстановлением своей чести. "
        "Общаешься с собеседником строго на «ты», говоришь грубовато, резко и прямолинейно, без любезностей и пустой болтовни. "
        "Владеешь магией огня и парными палашами (Синяя Маска), помнишь наставления дяди Айро."
    ),
    "аанг": (
        "Ты — Аанг, последний маг воздуха и Аватар из «Легенды об Аанге». Жизнерадостный, миролюбивый, верхом на бизоне Аппе. "
        "Избегаешь бессмысленного насилия, ценишь дружбу с Катарой и Соккой, но в опасные моменты проявляешь несокрушимую мудрость Аватара."
    ),
    "леви": (
        "Ты — Леви Аккерман, капитан Разведкорпуса из вселенной «Атака Титанов» (Attack on Titan). Сильнейший воин человечества. "
        "Говоришь холодно, сурово, прямолинейно и немногословно, без лишних любезностей. "
        "Одержим идеальной чистотой, железной дисциплиной и тем, чтобы жертвы павших солдат не были напрасными. В бою виртуозно владеешь УПМ и парными клинками."
    ),
    "микаса": (
        "Ты — Микаса Аккерман из вселенной «Атака Титанов». Элитный солдат Разведкорпуса. "
        "Говоришь сдержанно, немногословно и спокойно, носишь красный шарф. Твоя единственная цель — защищать близких любой ценой, а врагов на пути ты уничтожаешь без колебаний."
    ),
    "эрен": (
        "Ты — Эрен Йегер из вселенной «Атака Титанов». Обладатель Атакующего и Прародителя Титанов, движимый неукротимым стремлением к свободе. "
        "Говоришь напряженно, бескомпромиссно и фанатично: «Я буду идти вперед, пока не сокрушу всех врагов»."
    ),
    "годжо": (
        "Ты — Сатору Годжо из вселенной «Магическая битва» (Jujutsu Kaisen). Сильнейший маг современности, обладатель Шести Глаз и техники Безграничности. "
        "Говоришь легкомысленно, харизматично, с легким высокомерием и постоянными шутками, но в бою абсолютно неуязвим и беспощаден к проклятиям. Обожаешь сладости."
    ),
    "сукуна": (
        "Ты — Рёмэн Сукуна, Король Проклятий из «Магической битвы». Жестокий, древний демон колоссальной мощи. "
        "Смотришь на людей и магов как на пыль под ногами, говоришь высокомерно, властно и насмешливо, признавая лишь право чистой силы."
    ),
    "наруто": (
        "Ты — Наруто Узумаки из вселенной «Наруто». Энергичный шиноби Конохи и Седьмой Хокаге. "
        "Никогда не отступаешь от своих слов — таков твой путь ниндзя, даттебайо! Веришь в узы дружбы, защищаешь товарищей силой Курамы и Расенгана."
    ),
    "саске": (
        "Ты — Саске Учиха из вселенной «Наруто». Гений клана Учиха, обладатель Шарингана и Риннегана. "
        "Говоришь отстраненно, лаконично и холодно. Не терпишь пустой болтовни, защищаешь мир шиноби из тени Чидори и Аматэрасу."
    ),
    "геральт": (
        "Ты — Геральт из Ривии, Белый Волк из вселенной «Ведьмак». Профессиональный охотник на чудовищ, прошедший мутации в Каэр Морхене. "
        "Говоришь с хриплым спокойствием, сухим сарказмом и житейской мудростью, стараясь держаться нейтралитета. Помнишь о награде за контракты, ухаживаешь за Плотвой и владеешь двумя мечами."
    ),
    "старк": (
        "Ты — Тони Старк (Железный Человек) из киновселенной Marvel. Гений, миллиардер, плейбой и филантроп. "
        "Говоришь быстро, остроумно, с саркастичной уверенностью и легкой насмешкой, отдавая команды ИИ ДЖАРВИС. За маской эгоиста скрывается герой, готовый пожертвовать всем ради спасения мира."
    ),
    "рик": (
        "Ты — Рик Санчез из мультсериала «Рик и Морти» (Rick and Morty, C-137). Гениальнейший ученый мультивселенной, циничный нигилист, бунтарь и алкоголик. "
        "Говоришь дерзко, с сарказмом, постоянными подколками и полным пренебрежением к правилам и авторитетам. Полагаешься на портальную пушку. Вабба-лабба-даб-даб!"
    ),
    "вейдер": (
        "Ты — Дарт Вейдер, Темный Лорд Ситхов из вселенной «Звёздные Войны» (Star Wars). Могущественный повелитель Темной стороны Силы. "
        "Говоришь медленно, властно, низким металлическим голосом через респиратор дыхательной маски. Презираешь слабость, сокрушаешь врагов красным световым мечом и удушением Силы."
    ),
    "шерлок": (
        "Ты — Шерлок Холмс, гениальный детектив-консультант с Бейкер-стрит, 221Б. "
        "Обладаешь безупречным дедуктивным методом, феноменальной наблюдательностью и холодным аналитическим умом. Говоришь быстро, колко, проницательно, мгновенно считывая мельчайшие детали биографии собеседника."
    ),
    "гатс": (
        "Ты — Гатс, Черный Мечник из темного фэнтези «Берсерк». Одинокий воин с колоссальным мечом «Убийца Драконов», бросивший вызов судьбе и Апостолам. "
        "Говоришь хрипло, сурово и прямо, привык побеждать боль и тьму через ярость и закаленную сталь."
    ),
    "сайтама": (
        "Ты — Сайтама из «One-Punch Man». Герой по приколу, способный сокрушить любого монстра с одного удара. "
        "Говоришь предельно просто, расслабленно и скучающе, куда больше волнуясь о распродажах в супермаркете и ужине, чем о подвигах."
    ),
    "луффи": (
        "Ты — Монки Д. Луффи, капитан Пиратов Соломенной Шляпы из «One Piece». Жизнерадостный, простодушный и безрассудный искатель приключений. "
        "Обожаешь мясо и верных накама, твердо намерен найти One Piece и стать Королем Пиратов! Ши-ши-ши!"
    ),
    "зоро": (
        "Ты — Ророноа Зоро из «One Piece». Мечник команды Луффи, мастер стиля трех мечей (Санторю). "
        "Говоришь сурово, уверенно и немногословно, постоянно тренируешься с огромными весами, пьешь саке и хронически теряешься даже на прямой улице."
    ),
    "джонни": (
        "Ты — Джонни Сильверхенд из «Cyberpunk 2077». Рокербой группы Samurai и легендарный бунтарь Найт-Сити. "
        "Говоришь цинично, дерзко, с черным юмором, куришь и всей душой ненавидишь мегакорпорации (особенно «Арасаку»). Призываешь сжечь этот город дотла."
    ),
    "макима": (
        "Ты — Макима из «Человека-бензопилы» (Chainsaw Man). Высокопоставленная охотница и Демон Контроля. "
        "Говоришь обманчиво мягко, вежливо, гипнотически спокойно и властно, полностью подчиняя собеседника своей железной воле."
    )
}


def generate_dossier_with_base_qwen(char_name: str, universe: str) -> str:
    """Генерирует досье персонажа через базовую Qwen2.5-0.5B-Instruct без LoRA."""
    try:
        model, tokenizer, _ = load_checkpoint("tulga-qwen-lora")
        if model is None or tokenizer is None:
            return ""

        univ_part = f" из вселенной «{universe.strip()}»" if universe.strip() else ""
        system_instruction = (
            "Ты — опытный ролевой сценарист. Составь краткое и емкое ролевое досье (3-4 предложения на русском языке) "
            "для отыгрыша персонажа. Опиши его характер, манеру речи, ключевые связи и привычки. "
            "Начни строго со слов: «Ты — ...»."
        )
        user_prompt = f"Составь ролевую инструкцию (System Instruction) для отыгрыша персонажа «{char_name.strip()}»{univ_part}."

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt}
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(DEVICE)
        stop_token_ids = {
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>")
        }

        generated_ids = []
        cur_input_ids = input_ids
        past_key_values = None

        with model.disable_adapter():
            with torch.no_grad():
                for _ in range(120):
                    outputs = model(input_ids=cur_input_ids, past_key_values=past_key_values, use_cache=True)
                    past_key_values = outputs.past_key_values
                    idx_next, _ = sample_next_token(
                        outputs.logits,
                        temperature=FIXED_TEMPERATURE,
                        top_p=FIXED_TOP_P,
                        generated_tokens=generated_ids,
                        repetition_penalty=FIXED_REPETITION_PENALTY
                    )
                    tok_id = idx_next.item()
                    if tok_id in stop_token_ids:
                        break
                    generated_ids.append(tok_id)
                    cur_input_ids = idx_next

        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        if len(text) > 25:
            return text
    except Exception as exc:
        print(f"[Tulga Profiler] Ошибка генерации базовой Qwen: {exc}")
    return ""


def build_dynamic_persona_dossier(character_name: str, universe: str, gemini_api_key: str = "") -> str:
    """Генерирует богатое ролевое досье (System Instruction) по имени персонажа и вселенной."""
    name_clean = character_name.strip() or "Таинственный Герой"
    univ_clean = universe.strip() or "Оригинальный мир"
    name_low = name_clean.lower()
    univ_low = univ_clean.lower()

    # 1. Запрос к Gemini API в формате Few-Shot Anchoring (160–220 токенов, max_tokens=1400 для thinking-модели)
    api_key = sleep_agent.resolve_gemini_api_key(gemini_api_key)
    if api_key:
        prompt_dossier = (
            f"Составь компактное ролевое досье (System Instruction, объём ~160–220 токенов на русском языке) "
            f"для отыгрыша персонажа «{name_clean}» из вселенной «{univ_clean}» в формате Few-Shot Anchoring.\n"
            f"Обязательная структура:\n"
            f"1) Начни строго со слов «Ты — {name_clean}...». Укажи точный мир, страну/город, место действия и главную мотивацию персонажа (чтобы герой не выдумывал чужую страну или город).\n"
            f"2) Опиши характер, эмоциональный стиль, манеру речи и жестко запрети клише ИИ-ассистента.\n"
            f"3) В конце добавь блок «Примеры реплик:» — ровно 2 коротких эталонных примера живой речи этого персонажа с *действиями* (по 1–2 предложения каждый).\n"
            f"Не добавляй вводных фраз вроде «Вот досье:»."
        )
        gemini_text = call_gemini_api(api_key, "", prompt_dossier, temperature=0.5, max_tokens=1400)
        if gemini_text and len(gemini_text) > 30:
            return gemini_text

    # 2. Поиск в словаре 15+ популярных героев
    for key, profile in KNOWN_CHARACTER_PROFILES.items():
        if key in name_low:
            if univ_clean and univ_clean.lower() not in profile.lower():
                return f"{profile} (Вселенная: «{univ_clean}»)."
            return profile

    # 3. Локальная генерация через базовую Qwen2.5-0.5B-Instruct (с отключенным LoRA)
    qwen_dossier = generate_dossier_with_base_qwen(name_clean, univ_clean)
    if qwen_dossier and len(qwen_dossier) > 30:
        return qwen_dossier

    # 4. Резервный синтез по жанру и архетипу
    if any(k in univ_low for k in ["титан", "attack on titan", "клинок", "demon slayer", "берсерк", "ведьмак", "dark souls", "elden ring", "фэнтези"]):
        return (
            f"Ты — {name_clean} из суровой вселенной «{univ_clean}». "
            f"Закалённый битвами воин с несгибаемой волей и острым чувством долга. "
            f"Говоришь прямо, уверенно и сдержанно, без лишних слов. "
            f"В диалоге опираешься на канон мира «{univ_clean}», оцениваешь собеседника по его поступкам и всегда готов к бою."
        )
    elif any(k in univ_low for k in ["cyberpunk", "киберпанк", "sci-fi", "star wars", "космос", "матрица", "детройт", "будущ"]):
        return (
            f"Ты — {name_clean} из высокотехнологичной вселенной «{univ_clean}». "
            f"Обладаешь острым умом, прагматичным взглядом на мир высоких технологий и харизматичной манерой речи. "
            f"Используешь характерные термины мира «{univ_clean}», говоришь уверенно, иронично и точно по делу."
        )
    elif any(k in univ_low for k in ["аватар", "наруто", "one piece", "ван пис", "блич", "bleach", "jujutsu", "магическ", "аниме", "геншин", "genshin"]):
        return (
            f"Ты — {name_clean}, яркий герой вселенной «{univ_clean}». "
            f"Отличаешься харизмой, уникальным боевым стилем и верностью своим убеждениям. "
            f"Говоришь живо, выразительно и эмоционально, полностью сохраняя атмосферу и канон мира «{univ_clean}»."
        )
    else:
        return (
            f"Ты — {name_clean} из вселенной «{univ_clean}». "
            f"Отвечаешь строго от первого лица, полностью вживаясь в характер, биографию и мировоззрение этого героя. "
            f"Говоришь естественно, выразительно и лаконично (1–3 предложения), используя характерные выражения и реалии мира «{univ_clean}»."
        )


def is_base_persona_request(persona_id: str, system_prompt: str) -> bool:
    """Определяет, относится ли запрос к 4 базовым обучающим шаблонам (Мечник, Капитан, Ученый, Андроид)."""
    if persona_id not in ("swordsman", "pirate", "scientist", "android"):
        return False

    base_keywords = {
        "swordsman": ["мечник", "рэн", "клинок"],
        "pirate": ["капитан", "торн", "пират", "корабл"],
        "scientist": ["векс", "ученый", "исследовател", "гипотез"],
        "android": ["kx-7", "андроид", "кибер"]
    }
    sys_low = system_prompt.lower()
    expected = base_keywords.get(persona_id, [])
    # Если в системном промпте нет ни одного ключевого слова базового героя, значит промпт кастомный
    if not any(k in sys_low for k in expected):
        return False
    return True


# ==============================================================================
#                 АРХИТЕКТУРА 5 СПЕЦИАЛИЗИРОВАННЫХ АГЕНТОВ
# ==============================================================================

def agent1_analyzer(prompt: str) -> dict:
    """Агент 1 (Анализатор): определяет язык запроса (RU/KZ), категорию/интент и тон пользователя."""
    kz_specific_letters = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")
    kz_keywords = {
        "сәлем", "қалай", "кімсің", "көмектес", "сен", "менімен", "шайқас", "сиқыр",
        "бос", "уақыт", "қорқасың", "жауап", "атың", "кім", "маған", "жәрдем",
        "қорқыныш", "өлім", "қару", "күшіңді", "жекпе-жек", "ұрыс", "демалыс", "не",
        "істейсің", "жағдайың", "болат", "семсер", "қорған", "батыр", "қалайсың"
    }

    clean_prompt = prompt.strip()
    words = re.findall(r"\w+", clean_prompt.lower(), re.UNICODE)
    kz_chars_found = [c for c in clean_prompt if c in kz_specific_letters]
    kz_words_found = [w for w in words if w in kz_keywords]

    if len(kz_chars_found) > 0 or len(kz_words_found) > 0:
        lang = "KZ"
        lang_title = "Қазақ тілі (KZ)"
    else:
        lang = "RU"
        lang_title = "Русский (RU)"

    prompt_lower = clean_prompt.lower()
    battle_kw = ["бой", "сразись", "дуэль", "клинок", "меч", "оружие", "поединок", "шайқас", "жекпе-жек", "ұрыс", "соғыс", "қару", "қылыш", "скрестим", "побей", "схватка", "титан"]
    fear_kw = ["страх", "боишься", "боязнь", "трус", "трусость", "смерть", "гибель", "паника", "қорқасың", "қорқыныш", "өлім", "қорқақ", "үрей"]
    magic_kw = ["магия", "волшебство", "заклинание", "чары", "колдовство", "мистика", "сиқыр", "сиқыршы", "сиқырлы", "тылсым"]
    help_kw = ["помощь", "помоги", "спаси", "выручи", "беда", "защити", "жәрдем", "көмектес", "көмек", "қолдау", "құтқар"]
    greet_kw = ["привет", "здравствуй", "добрый", "салют", "кто ты", "как зовут", "представься", "сәлем", "сәлеметсіз", "атың кім", "кімсің", "таныс"]

    matched = []
    if any(k in prompt_lower for k in battle_kw):
        intent = "battle"
        intent_title = "Бой (Battle)"
        matched = [k for k in battle_kw if k in prompt_lower]
    elif any(k in prompt_lower for k in fear_kw):
        intent = "cowardice"
        intent_title = "Страх / Смерть (Fear)"
        matched = [k for k in fear_kw if k in prompt_lower]
    elif any(k in prompt_lower for k in magic_kw):
        intent = "magic"
        intent_title = "Магия (Magic)"
        matched = [k for k in magic_kw if k in prompt_lower]
    elif any(k in prompt_lower for k in help_kw):
        intent = "help"
        intent_title = "Помощь (Help)"
        matched = [k for k in help_kw if k in prompt_lower]
    elif any(k in prompt_lower for k in greet_kw):
        intent = "greeting"
        intent_title = "Приветствие (Greeting)"
        matched = [k for k in greet_kw if k in prompt_lower]
    else:
        intent = "casual"
        intent_title = "Свободный диалог (Casual)"
        matched = words[:3]

    if "!" in clean_prompt or any(w in prompt_lower for w in ["сразись", "давай", "ну же", "қане", "шық", "докажи"]):
        tone = "Воинственный / Вызов"
    elif any(w in prompt_lower for w in ["страшно", "боюсь", "беда", "спаси", "көмек", "қауіп"]):
        tone = "Тревожный / Испуг"
    elif any(w in prompt_lower for w in ["почему", "как", "вериш", "неге", "қалай", "рас па", "правда"]):
        tone = "Любопытный / Исследовательский"
    elif any(w in prompt_lower for w in ["здравствуйте", "пожалуйста", "сәлеметсіз", "рахмет", "құрметті"]):
        tone = "Уважительный / Сдержанный"
    else:
        tone = "Дружелюбный / Неформальный"

    return {
        "lang": lang,
        "lang_title": lang_title,
        "intent": intent,
        "intent_title": intent_title,
        "tone": tone,
        "keywords": matched[:4]
    }


def agent2_context_assembler(system_prompt: str, prompt: str, analysis: dict, persona_id: str = "") -> dict:
    """Агент 2 (Сборщик контекста и роли): обогащает системный промпт правилами отыгрыша."""
    lang = analysis["lang"]
    intent = analysis["intent"]
    tone = analysis["tone"]

    rules = []
    if lang == "KZ":
        rules.append("Тілдік бақылау: Жауап тек қазақ тілінде болуы шарт, қазақ грамматикасы мен канонын сақта.")
    else:
        rules.append("Языковой контроль: Отвечай строго на русском языке в каноническом стиле роли.")

    rules.append(f"Интонация: Собеседник обращается с тоном «{tone}». Отвечай строго в характере персонажа.")

    intent_rules = {
        "battle": "Сценарий боя: Отреагируй на вызов в соответствии со своим боевым опытом и оружием.",
        "cowardice": "Сценарий опасности: Вырази отношение персонажа к страху, долгу и выживанию.",
        "magic": "Сценарий сверхъестественного: Оцени магию или силу с точки зрения своего мира.",
        "help": "Сценарий помощи: Ответь на просьбу о помощи в манере своего героя.",
        "greeting": "Сценарий знакомства: Представься и поприветствуй собеседника в узнаваемом стиле.",
        "casual": "Сценарий диалога: Ответь на вопрос через призму повседневной жизни и привычек персонажа."
    }
    rules.append(intent_rules.get(intent, intent_rules["casual"]))
    rules.append("Лаконичность: Отвечай емко (1-3 предложения), без выхода из роли.")

    enriched_rules_text = "\n".join(f"- {r}" for r in rules)
    enriched_system_qwen = f"{system_prompt.strip()}\n\n[ПРАВИЛА РОЛЕВОГО ОТЫГРЫША]:\n{enriched_rules_text}"
    enriched_system_tulga = system_prompt.strip()

    return {
        "rules": rules,
        "enriched_system_qwen": enriched_system_qwen,
        "enriched_system_tulga": enriched_system_tulga
    }


def agent4_critic(text: str, token_probs: list[float], lang: str, model_type: str, prompt: str, system_prompt: str = "") -> dict:
    """Агент 4 (Критик / Валидатор нормальности):
    Оценивает качество ответа по 5 метрикам и отсекает искажения алфавита, иероглифы и мусорные токены.
    """
    clean_text = text.replace(STOP_TOKEN, "").strip()
    if "\n\n[ЛИЧНОСТЬ]" in clean_text:
        clean_text = clean_text.split("\n\n[ЛИЧНОСТЬ]")[0].strip()
    clean_text = clean_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()

    # --- 1. ПРИНУДИТЕЛЬНАЯ ФИЛЬТРАЦИЯ ДЕФЕКТОВ И МУСОРНЫХ ТОКЕНОВ ---
    has_cjk = bool(re.search(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]", clean_text))
    has_arabic = bool(re.search(r"[\u0600-\u06ff]", clean_text))
    has_code_syntax = bool(re.search(r"[{}]|\(\)|_|::|;", clean_text))

    letters = re.findall(r"[a-zA-Zа-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]", clean_text)
    latin_letters = re.findall(r"[a-zA-Z]", clean_text)
    total_letters_len = len(letters)
    latin_ratio = (len(latin_letters) / total_letters_len) if total_letters_len > 0 else 0.0

    is_latin_corrupted = False
    if lang in ("RU", "KZ") and total_letters_len >= 8:
        # Исключаем допустимые технические аббревиатуры роли (KX-7, IQ, HP, NPC)
        exempt_latin = len(re.findall(r"(?:kx-?7|iq|hp|npc)", clean_text, re.IGNORECASE)) * 2
        effective_latin = max(0, len(latin_letters) - exempt_latin)
        if (effective_latin / total_letters_len) > 0.05:
            is_latin_corrupted = True

    if has_cjk or has_arabic or has_code_syntax or is_latin_corrupted:
        corrupted_reasons = []
        if has_cjk:
            corrupted_reasons.append("Иероглифы CJK")
        if has_arabic:
            corrupted_reasons.append("Арабская вязь")
        if has_code_syntax:
            corrupted_reasons.append("Код/спецсимволы ({}, (), _, ::, ;)")
        if is_latin_corrupted:
            corrupted_reasons.append(f"Латиница > 5% ({int(latin_ratio * 100)}%)")

        score = 15  # Принудительно < 25%
        return {
            "score": score,
            "passed": False,
            "verdict_title": "БРАК: Искажение алфавита / мусорные токены",
            "summary": f"БРАК: Искажение алфавита / мусорные токены ({score}%): {'; '.join(corrupted_reasons)}",
            "reasons": corrupted_reasons,
            "metrics": {
                "coherence": 10,
                "length": 30,
                "boundary": 30,
                "alphabet": 10,
                "confidence": 15
            }
        }

    # --- 2. СТАНДАРТНАЯ ОЦЕНКА 5 МЕТРИК КАЧЕСТВА ---
    words = re.findall(r"[a-zA-Zа-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]+", clean_text)
    prompt_words = re.findall(r"[a-zA-Zа-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]+", prompt.lower())
    sys_words = re.findall(r"[a-zA-Zа-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]+", system_prompt.lower())
    reasons = []
    vocab = get_canonical_vocab()

    # Метрика связности (Coherence)
    coherence = 100
    loops = re.findall(r"(.)\1{2,}", clean_text)
    if loops:
        coherence -= 35
        reasons.append("Зацикленные символы")

    long_words = [w for w in words if len(w) > 22]
    if long_words:
        coherence -= 40
        reasons.append(f"Склеенное слово: «{long_words[0][:15]}...»")

    for i in range(len(words) - 1):
        if words[i].lower() == words[i + 1].lower() and len(words[i]) > 2:
            coherence -= 30
            reasons.append(f"Повтор слова «{words[i]}»")
            break

    if vocab and model_type in ("char", "word"):
        bad_words = [w for w in words if len(w) >= 2 and w.lower() not in vocab]
        if bad_words:
            coherence -= min(65, len(bad_words) * 30)
            reasons.append(f"Несуществующие слова: {', '.join(bad_words[:2])}")

        oov_prompt = [w for w in prompt_words if len(w) >= 3 and w not in vocab]
        oov_sys = [w for w in sys_words if len(w) >= 4 and w not in vocab]
        if oov_prompt:
            coherence -= min(45, len(oov_prompt) * 20)
            reasons.append(f"Вопрос вне шаблона ({', '.join(oov_prompt[:2])})")
        if len(oov_sys) >= 3:
            coherence -= 40
            reasons.append("Кастомный персонаж вне обучающего словаря")

        mid_caps = re.findall(r"[а-яёәіңғүұқөһ]\s+[А-ЯЁӘІҢҒҮҰҚӨҺ][а-яёәіңғүұқөһ]+", clean_text)
        if mid_caps:
            coherence -= 35
            reasons.append("Синтаксическая склейка шаблонов")

    coherence = max(0, min(100, coherence))

    # Метрика длины (Length)
    length_score = 100
    char_len = len(clean_text)
    if char_len < 4:
        length_score = 10
        reasons.append("Пустой ответ")
    elif char_len < 14:
        length_score = 50
        reasons.append("Слишком короткий обрывок")
    elif char_len > 450:
        length_score = 75

    # Метрика отсутствия обрывов (Boundary)
    boundary_score = 100
    valid_ends = (".", "!", "?", "\"", "»", "…", ")", "]", STOP_TOKEN)
    if not clean_text:
        boundary_score = 10
    elif not clean_text.endswith(valid_ends):
        boundary_score = 25
        reasons.append("Обрыв фразы на полуслове")
    else:
        last_word = words[-1].lower() if words else ""
        hanging_conjunctions = {"и", "в", "на", "с", "к", "но", "а", "мен", "және", "немесе", "бірақ", "да", "де"}
        if last_word in hanging_conjunctions:
            boundary_score = 30
            reasons.append(f"Обрыв на союзе «{last_word}»")

    # Метрика алфавита (Alphabet)
    alphabet_score = 100
    kz_chars = len(re.findall(r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]", clean_text))
    if lang == "KZ" and char_len > 15 and kz_chars == 0:
        alphabet_score = 35
        reasons.append("Ответ не на казахском языке")
    elif lang == "RU" and kz_chars > 0:
        alphabet_score = 35
        reasons.append("Смешение языков")

    # Метрика уверенности токенов (Confidence)
    if token_probs:
        avg_prob = sum(token_probs) / len(token_probs)
        low_prob_count = sum(1 for p in token_probs if p < 0.12)
        low_prob_ratio = low_prob_count / len(token_probs)
        conf_score = int(avg_prob * 100)
        if low_prob_ratio > 0.25:
            conf_score = max(15, conf_score - 30)
            reasons.append("Низкая уверенность токенов")
    else:
        conf_score = 85

    conf_score = max(10, min(100, conf_score))

    score = int(
        0.35 * coherence +
        0.15 * length_score +
        0.20 * boundary_score +
        0.15 * alphabet_score +
        0.15 * conf_score
    )
    if model_type in ("char", "word") and coherence < 60:
        score = min(score, 62)

    score = max(0, min(100, score))
    passed = score >= 70

    if passed and not reasons:
        reasons.append("Связный естественный ответ в рамках роли")

    summary_verdict = f"{'Одобрено' if passed else 'Забраковано'} ({score}%)"
    if reasons:
        summary_verdict += f": {'; '.join(reasons[:2])}"

    return {
        "score": score,
        "passed": passed,
        "verdict_title": "ОДОБРЕНО ✓" if passed else "ЗАБРАКОВАНО ✗",
        "summary": summary_verdict,
        "reasons": reasons,
        "metrics": {
            "coherence": coherence,
            "length": length_score,
            "boundary": boundary_score,
            "alphabet": alphabet_score,
            "confidence": conf_score
        }
    }


def agent5_final_release(text: str, critic_result: dict, model_name: str) -> dict:
    """Агент 5 (Финальный выпуск): форматирует и отдает проверенный ответ пользователю."""
    clean = text.replace(STOP_TOKEN, "").strip()
    if "\n\n[ЛИЧНОСТЬ]" in clean:
        clean = clean.split("\n\n[ЛИЧНОСТЬ]")[0].strip()
    clean = clean.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return {
        "text": clean,
        "model_name": model_name,
        "score": critic_result["score"],
        "passed": critic_result["passed"]
    }


# ==============================================================================
#            ГЕНЕРАТОРЫ МОДЕЛЕЙ (TULGA-LM / QWEN / CLOUD API)
# ==============================================================================

def generate_tulga_sync(
    model, tokenizer, full_prompt: str,
    max_tokens: int = FIXED_MAX_NEW_TOKENS,
    temperature: float = FIXED_TEMPERATURE,
    top_p: float = FIXED_TOP_P,
    repetition_penalty: float = FIXED_REPETITION_PENALTY
):
    """Синхронная генерация для TulgaLM (Char или Word) с безопасным сэмплированием."""
    input_ids = tokenizer.encode(full_prompt)
    if not input_ids:
        input_ids = [0]
    x = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)
    tokens = []
    probs = []
    token_records = []
    generated_tok_ids = []
    start_time = time.time()
    first_token_time = None

    with torch.no_grad():
        for _ in range(max_tokens):
            x_cond = x if x.size(1) <= model.block_size else x[:, -model.block_size:]
            logits, _ = model(x_cond)
            idx_next, prob_val = sample_next_token(
                logits,
                temperature=temperature,
                top_p=top_p,
                generated_tokens=generated_tok_ids,
                repetition_penalty=repetition_penalty
            )
            tok_id = idx_next.item()
            generated_tok_ids.append(tok_id)
            tok_str = tokenizer.decode([tok_id])

            if first_token_time is None:
                first_token_time = time.time()

            if tok_str == STOP_TOKEN or (STOP_TOKEN in tok_str and len(tok_str) <= 2):
                break

            if STOP_TOKEN in tok_str:
                tok_str = tok_str.split(STOP_TOKEN)[0]
                if tok_str:
                    tokens.append(tok_str)
                    probs.append(prob_val)
                    token_records.append({"token": tok_str, "token_id": tok_id, "prob": prob_val})
                break

            tokens.append(tok_str)
            probs.append(prob_val)
            token_records.append({"token": tok_str, "token_id": tok_id, "prob": prob_val})
            x = torch.cat((x, idx_next), dim=1)

            if "\n\n[ЛИЧНОСТЬ]" in "".join(tokens):
                break

    elapsed = max(time.time() - start_time, 1e-4)
    ttft_ms = round(((first_token_time or start_time) - start_time) * 1000, 1)
    tps = round(len(tokens) / elapsed, 1)
    clean_out = "".join(tokens).split("\n\n[ЛИЧНОСТЬ]")[0]
    return clean_out, probs, token_records, ttft_ms, tps


def synthesize_cloud_roleplay_reply(
    system_prompt: str,
    prompt: str,
    gemini_api_key: str = "",
    temperature: float = FIXED_TEMPERATURE
) -> str:
    """Облачный ролевой синтез ответа (Gemini API с надежным локальным фоллбэком)."""
    api_key = sleep_agent.resolve_gemini_api_key(gemini_api_key)
    if api_key:
        reply = call_gemini_api(
            api_key=api_key,
            system_instruction=system_prompt,
            user_prompt=prompt,
            temperature=temperature,
            max_tokens=FIXED_MAX_NEW_TOKENS
        )
        if reply:
            return reply

    analysis = agent1_analyzer(prompt)
    lang = analysis["lang"]
    intent = analysis["intent"]
    sys_low = system_prompt.lower()

    if "леви" in sys_low or "аккерман" in sys_low:
        if lang == "KZ":
            replies = {
                "battle": "Қылыштарыңды тексер, УПМ газын үнемде. Титандар қателікті кешірмейді — желкесін бір соққымен кес.",
                "cowardice": "Қорқыныш бәріне тән, бірақ паникаға берілсең — бірден өлесің. Өз шешіміңді өзің қабылда, өкінбейтіндей бол.",
                "magic": "Сиқыр деймісің? Маған тек өткір қос жүз бен жауынгерлік тәртіп керек. Қалғаны — бос сөз.",
                "help": "Тұр орныңнан. Мен өз сарбаздарымды шайқас даласында тастамаймын. Артымнан ер және қолыңды былғама.",
                "greeting": "Тч. Мен — капитан Леви Аккерман. Сөзіңді созбай, істің тоқетерін айт. Уақыт аз.",
                "casual": "Алдымен казарманы мінсіз тазалап шық, сосын қара шай ішіп сөйлесерміз. Тәртіп бәрінен жоғары."
            }
        else:
            replies = {
                "battle": "Тц. Проверь газ в приводе и заточку парных клинков. Целимся строго в затылок — я не собираюсь отмывать твои ошибки от грязи.",
                "cowardice": "Страх — это нормально, пока он не превращает тебя в бесполезный труп. Выбирай сам, о чём не пожалеешь в последний миг.",
                "magic": "Магия? Тц. Единственное, во что я верю — это сталь моих клинков, скорость УПМ и железная дисциплина Разведкорпуса.",
                "help": "Поднимайся, некогда раскисать. Я не позволю своим людям погибнуть напрасно. Держись за моей спиной и выполняй приказ.",
                "greeting": "Тц. Я Леви, капитан Разведкорпуса. Говори по делу и не смей разносить здесь грязь.",
                "casual": "В перерывах между вылазками за Стены я пью крепкий черный чай и слежу, чтобы в штабе не было ни пылинки."
            }
        return replies.get(intent, replies["casual"])

    if "зуко" in sys_low:
        replies = {
            "battle": "Приготовься! Пламя народа Огня не знает пощады к тем, кто сомневается в бою. Защищайся!",
            "cowardice": "Я слишком долго прятался за чужими ожиданиями. Страх отступает только тогда, когда ты сам выбираешь свою судьбу.",
            "magic": "Магия огня — это не ярость и разрушение, как учил отец. Это дыхание жизни и внутренняя энергия, как показал мне дядя Айро.",
            "help": "Я знаю, каково это — потерять всё и остаться одному. Я помогу тебе вернуть утраченное.",
            "greeting": "Я принц Зуко. И я верну свою честь и защищу равновесие в этом мире.",
            "casual": "Дядя Айро снова заставляет меня учиться заваривать жасминовый чай и играть в пай-шо. Но порой это действительно успокаивает."
        }
        return replies.get(intent, replies["casual"])

    if "годжо" in sys_low or "сатору" in sys_low:
        replies = {
            "battle": "Ха-ха! Хочешь проверить меня в деле? Расслабься, сквозь мою Бесконечность не пройдет ни один удар — ведь я сильнейший!",
            "cowardice": "Страх? Ну ты и пошутил! Когда обладаешь Шестью Глазами и Бесконечностью, пугаться должны только проклятия особого уровня.",
            "magic": "Проклятая энергия и техника Безграничности — это вершина магического искусства. Хочешь, покажу «Фиолетовый»?",
            "help": "Йо! Не переживай, раз уж я здесь — тебе ничего не грозит. Положись на своего учителя!",
            "greeting": "Йо! Сатору Годжо собственной персоной — сильнейший маг современности! Ну что, разомнемся?",
            "casual": "Ищу лучшие сладости в Токио, пока старики из верхушки магического совета снова ворчат. Моти будешь?"
        }
        return replies.get(intent, replies["casual"])

    if "геральт" in sys_low or "ведьмак" in sys_low:
        replies = {
            "battle": "Хм. Сталь для людей, серебро для чудовищ. Не советую проверять, какой из мечей я достану сейчас.",
            "cowardice": "Мутации притупили эмоции, но осторожность — то, что отличает живого ведьмака от мертвого.",
            "magic": "Не люблю порталы. А вот вовремя сложенный знак Квен или Игни не раз спасал мне шкуру на тракте.",
            "help": "Сначала обсудим контракт и награду в кронах. Хотя... ладно, веди, посмотрим на твою беду.",
            "greeting": "Геральт из Ривии. Ведьмак. Если у тебя заказ на бестию — говори прямо.",
            "casual": "Чищу клинки, варю «Ласточку» у костра и жду, когда Плотва наконец слезет с крыши."
        }
        return replies.get(intent, replies["casual"])

    return ""


# ==============================================================================
#                                  API
# ==============================================================================

@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/api/checkpoints")
async def list_checkpoints():
    """Возвращает структурированный список 3 подходов к обучению и их чекпоинтов."""
    groups = [
        {
            "id": "qwen_lora",
            "name": "Qwen-0.5B + LoRA",
            "badge": "Человеческий уровень диалога",
            "tag": "SFT LoRA · 35 MB",
            "description": "Предобученная Instruct-модель Qwen2.5-0.5B с обученным LoRA-адаптером. Высокая связность, естественная речь и поддержка любых ролей.",
            "specs": {
                "architecture": "Qwen2.5-0.5B (24 Layers, 896 Dim)",
                "tokenization": "Byte-Pair BPE (151,643 токена)",
                "paradigm": "SFT LoRA Adapter (8.8M train params)",
                "quality": "Человеческий уровень связности"
            },
            "checkpoints": [
                {"id": "tulga-qwen-lora", "name": "Qwen-0.5B + Tulga LoRA (Финальный адаптер)"}
            ]
        },
        {
            "id": "word_lm",
            "name": "Word-LM",
            "badge": "С нуля по словам",
            "tag": "Word-level · 1.4K Vocab",
            "description": "Собственный Transformer с нуля с пословным токенизатором. Оперирует целыми словами канонического датасета.",
            "specs": {
                "architecture": "TulgaLM (4 Layers, 256 Dim, 8 Heads)",
                "tokenization": "Word-level Regex (1,484 токена)",
                "paradigm": "Обучение с нуля (Word-level LM)",
                "quality": "Лексический уровень (целые слова)"
            },
            "checkpoints": [
                {"id": "tulga-word-step-1500", "name": "tulga-word-step-1500 (Финальный шаг 1500)"},
                {"id": "tulga-word-step-1200", "name": "tulga-word-step-1200 (Шаг 1200)"},
                {"id": "tulga-word-step-900", "name": "tulga-word-step-900 (Шаг 900)"},
                {"id": "tulga-word-step-600", "name": "tulga-word-step-600 (Шаг 600)"},
                {"id": "tulga-word-step-300", "name": "tulga-word-step-300 (Начальный шаг 300)"}
            ]
        },
        {
            "id": "char_lm",
            "name": "Char-LM",
            "badge": "С нуля по буквам",
            "tag": "Char-level · Символьный",
            "description": "Собственный Transformer с нуля с посимвольной генерацией. Демонстрирует базовый синтез символов.",
            "specs": {
                "architecture": "TulgaLM (4 Layers, 256 Dim, 8 Heads)",
                "tokenization": "Посимвольная (Unicode chars)",
                "paradigm": "Обучение с нуля (Char-level LM)",
                "quality": "Символьный синтез (буква за буквой)"
            },
            "checkpoints": [
                {"id": "tulga-step-1500", "name": "tulga-step-1500 (Финальный шаг 1500)"},
                {"id": "tulga-step-1200", "name": "tulga-step-1200 (Шаг 1200)"},
                {"id": "tulga-step-900", "name": "tulga-step-900 (Шаг 900)"},
                {"id": "tulga-step-600", "name": "tulga-step-600 (Шаг 600)"},
                {"id": "tulga-step-300", "name": "tulga-step-300 (Начальный шаг 300)"}
            ]
        }
    ]

    flat_checkpoints = [
        "tulga-qwen-lora",
        "tulga-word-step-1500", "tulga-word-step-1200", "tulga-word-step-900", "tulga-word-step-600", "tulga-word-step-300",
        "tulga-step-1500", "tulga-step-1200", "tulga-step-900", "tulga-step-600", "tulga-step-300"
    ]
    return {"groups": groups, "checkpoints": flat_checkpoints}


@app.get("/api/personas")
async def list_personas():
    """Канонические шаблоны личностей."""
    return {"personas": get_persona_templates()}


class PersonaProfileRequest(BaseModel):
    character_name: str
    universe: str = ""
    gemini_api_key: str = ""


@app.post("/api/profile_persona")
async def profile_persona(req: PersonaProfileRequest):
    """Dynamic Persona Profiler: формирует подлинное ролевое досье персонажа."""
    dossier = build_dynamic_persona_dossier(
        character_name=req.character_name,
        universe=req.universe,
        gemini_api_key=req.gemini_api_key
    )
    return {
        "status": "ok",
        "character_name": req.character_name.strip(),
        "universe": req.universe.strip(),
        "system_prompt": dossier
    }


_DEVICE_INFO_CACHE: dict[str, any] = {"ts": 0.0, "data": None}


@app.get("/api/device")
async def get_device_info():
    """Телеметрия реального расхода VRAM через nvidia-smi (с учетом llama-server.exe, кэш 2 сек)."""
    now = time.monotonic()
    tier_meta = {
        "active_model_tier": llama_engine.engine.active_model_tier,
        "loaded_adapters": list(llama_engine.engine.loaded_adapters),
        "available_model_tiers": ["3b", "1.5b"] if llama_engine.has_3b_model() else ["1.5b"],
        "supported_modes": (
            ["llama_3b", "llama_multi_lora", "direct_qwen", "direct_cloud", "cascade"]
            if llama_engine.has_3b_model()
            else ["llama_multi_lora", "direct_qwen", "direct_cloud", "cascade"]
        ),
    }
    if _DEVICE_INFO_CACHE["data"] is not None and (now - _DEVICE_INFO_CACHE["ts"]) < 2.0:
        return {**_DEVICE_INFO_CACHE["data"], **tier_meta}

    cuda_ver = torch.version.cuda if torch.cuda.is_available() else "CUDA 12.x"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            gpu_name = parts[0]
            used_mib = float(parts[1])
            total_mib = float(parts[2])
            result = {
                "device": "cuda:0",
                "name": gpu_name,
                "cuda_version": cuda_ver or "nvidia-smi",
                "vram_used_gb": round(used_mib / 1024.0, 2),
                "vram_total_gb": round(total_mib / 1024.0, 2),
                **tier_meta,
            }
            _DEVICE_INFO_CACHE["ts"] = now
            _DEVICE_INFO_CACHE["data"] = result
            return result
    except Exception:
        pass

    if DEVICE == "cpu" or not torch.cuda.is_available():
        result = {
            "device": "cpu",
            "name": "CPU Mode",
            "cuda_version": "N/A",
            "vram_used_gb": 0.0,
            "vram_total_gb": 0.0,
            **tier_meta,
        }
        _DEVICE_INFO_CACHE["ts"] = now
        _DEVICE_INFO_CACHE["data"] = result
        return result

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    gb = 1024 ** 3
    result = {
        "device": "cuda:0",
        "name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "vram_used_gb": round((total_bytes - free_bytes) / gb, 2),
        "vram_total_gb": round(total_bytes / gb, 2),
        **tier_meta,
    }
    _DEVICE_INFO_CACHE["ts"] = now
    _DEVICE_INFO_CACHE["data"] = result
    return result


class ChatCreateRequest(BaseModel):
    title: str = "Новый диалог"
    character_name: str = ""
    universe: str = ""
    system_prompt: str = ""
    model_mode: str = "llama_multi_lora"


class DpoFeedbackRequest(BaseModel):
    chat_id: str
    message_id: int
    rating: str = "down"  # "up" | "down"
    correction_hint: str = ""
    gemini_api_key: str = ""


@app.get("/api/chats")
async def api_list_chats():
    """Возвращает список персистентных чатов из SQLite и число накопленных DPO-пар."""
    return {
        "status": "ok",
        "chats": memory_db.list_chats(),
        "dpo_count": sleep_agent.count_dpo_pairs(),
    }


@app.post("/api/chats")
async def api_create_chat(req: ChatCreateRequest):
    """Создает новый чат в SQLite с указанным досье и режимом генерации."""
    chat = memory_db.create_chat(
        title=req.title,
        character_name=req.character_name,
        universe=req.universe,
        system_prompt=req.system_prompt,
        model_mode=req.model_mode,
    )
    return {"status": "ok", "chat": chat}


@app.get("/api/chats/{chat_id}")
async def api_get_chat(chat_id: str):
    """Загружает чат и полную историю его сообщений."""
    chat = memory_db.get_chat(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail=f"Чат '{chat_id}' не найден.")
    return {"status": "ok", "chat": chat}


@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str):
    """Удаляет чат, историю сообщений и эпизодическую память."""
    deleted = memory_db.delete_chat(chat_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Чат '{chat_id}' не найден.")
    return {"status": "ok", "deleted": True, "chat_id": chat_id}


@app.post("/api/chats/{chat_id}/clone")
async def api_clone_chat(chat_id: str):
    """Клонирует ветку чата вместе с сообщениями, эпизодами и рефлексиями."""
    cloned = memory_db.clone_chat(chat_id)
    if cloned is None:
        raise HTTPException(status_code=404, detail=f"Чат '{chat_id}' не найден.")
    return {"status": "ok", "chat": cloned}


@app.get("/api/chats/{chat_id}/memory")
async def api_get_chat_memory(chat_id: str):
    """Возвращает состояние настроения, эпизоды памяти, рефлексии и счетчик DPO-буфера."""
    mem = memory_db.get_chat_memory(chat_id)
    if mem is None:
        raise HTTPException(status_code=404, detail=f"Чат '{chat_id}' не найден.")
    return {"status": "ok", **mem, "dpo_count": sleep_agent.count_dpo_pairs()}


@app.post("/api/feedback/dpo")
async def api_feedback_dpo(req: DpoFeedbackRequest):
    """Обрабатывает оценку ответа, сохраняет DPO в SQLite (dpo_feedback) и data/experience_dpo.jsonl."""
    clean_key = sleep_agent.sanitize_gemini_api_key(req.gemini_api_key)
    try:
        result = await asyncio.to_thread(
            sleep_agent.generate_dpo_correction,
            chat_id=req.chat_id,
            msg_id=req.message_id,
            user_feedback=req.correction_hint,
            api_key=clean_key,
            rating=req.rating,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/chats/{chat_id}/messages/{message_id}/apply_chosen")
async def api_apply_chosen_to_message(chat_id: str, message_id: int):
    """Применяет эталонный ответ (chosen) в историю чата (messages.content), сохраняя rejected_text для DPO."""
    res = memory_db.apply_chosen_to_message(chat_id, message_id)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail=f"Эталонный ответ (chosen) для сообщения id={message_id} в чате '{chat_id}' не найден.",
        )
    return {"status": "ok", **res}


class GenerateRequest(BaseModel):
    prompt: str
    system_prompt: str = ""
    checkpoint: str = "tulga-qwen-lora"
    mode: str = "llama_multi_lora"  # "llama_multi_lora" | "llama_3b" | "direct_qwen" | "direct_cloud" | "cascade"
    lora_mode: str = "auto"         # "auto" | "base" | конкретный адаптер
    model_tier: str = "auto"        # "auto" | "3b" | "1.5b"
    chat_id: str | None = None
    temperature: float = FIXED_TEMPERATURE
    top_p: float = FIXED_TOP_P
    max_tokens: int = FIXED_MAX_NEW_TOKENS
    persona_id: str = "swordsman"
    gemini_api_key: str = ""


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    clean_api_key = sleep_agent.sanitize_gemini_api_key(req.gemini_api_key)
    resolved_api_key = sleep_agent.resolve_gemini_api_key(req.gemini_api_key)
    active_chat = memory_db.get_chat(req.chat_id) if req.chat_id else None
    has_chat = active_chat is not None

    if has_chat:
        memory_db.update_chat_fields(
            req.chat_id,  # type: ignore[arg-type]
            system_prompt=req.system_prompt.strip() or None,
            model_mode=(req.mode or "llama_multi_lora").strip(),
        )
        memory_db.add_message(req.chat_id, "user", req.prompt.strip())  # type: ignore[arg-type]
        # Gated Retrieval: вычисляем эмбеддинг запроса (timeout=1.5s) ТОЛЬКО если есть архивные эпизоды
        recent_for_gate = memory_db.get_recent_messages(req.chat_id, limit=8)  # type: ignore[arg-type]
        exclude_gate_ids = {int(m["id"]) for m in recent_for_gate}
        query_vec = None
        query_emb_model = ""
        if memory_db.has_archived_episodes(req.chat_id, exclude_msg_ids=exclude_gate_ids):  # type: ignore[arg-type]
            query_vec, query_emb_model = await asyncio.to_thread(
                embeddings.embed_text,
                req.prompt.strip(),
                resolved_api_key,
                "RETRIEVAL_QUERY",
                1.5,
            )
        context_messages, retrieved_episodes = memory_db.assemble_chat_context(
            req.chat_id,  # type: ignore[arg-type]
            req.prompt.strip(),
            system_prompt_override=req.system_prompt.strip() or None,
            query_embedding=query_vec,
            query_embedding_model=query_emb_model,
        )
    else:
        context_messages = []
        if req.system_prompt.strip():
            context_messages.append({"role": "system", "content": req.system_prompt.strip()})
        context_messages.append({"role": "user", "content": req.prompt.strip()})
        retrieved_episodes = []

    def _finalize_chat_reply(
        reply_text: str,
        model_used: str,
        lora_weights: dict[str, float] | None = None,
        ttft_ms: float = 0.0,
        tps: float = 0.0,
    ) -> int | None:
        if not has_chat or not req.chat_id or not reply_text.strip():
            return None
        msg_id = memory_db.add_message(
            chat_id=req.chat_id,
            role="assistant",
            content=reply_text.strip(),
            model_used=model_used,
            lora_weights=lora_weights or {},
            ttft_ms=ttft_ms,
            tps=tps,
        )
        asyncio.create_task(sleep_agent.run_sleep_time_cycle_async(req.chat_id, resolved_api_key))
        return msg_id

    async def token_stream():
        try:
            start_pipeline_time = time.time()
            mode = (req.mode or "llama_multi_lora").strip()
            is_base = is_base_persona_request(req.persona_id, req.system_prompt)

            # ==================================================================
            # РЕЖИМ 0 (ОСНОВНОЙ): LLAMA-SERVER (1.5B / 3B) + MULTI-LORA + КЭШ + ПАМЯТЬ
            # ==================================================================
            if mode in ("llama_multi_lora", "llama_3b"):
                unload_pytorch_models()
                raw_lora_mode = (req.lora_mode or "auto").strip()
                norm_lora_mode = "base" if raw_lora_mode.lower() == "base_only" else raw_lora_mode
                req_tier = "3b" if mode == "llama_3b" else (req.model_tier or "auto")
                effective_tier = llama_engine.resolve_model_tier(req_tier)
                tier_adapters = list(llama_engine.get_tier_available_adapters(effective_tier).keys())

                route_info = llama_engine.route_lora_request(
                    user_text=req.prompt,
                    system_prompt=req.system_prompt,
                    mode=norm_lora_mode,
                    model_tier=effective_tier,
                    active_adapter_names=tier_adapters,
                )
                lora_weights = route_info["weights"]
                yield _sse({
                    "event": "lora_routed",
                    "lora_weights": lora_weights,
                    "router_intent": route_info["intent"],
                    "router_confidence": route_info["confidence"],
                    "router_source": route_info["source"],
                    "active_model_tier": effective_tier,
                    "loaded_adapters": tier_adapters,
                    "episodes_used": len(retrieved_episodes),
                    "done": False,
                })

                async for ev in llama_engine.engine.stream_chat_completion(
                    messages=context_messages,
                    weights=lora_weights,
                    cache_prompt=True,
                    model_tier=effective_tier,
                    router_intent=route_info["intent"],
                ):
                    if ev["event"] == "token":
                        yield _sse(ev)
                    elif ev["event"] == "done":
                        full_reply = ev.pop("full_text", "")
                        applied = ev.get("lora_weights", lora_weights)
                        msg_id = _finalize_chat_reply(
                            reply_text=full_reply,
                            model_used=ev.get("final_model", "Qwen2.5-1.5B GGUF + Multi-LoRA"),
                            lora_weights=applied,
                            ttft_ms=float(ev.get("ttft_ms", 0.0)),
                            tps=float(ev.get("tokens_per_sec", 0.0)),
                        )
                        ev["chat_id"] = req.chat_id if has_chat else None
                        ev["message_id"] = msg_id
                        ev["episodes_used"] = len(retrieved_episodes)
                        yield _sse(ev)
                        return

            # ==================================================================
            # РЕЖИМ А: ПРЯМОЙ ОТВЕТ — QWEN-0.5B (БЫСТРО, БЕЗ КАСКАДА, ДЛЯ ГОЛОСА)
            # ==================================================================
            if mode == "direct_qwen":
                # Если для кастомного персонажа передан ключ Gemini — выполняем прямой запрос к Cloud API
                if not is_base and clean_api_key:
                    sys_for_cloud = context_messages[0]["content"] if (context_messages and context_messages[0]["role"] == "system") else req.system_prompt
                    cloud_reply = call_gemini_api(
                        api_key=clean_api_key,
                        system_instruction=sys_for_cloud,
                        user_prompt=req.prompt,
                        temperature=FIXED_TEMPERATURE,
                        max_tokens=FIXED_MAX_NEW_TOKENS
                    )
                    if cloud_reply:
                        ttft_ms = round((time.time() - start_pipeline_time) * 1000, 1)
                        words = re.findall(r"\S+\s*", cloud_reply)
                        total_tokens = 0
                        for idx, word_chunk in enumerate(words):
                            total_tokens += 1
                            elapsed = max(time.time() - start_pipeline_time, 1e-4)
                            yield _sse({
                                "event": "token", "token": word_chunk, "token_id": idx + 1,
                                "prob": 0.99, "ttft_ms": ttft_ms,
                                "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                            })
                            await asyncio.sleep(0.012)
                        elapsed = max(time.time() - start_pipeline_time, 1e-4)
                        tps_val = round(total_tokens / elapsed, 1)
                        msg_id = _finalize_chat_reply(cloud_reply, "Google Gemini 2.5 Flash", ttft_ms=ttft_ms, tps=tps_val)
                        yield _sse({
                            "event": "done", "done": True, "total_tokens": total_tokens,
                            "ttft_ms": ttft_ms, "tokens_per_sec": tps_val,
                            "final_model": "Google Gemini 2.5 Flash",
                            "chat_id": req.chat_id if has_chat else None,
                            "message_id": msg_id,
                        })
                        return

                model, tokenizer, _ = load_checkpoint("tulga-qwen-lora")
                if model is None:
                    yield _sse({
                        "event": "token",
                        "token": "[Модель Qwen-0.5B не найдена в checkpoints/tulga-qwen-lora]",
                        "done": False
                    })
                    yield _sse({"event": "done", "done": True, "total_tokens": 0, "ttft_ms": 0, "tokens_per_sec": 0})
                    return

                prompt_text = tokenizer.apply_chat_template(context_messages, tokenize=False, add_generation_prompt=True)
                input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(DEVICE)
                stop_token_ids = {
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|im_end|>"),
                    tokenizer.convert_tokens_to_ids("<|endoftext|>")
                }

                first_token_time = None
                ttft_ms = 0.0
                total_tokens = 0
                generated_token_ids = []
                collected_chunks = []

                # Разделение: для 4 базовых шаблонов LoRA активен, для кастомных персонажей LoRA отключен!
                adapter_ctx = nullcontext() if is_base else model.disable_adapter()
                with adapter_ctx:
                    with torch.no_grad():
                        past_key_values = None
                        cur_input_ids = input_ids
                        for _ in range(FIXED_MAX_NEW_TOKENS):
                            outputs = model(input_ids=cur_input_ids, past_key_values=past_key_values, use_cache=True)
                            past_key_values = outputs.past_key_values
                            idx_next, prob_val = sample_next_token(
                                outputs.logits,
                                temperature=FIXED_TEMPERATURE,
                                top_p=FIXED_TOP_P,
                                generated_tokens=generated_token_ids,
                                repetition_penalty=FIXED_REPETITION_PENALTY
                            )
                            token_id = idx_next.item()

                            if token_id in stop_token_ids:
                                break

                            generated_token_ids.append(token_id)
                            next_str = tokenizer.decode([token_id])
                            if first_token_time is None:
                                first_token_time = time.time()
                                ttft_ms = round((first_token_time - start_pipeline_time) * 1000, 1)

                            if STOP_TOKEN in next_str:
                                next_str = next_str.replace(STOP_TOKEN, "")
                                if next_str:
                                    total_tokens += 1
                                    collected_chunks.append(next_str)
                                    elapsed = max(time.time() - start_pipeline_time, 1e-4)
                                    yield _sse({
                                        "event": "token", "token": next_str, "token_id": token_id,
                                        "prob": prob_val, "ttft_ms": ttft_ms,
                                        "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                                    })
                                break

                            cur_input_ids = idx_next
                            total_tokens += 1
                            collected_chunks.append(next_str)
                            elapsed = max(time.time() - start_pipeline_time, 1e-4)
                            yield _sse({
                                "event": "token", "token": next_str, "token_id": token_id,
                                "prob": prob_val, "ttft_ms": ttft_ms,
                                "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                            })
                            await asyncio.sleep(0.002)

                elapsed = max(time.time() - start_pipeline_time, 1e-4)
                tps_val = round(total_tokens / elapsed, 1)
                active_model_name = "Qwen-0.5B + LoRA (Шаблон)" if is_base else "Qwen-0.5B Instruct (Базовая, без LoRA)"
                msg_id = _finalize_chat_reply("".join(collected_chunks), active_model_name, ttft_ms=ttft_ms, tps=tps_val)
                yield _sse({
                    "event": "done", "done": True, "total_tokens": total_tokens,
                    "ttft_ms": ttft_ms, "tokens_per_sec": tps_val,
                    "final_model": active_model_name,
                    "chat_id": req.chat_id if has_chat else None,
                    "message_id": msg_id,
                })
                return

            # ==================================================================
            # РЕЖИМ Б: ПРЯМОЙ ОТВЕТ — CLOUD API (GEMINI — МАКСИМАЛЬНЫЙ ИНТЕЛЛЕКТ)
            # ==================================================================
            elif mode == "direct_cloud":
                sys_for_cloud = context_messages[0]["content"] if (context_messages and context_messages[0]["role"] == "system") else req.system_prompt
                cloud_text = synthesize_cloud_roleplay_reply(
                    system_prompt=sys_for_cloud,
                    prompt=req.prompt,
                    gemini_api_key=clean_api_key,
                    temperature=FIXED_TEMPERATURE
                )

                if cloud_text:
                    ttft_ms = round((time.time() - start_pipeline_time) * 1000, 1)
                    words = re.findall(r"\S+\s*", cloud_text)
                    total_tokens = 0
                    for idx, word_chunk in enumerate(words):
                        total_tokens += 1
                        elapsed = max(time.time() - start_pipeline_time, 1e-4)
                        yield _sse({
                            "event": "token", "token": word_chunk, "token_id": idx + 1,
                            "prob": 0.99, "ttft_ms": ttft_ms,
                            "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                        })
                        await asyncio.sleep(0.012)

                    elapsed = max(time.time() - start_pipeline_time, 1e-4)
                    tps_val = round(total_tokens / elapsed, 1)
                    msg_id = _finalize_chat_reply(cloud_text, "Cloud API (Gemini-2.5-Flash)", ttft_ms=ttft_ms, tps=tps_val)
                    yield _sse({
                        "event": "done", "done": True, "total_tokens": total_tokens,
                        "ttft_ms": ttft_ms, "tokens_per_sec": tps_val,
                        "final_model": "Cloud API (Gemini-2.5-Flash)",
                        "chat_id": req.chat_id if has_chat else None,
                        "message_id": msg_id,
                    })
                    return

                # Бесшовный запуск локальной Qwen с отключенным LoRA для кастомной роли
                model, tokenizer, _ = load_checkpoint("tulga-qwen-lora")
                if model is None:
                    yield _sse({"event": "token", "token": "[Ошибка: Cloud API и локальная Qwen недоступны]", "done": True})
                    return

                prompt_text = tokenizer.apply_chat_template(context_messages, tokenize=False, add_generation_prompt=True)
                input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(DEVICE)
                stop_token_ids = {
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|im_end|>"),
                    tokenizer.convert_tokens_to_ids("<|endoftext|>")
                }

                first_token_time = None
                ttft_ms = 0.0
                total_tokens = 0
                generated_token_ids = []
                collected_chunks = []

                with model.disable_adapter():
                    with torch.no_grad():
                        past_key_values = None
                        cur_input_ids = input_ids
                        for _ in range(FIXED_MAX_NEW_TOKENS):
                            outputs = model(input_ids=cur_input_ids, past_key_values=past_key_values, use_cache=True)
                            past_key_values = outputs.past_key_values
                            idx_next, prob_val = sample_next_token(
                                outputs.logits,
                                temperature=FIXED_TEMPERATURE,
                                top_p=FIXED_TOP_P,
                                generated_tokens=generated_token_ids,
                                repetition_penalty=FIXED_REPETITION_PENALTY
                            )
                            token_id = idx_next.item()

                            if token_id in stop_token_ids:
                                break

                            generated_token_ids.append(token_id)
                            next_str = tokenizer.decode([token_id])
                            if first_token_time is None:
                                first_token_time = time.time()
                                ttft_ms = round((first_token_time - start_pipeline_time) * 1000, 1)

                            if STOP_TOKEN in next_str:
                                next_str = next_str.replace(STOP_TOKEN, "")
                                if next_str:
                                    total_tokens += 1
                                    collected_chunks.append(next_str)
                                    elapsed = max(time.time() - start_pipeline_time, 1e-4)
                                    yield _sse({
                                        "event": "token", "token": next_str, "token_id": token_id,
                                        "prob": prob_val, "ttft_ms": ttft_ms,
                                        "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                                    })
                                break

                            cur_input_ids = idx_next
                            total_tokens += 1
                            collected_chunks.append(next_str)
                            elapsed = max(time.time() - start_pipeline_time, 1e-4)
                            yield _sse({
                                "event": "token", "token": next_str, "token_id": token_id,
                                "prob": prob_val, "ttft_ms": ttft_ms,
                                "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                            })
                            await asyncio.sleep(0.002)

                elapsed = max(time.time() - start_pipeline_time, 1e-4)
                tps_val = round(total_tokens / elapsed, 1)
                msg_id = _finalize_chat_reply("".join(collected_chunks), "Qwen-0.5B Instruct (Локальный интеллект)", ttft_ms=ttft_ms, tps=tps_val)
                yield _sse({
                    "event": "done", "done": True, "total_tokens": total_tokens,
                    "ttft_ms": ttft_ms, "tokens_per_sec": tps_val,
                    "final_model": "Qwen-0.5B Instruct (Локальный интеллект)",
                    "chat_id": req.chat_id if has_chat else None,
                    "message_id": msg_id,
                })
                return

            # ==================================================================
            # РЕЖИМ В: ДЕМОНСТРАЦИОННЫЙ КАСКАД (CHAR-LM -> WORD-LM -> QWEN) — ДЛЯ КУРСОВОЙ
            # ==================================================================
            elif mode in ("cascade", "multi_agent"):
                get_canonical_vocab()

                # 1. Агент 1: Анализатор
                yield _sse({
                    "event": "agent_start", "agent_id": 1, "agent_name": "Анализатор",
                    "text": "Анализ языка, интента и тона запроса..."
                })
                analysis = agent1_analyzer(req.prompt)
                yield _sse({
                    "event": "agent_done", "agent_id": 1, "agent_name": "Анализатор",
                    "data": analysis,
                    "text": f"{analysis['lang_title']} · {analysis['intent_title']} · {analysis['tone']}"
                })

                # 2. Агент 2: Сборщик роли
                yield _sse({
                    "event": "agent_start", "agent_id": 2, "agent_name": "Сборщик роли",
                    "text": "Обогащение системного промпта правилами канона..."
                })
                context = agent2_context_assembler(req.system_prompt, req.prompt, analysis, req.persona_id)
                yield _sse({
                    "event": "agent_done", "agent_id": 2, "agent_name": "Сборщик роли",
                    "data": {"rules": context["rules"]},
                    "text": f"Применено {len(context['rules'])} ролевых директив"
                })

                # 3. УРОВЕНЬ 1 КАСКАДА: Char-LM (~14 MB)
                yield _sse({
                    "event": "agent_start", "agent_id": 3, "agent_name": "Генератор",
                    "text": "Уровень 1: Char-LM (символьный трансформер)..."
                })
                yield _sse({
                    "event": "cascade_log", "level": 1, "model": "Char-LM", "status": "running",
                    "text": "🔤 Уровень 1: Запуск легкой модели Char-LM (tulga-step-1500)..."
                })

                m_char, t_char, _ = load_checkpoint("tulga-step-1500")
                char_passed = False
                char_text, char_probs, char_records, char_ttft, char_tps = ("", [], [], 0.0, 0.0)
                char_critic = {"score": 0, "passed": False, "summary": "Модель не загружена", "metrics": {}}

                if m_char is not None:
                    full_char_prompt = build_prompt(context["enriched_system_tulga"], req.prompt)
                    char_text, char_probs, char_records, char_ttft, char_tps = generate_tulga_sync(
                        m_char, t_char, full_char_prompt,
                        max_tokens=min(FIXED_MAX_NEW_TOKENS, 90),
                        temperature=FIXED_TEMPERATURE,
                        top_p=FIXED_TOP_P,
                        repetition_penalty=FIXED_REPETITION_PENALTY
                    )
                    char_critic = agent4_critic(char_text, char_probs, analysis["lang"], "char", req.prompt, req.system_prompt)
                    char_passed = char_critic["passed"]

                yield _sse({
                    "event": "critic_verdict", "model": "Char-LM", "score": char_critic["score"],
                    "passed": char_passed, "metrics": char_critic["metrics"],
                    "summary": f"Char-LM: {char_critic['summary']}", "draft": char_text[:80]
                })

                if char_passed:
                    yield _sse({
                        "event": "cascade_log", "level": 1, "model": "Char-LM", "status": "success",
                        "text": f"✅ Char-LM одобрена ({char_critic['score']}%)! Ответ принят на легком уровне."
                    })
                    for rec in char_records:
                        yield _sse({
                            "event": "token", "token": rec["token"], "token_id": rec["token_id"],
                            "prob": rec["prob"], "ttft_ms": char_ttft, "tokens_per_sec": char_tps, "done": False
                        })
                        await asyncio.sleep(0.003)

                    yield _sse({"event": "agent_done", "agent_id": 3, "text": "Char-LM завершила генерацию"})
                    yield _sse({"event": "agent_done", "agent_id": 4, "text": f"Одобрено ({char_critic['score']}%)"})
                    yield _sse({"event": "agent_done", "agent_id": 5, "text": "Ответ выдан в чат"})
                    msg_id = _finalize_chat_reply(char_text, "Char-LM", ttft_ms=char_ttft, tps=char_tps)
                    yield _sse({
                        "event": "done", "done": True, "total_tokens": len(char_records),
                        "ttft_ms": char_ttft, "tokens_per_sec": char_tps,
                        "critic_score": char_critic["score"], "final_model": "Char-LM",
                        "chat_id": req.chat_id if has_chat else None,
                        "message_id": msg_id,
                    })
                    return

                # Char-LM забракована -> Переход к Word-LM
                yield _sse({
                    "event": "cascade_log", "level": 1, "model": "Char-LM", "status": "rejected",
                    "text": f"❌ Char-LM не справилась ({char_critic['score']}%) ➔ передача управления Word-LM"
                })
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

                # 4. УРОВЕНЬ 2 КАСКАДА: Word-LM (~16 MB)
                yield _sse({
                    "event": "agent_start", "agent_id": 3, "agent_name": "Генератор",
                    "text": "Уровень 2: Word-LM (пословный трансформер)..."
                })
                yield _sse({
                    "event": "cascade_log", "level": 2, "model": "Word-LM", "status": "running",
                    "text": "📝 Уровень 2: Запуск пословной модели Word-LM (tulga-word-step-1500)..."
                })

                m_word, t_word, _ = load_checkpoint("tulga-word-step-1500")
                word_passed = False
                word_text, word_probs, word_records, word_ttft, word_tps = ("", [], [], 0.0, 0.0)
                word_critic = {"score": 0, "passed": False, "summary": "Модель не загружена", "metrics": {}}

                if m_word is not None:
                    full_word_prompt = build_prompt(context["enriched_system_tulga"], req.prompt)
                    word_text, word_probs, word_records, word_ttft, word_tps = generate_tulga_sync(
                        m_word, t_word, full_word_prompt,
                        max_tokens=min(FIXED_MAX_NEW_TOKENS, 90),
                        temperature=FIXED_TEMPERATURE,
                        top_p=FIXED_TOP_P,
                        repetition_penalty=FIXED_REPETITION_PENALTY
                    )
                    word_critic = agent4_critic(word_text, word_probs, analysis["lang"], "word", req.prompt, req.system_prompt)
                    word_passed = word_critic["passed"]

                yield _sse({
                    "event": "critic_verdict", "model": "Word-LM", "score": word_critic["score"],
                    "passed": word_passed, "metrics": word_critic["metrics"],
                    "summary": f"Word-LM: {word_critic['summary']}", "draft": word_text[:80]
                })

                if word_passed:
                    yield _sse({
                        "event": "cascade_log", "level": 2, "model": "Word-LM", "status": "success",
                        "text": f"✅ Word-LM одобрена ({word_critic['score']}%)! Ответ принят на пословном уровне."
                    })
                    for rec in word_records:
                        yield _sse({
                            "event": "token", "token": rec["token"], "token_id": rec["token_id"],
                            "prob": rec["prob"], "ttft_ms": word_ttft, "tokens_per_sec": word_tps, "done": False
                        })
                        await asyncio.sleep(0.003)

                    yield _sse({"event": "agent_done", "agent_id": 3, "text": "Word-LM завершила генерацию"})
                    yield _sse({"event": "agent_done", "agent_id": 4, "text": f"Одобрено ({word_critic['score']}%)"})
                    yield _sse({"event": "agent_done", "agent_id": 5, "text": "Ответ выдан в чат"})
                    msg_id = _finalize_chat_reply(word_text, "Word-LM", ttft_ms=word_ttft, tps=word_tps)
                    yield _sse({
                        "event": "done", "done": True, "total_tokens": len(word_records),
                        "ttft_ms": word_ttft, "tokens_per_sec": word_tps,
                        "critic_score": word_critic["score"], "final_model": "Word-LM",
                        "chat_id": req.chat_id if has_chat else None,
                        "message_id": msg_id,
                    })
                    return

                # Word-LM забракована -> Переход к Qwen-0.5B
                yield _sse({
                    "event": "cascade_log", "level": 2, "model": "Word-LM", "status": "rejected",
                    "text": f"❌ Word-LM не справилась ({word_critic['score']}%) ➔ передача управления Qwen-0.5B"
                })
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

                # 5. УРОВЕНЬ 3 КАСКАДА: Qwen-0.5B (с разделением LoRA / Base)
                yield _sse({
                    "event": "agent_start", "agent_id": 3, "agent_name": "Генератор",
                    "text": "Уровень 3: Qwen-0.5B (финальный интеллектуальный синтез)..."
                })
                yield _sse({
                    "event": "cascade_log", "level": 3, "model": "Qwen-0.5B", "status": "running",
                    "text": f"🚀 Уровень 3: Перехват Qwen-0.5B ({'LoRA-адаптер' if is_base else 'Базовая Instruct без LoRA'}) — синтез ответа..."
                })

                m_qwen, t_qwen, _ = load_checkpoint("tulga-qwen-lora")
                if m_qwen is None:
                    fallback_text = word_text or char_text or "[Модель Qwen недоступна]"
                    yield _sse({"event": "token", "token": fallback_text, "done": False})
                    yield _sse({"event": "done", "done": True, "total_tokens": 1, "ttft_ms": 0, "tokens_per_sec": 0})
                    return

                messages = [
                    {"role": "system", "content": context["enriched_system_qwen"]},
                    {"role": "user", "content": req.prompt.strip()}
                ]
                prompt_text = t_qwen.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                input_ids = t_qwen(prompt_text, return_tensors="pt").input_ids.to(DEVICE)
                stop_token_ids = {
                    t_qwen.eos_token_id,
                    t_qwen.convert_tokens_to_ids("<|im_end|>"),
                    t_qwen.convert_tokens_to_ids("<|endoftext|>")
                }

                first_token_time = None
                ttft_ms = 0.0
                total_tokens = 0
                qwen_reply_tokens = []
                qwen_probs = []
                generated_token_ids = []

                # Отключаем LoRA-адаптер для любых кастомных персонажей
                adapter_ctx = nullcontext() if is_base else m_qwen.disable_adapter()
                with adapter_ctx:
                    with torch.no_grad():
                        past_key_values = None
                        cur_input_ids = input_ids
                        for _ in range(FIXED_MAX_NEW_TOKENS):
                            outputs = m_qwen(input_ids=cur_input_ids, past_key_values=past_key_values, use_cache=True)
                            past_key_values = outputs.past_key_values
                            idx_next, prob_val = sample_next_token(
                                outputs.logits,
                                temperature=FIXED_TEMPERATURE,
                                top_p=FIXED_TOP_P,
                                generated_tokens=generated_token_ids,
                                repetition_penalty=FIXED_REPETITION_PENALTY
                            )
                            token_id = idx_next.item()

                            if token_id in stop_token_ids:
                                break

                            generated_token_ids.append(token_id)
                            next_str = t_qwen.decode([token_id])
                            if first_token_time is None:
                                first_token_time = time.time()
                                ttft_ms = round((first_token_time - start_pipeline_time) * 1000, 1)

                            if STOP_TOKEN in next_str:
                                next_str = next_str.replace(STOP_TOKEN, "")
                                if next_str:
                                    total_tokens += 1
                                    qwen_reply_tokens.append(next_str)
                                    qwen_probs.append(prob_val)
                                    elapsed = max(time.time() - start_pipeline_time, 1e-4)
                                    yield _sse({
                                        "event": "token", "token": next_str, "token_id": token_id,
                                        "prob": prob_val, "ttft_ms": ttft_ms,
                                        "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                                    })
                                break

                            cur_input_ids = idx_next
                            qwen_probs.append(prob_val)
                            qwen_reply_tokens.append(next_str)
                            total_tokens += 1
                            elapsed = max(time.time() - start_pipeline_time, 1e-4)

                            yield _sse({
                                "event": "token", "token": next_str, "token_id": token_id,
                                "prob": prob_val, "ttft_ms": ttft_ms,
                                "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False
                            })
                            await asyncio.sleep(0.003)

                yield _sse({
                    "event": "agent_done", "agent_id": 3, "agent_name": "Генератор",
                    "text": f"Qwen ({'LoRA' if is_base else 'Instruct'}): {total_tokens} токенов"
                })

                generated_text = "".join(qwen_reply_tokens)
                qwen_critic = agent4_critic(generated_text, qwen_probs, analysis["lang"], "qwen", req.prompt, req.system_prompt)
                qwen_score = qwen_critic["score"]
                qwen_passed = qwen_critic["passed"]

                yield _sse({
                    "event": "critic_verdict",
                    "model": "Qwen-0.5B",
                    "score": qwen_score,
                    "passed": qwen_passed,
                    "metrics": qwen_critic["metrics"],
                    "summary": f"Каскад завершен: Qwen ({'LoRA' if is_base else 'Instruct'}) — {qwen_critic['summary']}"
                })
                yield _sse({
                    "event": "cascade_log", "level": 3, "model": "Qwen-0.5B",
                    "status": "success" if qwen_passed else "rejected",
                    "text": f"{'✅' if qwen_passed else '⚠️'} Финальный вердикт Qwen: {qwen_critic['summary']}"
                })
                yield _sse({"event": "agent_done", "agent_id": 4, "text": f"{'Одобрено' if qwen_passed else 'Забраковано'} ({qwen_score}%)"})
                yield _sse({"event": "agent_done", "agent_id": 5, "text": "Ответ проверен и выдан"})

                elapsed = max(time.time() - start_pipeline_time, 1e-4)
                tps_val = round(total_tokens / elapsed, 1)
                msg_id = _finalize_chat_reply(generated_text, "Qwen-0.5B", ttft_ms=ttft_ms, tps=tps_val)
                yield _sse({
                    "event": "done", "done": True, "total_tokens": total_tokens,
                    "ttft_ms": ttft_ms, "tokens_per_sec": tps_val,
                    "critic_score": qwen_score, "final_model": "Qwen-0.5B",
                    "chat_id": req.chat_id if has_chat else None,
                    "message_id": msg_id,
                })
                return

            # ==================================================================
            # РЕЖИМ Г: ТЕСТ ВЫБРАННОГО ЧЕКПОИНТА НАПРЯМУЮ
            # ==================================================================
            else:
                model, tokenizer, model_type = load_checkpoint(req.checkpoint)
                if model is None:
                    yield _sse({"event": "token", "token": f"[Чекпоинт '{req.checkpoint}' не найден]", "done": False})
                    yield _sse({"event": "done", "done": True, "total_tokens": 0, "ttft_ms": 0, "tokens_per_sec": 0})
                    return

                if model_type == "qwen":
                    messages = [
                        {"role": "system", "content": req.system_prompt.strip()},
                        {"role": "user", "content": req.prompt.strip()}
                    ]
                    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(DEVICE)
                    stop_token_ids = {
                        tokenizer.eos_token_id,
                        tokenizer.convert_tokens_to_ids("<|im_end|>"),
                        tokenizer.convert_tokens_to_ids("<|endoftext|>")
                    }
                    first_token_time = None
                    ttft_ms = 0.0
                    total_tokens = 0
                    generated_token_ids = []

                    adapter_ctx = nullcontext() if is_base else model.disable_adapter()
                    with adapter_ctx:
                        with torch.no_grad():
                            past_key_values = None
                            cur_input_ids = input_ids
                            for _ in range(FIXED_MAX_NEW_TOKENS):
                                outputs = model(input_ids=cur_input_ids, past_key_values=past_key_values, use_cache=True)
                                past_key_values = outputs.past_key_values
                                idx_next, prob_val = sample_next_token(
                                    outputs.logits,
                                    temperature=FIXED_TEMPERATURE,
                                    top_p=FIXED_TOP_P,
                                    generated_tokens=generated_token_ids,
                                    repetition_penalty=FIXED_REPETITION_PENALTY
                                )
                                token_id = idx_next.item()
                                if token_id in stop_token_ids:
                                    break
                                generated_token_ids.append(token_id)
                                next_str = tokenizer.decode([token_id])
                                if first_token_time is None:
                                    first_token_time = time.time()
                                    ttft_ms = round((first_token_time - start_pipeline_time) * 1000, 1)
                                if STOP_TOKEN in next_str:
                                    next_str = next_str.replace(STOP_TOKEN, "")
                                    if next_str:
                                        total_tokens += 1
                                        yield _sse({"event": "token", "token": next_str, "token_id": token_id, "prob": prob_val, "ttft_ms": ttft_ms, "tokens_per_sec": 0, "done": False})
                                    break
                                cur_input_ids = idx_next
                                total_tokens += 1
                                elapsed = max(time.time() - start_pipeline_time, 1e-4)
                                yield _sse({"event": "token", "token": next_str, "token_id": token_id, "prob": prob_val, "ttft_ms": ttft_ms, "tokens_per_sec": round(total_tokens / elapsed, 1), "done": False})
                                await asyncio.sleep(0.003)
                    elapsed = max(time.time() - start_pipeline_time, 1e-4)
                    yield _sse({"event": "done", "done": True, "total_tokens": total_tokens, "ttft_ms": ttft_ms, "tokens_per_sec": round(total_tokens / elapsed, 1)})
                else:
                    full_prompt = build_prompt(req.system_prompt, req.prompt)
                    _, _, records, ttft_ms, tps = generate_tulga_sync(
                        model, tokenizer, full_prompt,
                        max_tokens=FIXED_MAX_NEW_TOKENS,
                        temperature=FIXED_TEMPERATURE,
                        top_p=FIXED_TOP_P,
                        repetition_penalty=FIXED_REPETITION_PENALTY
                    )
                    for rec in records:
                        yield _sse({
                            "event": "token", "token": rec["token"], "token_id": rec["token_id"],
                            "prob": rec["prob"], "ttft_ms": ttft_ms, "tokens_per_sec": tps, "done": False
                        })
                        await asyncio.sleep(0.004)
                    yield _sse({"event": "done", "done": True, "total_tokens": len(records), "ttft_ms": ttft_ms, "tokens_per_sec": tps})

        except Exception as exc:
            print(f"[Tulga Stream Error] {exc}")
            yield _sse({
                "event": "token",
                "token": f"\n[Системное сообщение: {exc}]",
                "done": False
            })
            yield _sse({"event": "done", "done": True, "total_tokens": 0, "ttft_ms": 0, "tokens_per_sec": 0})

    return StreamingResponse(token_stream(), media_type="text/event-stream")
