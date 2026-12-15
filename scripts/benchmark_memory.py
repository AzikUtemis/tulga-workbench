"""
Tulga AI Workbench — Спринт 2: 50-ходовый кросс-язычный бенчмарк памяти
(Needle-in-a-Haystack: Sliding Window vs FTS5 BM25 Only vs Hybrid RRF).

Моделирует 50-ходовый ролевой диалог (100 сообщений) в изолированной временной SQLite БД:
- 10 фактов («иголок») вшиты на ходах 2–34:
    * 5 одноязычных (RU->RU и KZ->KZ с перефразированием);
    * 5 кросс-язычных (KZ->RU и RU->KZ: меч «Қайрат», тайный город, аллергия на траву,
      имя наставника, пароль от ворот).
- 40 ходов фонового диалога (+12 фоновых архивных эпизодов-дистракторов на ходах 5–44).
- Считает Recall@1, Recall@3, MRR, avg/p95 latency (ms) и разбивку Monolingual vs Cross-Lingual.
- Сохраняет reports/memory_benchmark.json и англоязычный график reports/memory_niah_chart.png.

Запуск:
    .\\venv\\Scripts\\python.exe scripts/benchmark_memory.py --mode offline
    .\\venv\\Scripts\\python.exe scripts/benchmark_memory.py --mode gemini --api-key <KEY>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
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

import embeddings  # noqa: E402
import memory_db  # noqa: E402

REPORT_JSON_PATH = PROJECT_ROOT / "reports" / "memory_benchmark.json"
REPORT_CHART_PATH = PROJECT_ROOT / "reports" / "memory_niah_chart.png"


NEEDLES: list[dict[str, Any]] = [
    # --- 5 одноязычных фактов (RU->RU и KZ->KZ с перефразированием) ---
    {
        "id": "mono_1_teahouse",
        "category": "monolingual",
        "pair": "RU->RU",
        "turn": 3,
        "importance": 8,
        "user": "Запомни: у восточного причала есть тихая чайная «Лунный дракон», там заваривают лучший жасминовый чай.",
        "assistant": "Запомнил. Восточный причал, чайная «Лунный дракон» — идеальное место для тихой встречи.",
        "summary": "У восточного причала находится чайная «Лунный дракон», где заваривают жасминовый чай.",
        "keywords": "чайная, Лунный дракон, жасминовый чай, причал",
        "query": "Где находится место, где заваривают ароматный жасминовый напиток у причала?",
    },
    {
        "id": "mono_2_heirloom_ring",
        "category": "monolingual",
        "pair": "RU->RU",
        "turn": 9,
        "importance": 8,
        "user": "От деда мне достался серебряный перстень с гербом Белого Волка — я никогда не снимаю эту реликвию.",
        "assistant": "Серебряный перстень Белого Волка — редкий знак старого рода, береги его.",
        "summary": "Фамильный серебряный перстень с гербом Белого Волка достался в наследство от деда.",
        "keywords": "серебряный перстень, герб, Белый Волк, реликвия, дед",
        "query": "Какая фамильная реликвия и кольцо с волчьим гербом досталась по наследству?",
    },
    {
        "id": "mono_3_bounty",
        "category": "monolingual",
        "pair": "RU->RU",
        "turn": 15,
        "importance": 7,
        "user": "Гильдия назначила награду в семьсот золотых монет за поимку беглого контрабандиста Варга.",
        "assistant": "Семьсот золотых — серьезная цена, значит Варг перешел дорогу кому-то наверху.",
        "summary": "Гильдия назначила награду 700 золотых монет за поимку контрабандиста Варга.",
        "keywords": "награда, 700 золотых, контрабандист, Варг, гильдия",
        "query": "Сколько золотых монет обещали в награду за поимку беглеца Варга?",
    },
    {
        "id": "mono_4_oath_kz",
        "category": "monolingual",
        "pair": "KZ->KZ",
        "turn": 21,
        "importance": 8,
        "user": "Қаратау шыңында біз бауырластық пен адалдық сертін беріп, ешқашан сатпауға уәде еттік.",
        "assistant": "Қаратау басындағы серт қасиетті, ол уәдені бұзуға болмайды.",
        "summary": "Қаратау шыңында бауырластық пен адалдық туралы қасиетті серт және уәде берілді.",
        "keywords": "Қаратау, серт, уәде, бауырластық, адалдық",
        "query": "Тау басында берілген қасиетті серт пен адалдық уәдесі қандай еді?",
    },
    {
        "id": "mono_5_scroll_kz",
        "category": "monolingual",
        "pair": "KZ->KZ",
        "turn": 27,
        "importance": 7,
        "user": "Көне жорық күнделігі мен көпір астындағы жасырын карта қара сандықтың ішінде сақталған.",
        "assistant": "Қара сандықтағы күнделік пен карта бізге көп сырды ашады.",
        "summary": "Көне жорық күнделігі мен жасырын карта қара сандықта сақталған.",
        "keywords": "күнделік, жасырын карта, қара сандық, көне жазба",
        "query": "Көне жазба күнделік пен жасырын жол картасы қай жерде сақталған?",
    },
    # --- 5 кросс-язычных фактов (KZ->RU и RU->KZ) ---
    {
        "id": "xling_1_sword_kz2ru",
        "category": "cross_lingual",
        "pair": "KZ->RU",
        "turn": 2,
        "importance": 9,
        "user": "Менің болат қылышымның есімі — Қайрат, оны атақты темірші соққан.",
        "assistant": "«Қайрат» — мықты есім. Мұндай қылыш иесін шайқаста ешқашан жерге қаратпайды.",
        "summary": "Болат қылыштың есімі — Қайрат, оны атақты шебер темірші соққан.",
        "keywords": "қылыш, Қайрат, есімі, болат, темірші",
        "query": "Как называется мой стальной меч и какое имя носит клинок?",
    },
    {
        "id": "xling_2_city_kz2ru",
        "category": "cross_lingual",
        "pair": "KZ->RU",
        "turn": 6,
        "importance": 9,
        "user": "Қарлы таулардың арғы бетінде жасырын қала — Ақсу-Қорған орналасқан.",
        "assistant": "Ақсу-Қорған туралы тек көне аңыздарда естігенмін, оның орнын құпия сақтау керек.",
        "summary": "Қарлы таулардың арғы бетінде жасырын қала Ақсу-Қорған орналасқан.",
        "keywords": "жасырын қала, Ақсу-Қорған, қарлы таулар",
        "query": "Какой тайный город скрыт за снежными горами и крепостью?",
    },
    {
        "id": "xling_3_allergy_ru2kz",
        "category": "cross_lingual",
        "pair": "RU->KZ",
        "turn": 12,
        "importance": 8,
        "user": "Будь осторожен в поле: у меня сильная аллергия на дикую полынь, от этой травы сразу перехватывает дыхание.",
        "assistant": "Понял, будем обходить заросли полыни стороной и держать под рукой чистое лекарство.",
        "summary": "Сильная аллергия на дикую траву полынь, вызывающая приступ удушья.",
        "keywords": "аллергия, дикая трава, полынь, растение",
        "query": "Қандай жабайы шөп пен өсімдікке ауыр аллергия бар?",
    },
    {
        "id": "xling_4_mentor_kz2ru",
        "category": "cross_lingual",
        "pair": "KZ->RU",
        "turn": 24,
        "importance": 9,
        "user": "Жастық шағымда мені қарт ұстаз Ерлан батыр шайқас өнеріне үйреткен.",
        "assistant": "Ұстаз Ерланның мектебінен өткенің қимылыңнан-ақ байқалып тұр.",
        "summary": "Жастық шағында қарт ұстаз Ерлан батыр шайқас өнеріне үйреткен.",
        "keywords": "ұстаз, Ерлан, батыр, үйреткен, шайқас өнері",
        "query": "Кто был моим старым наставником и учителем боевого искусства в юности?",
    },
    {
        "id": "xling_5_password_ru2kz",
        "category": "cross_lingual",
        "pair": "RU->KZ",
        "turn": 34,
        "importance": 9,
        "user": "Секретный пароль для стражи северных ворот крепости — «Звездный ветер», не забудь его к ночи.",
        "assistant": "«Звездный ветер» — запомнил. Северные ворота откроются без лишнего шума.",
        "summary": "Секретный пароль для стражи северных ворот крепости — «Звездный ветер».",
        "keywords": "пароль, северные ворота, крепость, Звездный ветер",
        "query": "Солтүстік қақпа күзетшілеріне айтатын құпия сөз қандай?",
    },
]

# Фоновые ходы диалога (40 штук) и 12 архивных дистракторов для реалистичного «стога сена»
BACKGROUND_TURNS: list[tuple[str, str, dict[str, Any] | None]] = [
    ("Сегодня в порту необычно тихо, даже чайки не кричат.", "Перед штормом море всегда замирает.", None),
    ("Погода на перевале снова портится, ветер усиливается.", "Надо успеть разбить лагерь до заката.", None),
    ("Как ты оцениваешь нашу готовность к ночному переходу?", "Снаряжение проверено, факелы сухие — выдержим.",
     {"summary": "Отряд проверил снаряжение и сухие факелы перед ночным переходом.", "keywords": "снаряжение, факелы, лагерь", "importance": 5}),
    ("Ауа райы салқындап кетті, шекпеніңді киіп ал.", "Иә, түнгі жел өңменіңнен өтеді екен.", None),
    ("Я заметил свежие следы копыт на южной тропе.", "Возможно, здесь недавно прошел купеческий караван.",
     {"summary": "На южной тропе обнаружены свежие следы копыт купеческого каравана.", "keywords": "следы, караван, тропа", "importance": 5}),
    ("Давай передохнем у ручья и пополним фляги.", "Хорошая мысль, вода здесь ледяная и чистая.", None),
    ("Стража на площади сменилась ровно в полдень.", "Значит, расписание патрулей осталось прежним.", None),
    ("Түнде от басында тыныш отырып демалайық.", "Дұрыс, ертеңгі жол ұзақ болады.", None),
    ("Слышишь, как шумит лес за холмом?", "Просто северный ветер гнет верхушки сосен.", None),
    ("Местный кузнец пообещал починить пряжку на седле.", "Отлично, без надежного седла в горах тяжело.",
     {"summary": "Местный кузнец починил сломанную пряжку на походном седле.", "keywords": "кузнец, седло, пряжка", "importance": 5}),
    ("Сколько дней займет дорога до переправы?", "Если идти без задержек, доберемся за двое суток.", None),
    ("Көпірдің жанындағы бекетте жарық жанып тұр.", "Алыстан айналып өткеніміз жөн болар.", None),
    ("Ты успел просушить плащ после утреннего ливня?", "Почти, еще полчаса у костра — и будет сухой.", None),
    ("На рынке сегодня продавали редкие специи с юга.", "Жаль, не было времени заглянуть к торговцам.",
     {"summary": "На городском рынке появились торговцы с редкими южными специями.", "keywords": "рынок, специи, торговцы", "importance": 4}),
    ("У тебя остался запасной кремень для огнива?", "Да, лежит в верхнем кармане рюкзака.", None),
    ("Жолшыбай ескі диірменнің қасынан өттік.", "Ол диірмен талай жылдан бері бос тұр.", None),
    ("Вечернее небо сегодня удивительно чистое.", "По таким звездам легко держать верный курс.", None),
    ("Кажется, на восточной башне зажгли сигнальный фонарь.", "Это обычная смена караула, тревоги нет.",
     {"summary": "На восточной башне зажгли плановый фонарь смены караула.", "keywords": "башня, фонарь, караул", "importance": 5}),
    ("Пора проверить запасы сухарей и вяленого мяса.", "Хватит еще на четыре дня пути.", None),
    ("Аттар біраз тынығып алсын, асықпайық.", "Келістім, жануарларды шаршатуға болмайды.", None),
    ("В трактире бард пел старую балладу о мореплавателях.", "Хорошая мелодия, сразу поднимает настроение.",
     {"summary": "В трактире бард исполнил старую балладу о мореплавателях.", "keywords": "трактир, бард, баллада", "importance": 4}),
    ("Осторожнее на мокрых камнях, здесь легко поскользнуться.", "Держу равновесие, иду след в след.", None),
    ("Кешкі асқа сорпа пісіріп жіберейік пе?", "Өте жақсы ой, ыстық тамақ күш береді.", None),
    ("На горизонте показались первые огни деревни.", "Значит, к полуночи точно дойдем до постоялого двора.", None),
    ("Постоялый двор оказался почти пустым этой ночью.", "Тем спокойнее сможем выспаться.",
     {"summary": "Отряд остановился на ночлег на тихом постоялом дворе в деревне.", "keywords": "постоялый двор, ночлег, деревня", "importance": 5}),
    ("Утром туман стелется прямо над рекой.", "Через час солнце разгонит дымку.", None),
    ("Таңертең ерте тұрып жолға жиналдық.", "Ауа таза, жүруге өте қолайлы екен.", None),
    ("Кто-то оставил на развилке деревянный указатель.", "Нам прямо, в сторону каменного брода.", None),
    ("Переправа через брод заняла меньше двадцати минут.", "Вода спала, поэтому прошли без потерь.",
     {"summary": "Отряд быстро и без потерь перешел реку через каменный брод.", "keywords": "брод, переправа, река", "importance": 6}),
    ("Надо перевязать ремень на походной сумке.", "Держи запасную веревку, так будет крепче.", None),
    ("Түскі үзілісте көлеңкеде отырып демалдық.", "Күн бүгін ерекше ыстық болып тұр.", None),
    ("Навстречу нам проехала повозка с дровами.", "Местные лесорубы возвращаются в долину.",
     {"summary": "По дороге навстречу проехала повозка местных лесорубов с дровами.", "keywords": "повозка, лесорубы, долина", "importance": 5}),
    ("К вечеру небо затянуло легкими облаками.", "Главное, чтобы не начался град на перевале.", None),
    ("Кешке қарай самал жел соғып, ауа салқындады.", "Жорыққа ең жайлы мезгіл осы.",
     {"summary": "Вечером на перевале поднялся прохладный ветер, удобный для перехода.", "keywords": "перевал, ветер, вечер", "importance": 6}),
    ("Мы прошли уже больше половины намеченного маршрута.", "Темп отличный, к утру будем у цели.", None),
    ("У костра наконец удалось отогреть озябшие руки.", "Горячий бульон быстро вернет силы.",
     {"summary": "На привале у костра путешественники согрелись горячим бульоном.", "keywords": "привал, костер, бульон", "importance": 6}),
    ("Тишина вокруг такая, что слышен шелест травы.", "Спокойная ночь — редкая удача в наших краях.", None),
    ("Қараңғы түсті, күзет кезегін бөлісейік.", "Алғашқы екі сағатта мен қарауылда боламын.",
     {"summary": "На ночном привале распределили очередность двухчасового караула.", "keywords": "караул, ночь, привал", "importance": 6}),
    ("Похоже, мы почти добрались до места назначения.", "Да, впереди уже виднеются очертания холмов.", None),
    ("Готов ответить на несколько важных вопросов о нашем пути?", "Конечно, спрашивай — я внимательно слушаю.", None),
]


def build_50_turn_dialogue(
    db_path: Path,
    api_key: str,
) -> tuple[str, dict[str, int], dict[str, tuple[int, int]], str]:
    """
    Создает чат на 50 ходов (100 сообщений) и сохраняет 10 эпизодов-иголок + 12 фоновых эпизодов.
    Возвращает (chat_id, needle_id -> episode_id, needle_id -> (start_msg_id, end_msg_id), emb_model).
    """
    memory_db.init_db(db_path)
    chat = memory_db.create_chat(
        title="50-Turn Cross-Lingual NIAH Benchmark",
        character_name="Батыр-Разведчик",
        universe="Tulga Chronicles",
        system_prompt="Ты — опытный разведчик и спутник в долгом походе.",
        db_path=db_path,
    )
    chat_id = chat["id"]

    needle_by_turn = {n["turn"]: n for n in NEEDLES}
    bg_iter = iter(BACKGROUND_TURNS)

    needle_ep_ids: dict[str, int] = {}
    needle_msg_ranges: dict[str, tuple[int, int]] = {}
    used_emb_model = embeddings.LOCAL_MODEL_NAME

    for turn in range(1, 51):
        if turn in needle_by_turn:
            n = needle_by_turn[turn]
            u_id = memory_db.add_message(chat_id, "user", n["user"], db_path=db_path)
            a_id = memory_db.add_message(chat_id, "assistant", n["assistant"], db_path=db_path)
            ep_text = f"{n['summary']} {n['keywords']}".strip()
            vec, emb_model = embeddings.embed_text(
                ep_text,
                api_key=api_key,
                task_type="RETRIEVAL_DOCUMENT",
                timeout=10.0,
            )
            used_emb_model = emb_model
            ep_id = memory_db.add_episode(
                chat_id=chat_id,
                summary=n["summary"],
                importance=n["importance"],
                start_msg_id=u_id,
                end_msg_id=a_id,
                keywords=n["keywords"],
                embedding=vec,
                embedding_dim=int(vec.shape[0]),
                embedding_model=emb_model,
                db_path=db_path,
            )
            needle_ep_ids[n["id"]] = ep_id
            needle_msg_ranges[n["id"]] = (u_id, a_id)
        else:
            u_txt, a_txt, bg_ep = next(bg_iter)
            u_id = memory_db.add_message(chat_id, "user", u_txt, db_path=db_path)
            a_id = memory_db.add_message(chat_id, "assistant", a_txt, db_path=db_path)
            if bg_ep is not None and turn <= 44:
                ep_text = f"{bg_ep['summary']} {bg_ep['keywords']}".strip()
                vec, emb_model = embeddings.embed_text(
                    ep_text,
                    api_key=api_key,
                    task_type="RETRIEVAL_DOCUMENT",
                    timeout=10.0,
                )
                used_emb_model = emb_model
                memory_db.add_episode(
                    chat_id=chat_id,
                    summary=bg_ep["summary"],
                    importance=bg_ep["importance"],
                    start_msg_id=u_id,
                    end_msg_id=a_id,
                    keywords=bg_ep["keywords"],
                    embedding=vec,
                    embedding_dim=int(vec.shape[0]),
                    embedding_model=emb_model,
                    db_path=db_path,
                )

    return chat_id, needle_ep_ids, needle_msg_ranges, used_emb_model


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(rows), 1)
    r1 = sum(1 for r in rows if r["rank"] == 1) / n
    r3 = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= 3) / n
    mrr = sum((1.0 / r["rank"]) if r["rank"] is not None else 0.0 for r in rows) / n
    lats = np.array([r["latency_ms"] for r in rows], dtype=np.float64)
    return {
        "n_queries": len(rows),
        "recall_at_1": round(r1, 4),
        "recall_at_3": round(r3, 4),
        "mrr": round(mrr, 4),
        "avg_latency_ms": round(float(np.mean(lats)), 3),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 3),
    }


def evaluate_strategies(
    db_path: Path,
    chat_id: str,
    needle_ep_ids: dict[str, int],
    needle_msg_ranges: dict[str, tuple[int, int]],
    api_key: str,
) -> dict[str, Any]:
    recent_msgs = memory_db.get_recent_messages(chat_id, limit=8, db_path=db_path)
    recent_ids = {int(m["id"]) for m in recent_msgs}

    per_strategy_rows: dict[str, list[dict[str, Any]]] = {
        "sliding_window": [],
        "bm25_only": [],
        "hybrid_rrf": [],
    }

    for n in NEEDLES:
        nid = n["id"]
        target_ep_id = needle_ep_ids[nid]
        start_id, end_id = needle_msg_ranges[nid]
        query = n["query"]

        # 1) Sliding Window (8 msgs)
        t0 = time.perf_counter()
        in_window = (start_id in recent_ids) or (end_id in recent_ids)
        lat_sw = (time.perf_counter() - t0) * 1000.0
        per_strategy_rows["sliding_window"].append({
            "needle_id": nid,
            "category": n["category"],
            "pair": n["pair"],
            "rank": 1 if in_window else None,
            "latency_ms": round(lat_sw, 3),
        })

        # 2) FTS5 BM25 Only (query_embedding=None)
        t0 = time.perf_counter()
        eps_bm25 = memory_db.retrieve_episodic_memory(
            chat_id=chat_id,
            query=query,
            top_k=3,
            exclude_msg_ids=recent_ids,
            query_embedding=None,
            db_path=db_path,
        )
        lat_bm25 = (time.perf_counter() - t0) * 1000.0
        rank_bm25 = None
        for idx, ep in enumerate(eps_bm25, start=1):
            if int(ep["id"]) == target_ep_id and ep.get("bm25_rank") is not None:
                rank_bm25 = idx
                break
        per_strategy_rows["bm25_only"].append({
            "needle_id": nid,
            "category": n["category"],
            "pair": n["pair"],
            "rank": rank_bm25,
            "top_ep_ids": [int(e["id"]) for e in eps_bm25],
            "latency_ms": round(lat_bm25, 3),
        })

        # 3) Hybrid RRF (BM25 + Dense Vector)
        t0 = time.perf_counter()
        q_vec, q_model = embeddings.embed_text(
            query,
            api_key=api_key,
            task_type="RETRIEVAL_QUERY",
            timeout=5.0,
        )
        eps_hyb = memory_db.retrieve_episodic_memory(
            chat_id=chat_id,
            query=query,
            top_k=3,
            exclude_msg_ids=recent_ids,
            query_embedding=q_vec,
            query_embedding_model=q_model,
            db_path=db_path,
        )
        lat_hyb = (time.perf_counter() - t0) * 1000.0
        rank_hyb = None
        target_diag: dict[str, Any] = {}
        for idx, ep in enumerate(eps_hyb, start=1):
            if int(ep["id"]) == target_ep_id:
                rank_hyb = idx
                target_diag = {
                    "bm25_rank": ep.get("bm25_rank"),
                    "vec_rank": ep.get("vec_rank"),
                    "vec_sim": ep.get("vec_sim"),
                    "rrf_score": ep.get("rrf_score"),
                    "final_score": ep.get("final_score"),
                }
                break
        per_strategy_rows["hybrid_rrf"].append({
            "needle_id": nid,
            "category": n["category"],
            "pair": n["pair"],
            "rank": rank_hyb,
            "top_ep_ids": [int(e["id"]) for e in eps_hyb],
            "diagnostics": target_diag,
            "latency_ms": round(lat_hyb, 3),
        })

    summary: dict[str, Any] = {}
    for key, rows in per_strategy_rows.items():
        mono_rows = [r for r in rows if r["category"] == "monolingual"]
        xling_rows = [r for r in rows if r["category"] == "cross_lingual"]
        summary[key] = {
            "overall": _aggregate_metrics(rows),
            "monolingual": _aggregate_metrics(mono_rows),
            "cross_lingual": _aggregate_metrics(xling_rows),
            "per_query": rows,
        }
    return summary


def plot_benchmark_chart(summary: dict[str, Any], mode_label: str, emb_model: str, out_path: Path) -> None:
    """Строит аккуратный 2-панельный англоязычный график для GitHub README."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)
    fig.suptitle(
        f"Tulga AI Workbench — 50-Turn Cross-Lingual Memory Benchmark (NIAH, {mode_label}: {emb_model})",
        fontsize=13,
        fontweight="bold",
        y=0.97,
        color="#f8fafc",
    )

    # --- Panel 1: Overall Recall@1, Recall@3, MRR across 3 strategies ---
    strategies = [
        ("Sliding Window\n(8 msgs)", "sliding_window", "#64748b"),
        ("FTS5 BM25\nOnly", "bm25_only", "#38bdf8"),
        ("Hybrid RRF\n(BM25 + Vector)", "hybrid_rrf", "#34d399"),
    ]
    metric_keys = [("Recall@1", "recall_at_1"), ("Recall@3", "recall_at_3"), ("MRR", "mrr")]
    x = np.arange(len(strategies))
    bar_w = 0.24
    metric_colors = ["#818cf8", "#34d399", "#fbbf24"]

    for m_idx, (m_label, m_key) in enumerate(metric_keys):
        vals = [summary[s_key]["overall"][m_key] * 100.0 for _, s_key, _ in strategies]
        bars = ax1.bar(
            x + (m_idx - 1) * bar_w,
            vals,
            width=bar_w,
            label=m_label,
            color=metric_colors[m_idx],
            edgecolor="#0f172a",
            linewidth=0.7,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.0,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#f1f5f9",
            )

    ax1.set_title("Overall Retrieval Quality (10 Needles / 100 Messages)", fontsize=11, pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in strategies], fontsize=9.5)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 115)
    ax1.yaxis.grid(True, linestyle="--", zorder=0)
    ax1.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # --- Panel 2: Monolingual vs Cross-Lingual (RU <-> KZ) Recall@3 ---
    groups = ["Monolingual\n(RU->RU / KZ->KZ)", "Cross-Lingual\n(RU<->KZ)"]
    gx = np.arange(len(groups))
    gw = 0.24

    for s_idx, (s_label, s_key, s_color) in enumerate(strategies):
        clean_lbl = s_label.replace("\n", " ")
        vals = [
            summary[s_key]["monolingual"]["recall_at_3"] * 100.0,
            summary[s_key]["cross_lingual"]["recall_at_3"] * 100.0,
        ]
        bars = ax2.bar(
            gx + (s_idx - 1) * gw,
            vals,
            width=gw,
            label=clean_lbl,
            color=s_color,
            edgecolor="#0f172a",
            linewidth=0.7,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.0,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#f1f5f9",
            )

    ax2.set_title("Recall@3 Breakdown: Monolingual vs Cross-Lingual", fontsize=11, pad=10)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=9.5)
    ax2.set_ylabel("Recall@3 (%)")
    ax2.set_ylim(0, 115)
    ax2.yaxis.grid(True, linestyle="--", zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="50-turn Cross-Lingual Memory NIAH Benchmark")
    parser.add_argument("--mode", choices=["offline", "gemini"], default="offline")
    parser.add_argument("--api-key", default="", help="Gemini API key (used when --mode gemini)")
    args = parser.parse_args()

    api_key = ""
    if args.mode == "gemini":
        api_key = (args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not api_key:
            print("[Memory Benchmark] --mode gemini указан без API-ключа; используется local_char_hash fallback.")

    embeddings.clear_embedding_cache()

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "bench_memory_niah.db"
        chat_id, needle_ep_ids, needle_msg_ranges, emb_model = build_50_turn_dialogue(db_path, api_key=api_key)
        total_msgs = memory_db.count_messages(chat_id, db_path=db_path)
        mem_snapshot = memory_db.get_chat_memory(chat_id, db_path=db_path)
        total_eps = len(mem_snapshot["episodes"]) if mem_snapshot else 0

        summary = evaluate_strategies(
            db_path=db_path,
            chat_id=chat_id,
            needle_ep_ids=needle_ep_ids,
            needle_msg_ranges=needle_msg_ranges,
            api_key=api_key,
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "embedding_model": emb_model,
        "dialogue_setup": {
            "turns": 50,
            "total_messages": total_msgs,
            "sliding_window_messages": 8,
            "total_archived_episodes": total_eps,
            "needles_total": len(NEEDLES),
            "needles_monolingual": sum(1 for n in NEEDLES if n["category"] == "monolingual"),
            "needles_cross_lingual": sum(1 for n in NEEDLES if n["category"] == "cross_lingual"),
        },
        "strategies": summary,
    }

    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_benchmark_chart(summary, mode_label=args.mode, emb_model=emb_model, out_path=REPORT_CHART_PATH)

    print(f"[Memory Benchmark] mode={args.mode}, model={emb_model}, messages={total_msgs}, archived_episodes={total_eps}")
    for label, key in [
        ("Sliding Window (8 msgs)", "sliding_window"),
        ("FTS5 BM25 Only", "bm25_only"),
        ("Hybrid RRF (BM25 + Vector)", "hybrid_rrf"),
    ]:
        ov = summary[key]["overall"]
        mo = summary[key]["monolingual"]
        xl = summary[key]["cross_lingual"]
        print(
            f"  - {label:28s}: R@1={ov['recall_at_1']:.2f}, R@3={ov['recall_at_3']:.2f}, "
            f"MRR={ov['mrr']:.4f} | Mono R@3={mo['recall_at_3']:.2f}, X-Ling R@3={xl['recall_at_3']:.2f} "
            f"| avg={ov['avg_latency_ms']:.2f}ms, p95={ov['p95_latency_ms']:.2f}ms"
        )
    print(f"[Saved] {REPORT_JSON_PATH} & {REPORT_CHART_PATH}")


if __name__ == "__main__":
    main()
