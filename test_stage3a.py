"""
Быстрый CPU-only unit-тест модулей Этапа 3A (без загрузки GPU-моделей и без uvicorn):
1. Персистентная SQLite БД + FTS5 + клонирование/удаление чатов.
2. Трехфакторная формула эпизодической памяти (Recency / Importance / Relevance)
   и подгрузка соседних сообщений (start_msg_id - 2 .. end_msg_id + 2).
3. Скользящее окно последних 8 реплик при сборке контекста.
4. Санитизация Gemini API Key (включая вставку полной команды curl).
5. Умный маршрутизатор 4 GGUF LoRA-адаптеров (KZ, KZ-эмоции, RU-логика, RU-РП, ручные).
6. Оффлайн цикл Sleep-Time агента (эпизоды, сарказм/настроение, рефлексии каждые 10 реплик) + DPO-сборщик.
7. Детекция поддержки горячего переключения LoRA у llama-server.exe и наличие API маршрутов в app.py.
"""

import os
import json
import time
import tempfile
from pathlib import Path

import numpy as np

import embeddings
import memory_db
import router_model
import sleep_agent
import llama_engine
from app import app


def test_key_sanitization() -> None:
    assert sleep_agent.sanitize_gemini_api_key("   AIzaSyDemoKey1234567890ABCD   \n") == "AIzaSyDemoKey1234567890ABCD"

    curl_aiza = (
        'curl "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent" '
        "-H 'x-goog-api-key: AIzaSyCurlExtracted9876543210XYZ' -X POST -d '{}'"
    )
    assert sleep_agent.sanitize_gemini_api_key(curl_aiza) == "AIzaSyCurlExtracted9876543210XYZ"

    curl_aq = (
        "curl https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        "?key=AQ.Ab8RN6TestToken_1234567890 -H 'Content-Type: application/json'"
    )
    assert sleep_agent.sanitize_gemini_api_key(curl_aq) == "AQ.Ab8RN6TestToken_1234567890"
    assert sleep_agent.sanitize_gemini_api_key("   \n\t  ") == ""
    print("[PASS] 1. Санитизация Gemini API Key (включая curl/AQ./AIza...)")


def test_lora_router() -> None:
    # 1. Казахский текст -> строго lora_kz_native: 0.75 (остальные 0.0) + system-напоминание
    w_kz = llama_engine.select_lora_weights("Зуко, менімен жекпе-жекке шығасың ба?")
    assert w_kz == {"lora_ru_logic": 0.0, "lora_kz_native": 0.75, "lora_psyche": 0.0, "lora_anime_rp": 0.0}
    w_kz_emo = llama_engine.select_lora_weights("Жүрегіңдегі қорқыныш пен сенім туралы айтшы")
    assert w_kz_emo == {"lora_ru_logic": 0.0, "lora_kz_native": 0.75, "lora_psyche": 0.0, "lora_anime_rp": 0.0}

    sample_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Сәлем!"}]
    kz_injected = llama_engine.inject_kz_reminder_if_needed(sample_msgs, w_kz)
    assert len(kz_injected) == 3 and kz_injected[1]["role"] == "system"
    assert "қазақ тілінде" in kz_injected[1]["content"]

    # 2. Английский текст (EN) -> anime_rp: 0.30 + psyche: 0.25 (остальные 0.0)
    w_en = llama_engine.select_lora_weights("Tell me honestly, Patrick, how do you read people so easily?")
    assert w_en == {"lora_ru_logic": 0.0, "lora_kz_native": 0.0, "lora_psyche": 0.25, "lora_anime_rp": 0.30}

    # 3. Русский логический/фактический/справочный вопрос -> lora_ru_logic: 0.65 (остальные 0.0)
    w_ru_logic = llama_engine.select_lora_weights("Объясни пошагово, что такое энтропия в физике?")
    assert w_ru_logic == {"lora_ru_logic": 0.65, "lora_kz_native": 0.0, "lora_psyche": 0.0, "lora_anime_rp": 0.0}

    # 4. Русский эмоциональный и ролевой диалог (ru_logic строго 0.0!)
    w_ru_emo = llama_engine.select_lora_weights("Что у тебя на душе и почему тебе так больно от прошлого?")
    assert w_ru_emo == {"lora_ru_logic": 0.0, "lora_kz_native": 0.0, "lora_psyche": 0.35, "lora_anime_rp": 0.15}

    w_ru_rp = llama_engine.select_lora_weights("Я достаю свой меч! Покажи свою силу, капитан!")
    assert w_ru_rp == {"lora_ru_logic": 0.0, "lora_kz_native": 0.0, "lora_psyche": 0.25, "lora_anime_rp": 0.25}

    # Проверка обученного ML-роутера (артефакт загружен, метаданные и задержка < 5 ms)
    ml_router = router_model.get_default_router()
    assert ml_router.is_loaded, "Артефакт artifacts/lora_router.pkl должен быть загружен"
    r_kz = llama_engine.route_lora_request("Сәлем! Қалың қалай, досым?")
    r_en = llama_engine.route_lora_request("Draw your blade, stranger!")
    r_logic = llama_engine.route_lora_request("Объясни пошагово, как работает алгоритм бинарного поиска?")
    r_emo = llama_engine.route_lora_request("Мне так одиноко и страшно, что я снова подведу близких.")
    r_act = llama_engine.route_lora_request("Бросай плащ, стража уже обыскивает нижний квартал!")
    assert r_kz["source"] == "ml_router" and r_kz["intent"] == "kz_native"
    assert r_en["source"] == "ml_router" and r_en["intent"] == "en_acting"
    assert r_logic["source"] == "ml_router" and r_logic["intent"] == "ru_logic"
    assert r_emo["source"] == "ml_router" and r_emo["intent"] == "ru_emotional"
    assert r_act["source"] == "ml_router" and r_act["intent"] == "ru_acting"
    assert 0.0 <= r_kz["confidence"] <= 1.0

    t0 = time.perf_counter()
    for _ in range(50):
        ml_router.route("Ответь мне прямо: кто открыл северные ворота крепости?")
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert avg_ms < 5.0, f"ML-роутер слишком медленный: {avg_ms:.3f} ms"

    # Проверка, что на русских репликах KZ-напоминание не вставляется (KV-Cache не нарушается)
    assert llama_engine.inject_kz_reminder_if_needed(sample_msgs, w_ru_rp) == sample_msgs

    # 5. Ручной выбор и базовая модель
    w_manual = llama_engine.select_lora_weights("Привет", mode="lora_psyche")
    assert w_manual["lora_psyche"] == 1.0 and sum(w_manual.values()) == 1.0

    w_base = llama_engine.select_lora_weights("Привет", mode="base")
    assert all(v == 0.0 for v in w_base.values())

    # 6. Приоритет Gemini API, таймаут 35с и блэклист 404
    assert sleep_agent.GEMINI_MODEL_CANDIDATES[0] == "gemini-flash-latest"
    assert sleep_agent.GEMINI_HTTP_TIMEOUT == 35
    assert isinstance(sleep_agent._BLACKLISTED_404_MODELS, set)
    print("[PASS] 2. Multi-LoRA (KZ/EN/RU-логика/RU-РП без ru_logic) + KZ-напоминание + Gemini API")


def test_sqlite_memory_fts5_and_sleep_dpo() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_tulga.db"
        dpo_path = Path(tmpdir) / "test_dpo.jsonl"

        memory_db.init_db(db_path)
        chat = memory_db.create_chat(
            title="Тест с Зуко",
            character_name="Лорд Зуко",
            universe="Аватар",
            system_prompt="Ты — Лорд Огня Зуко.",
            db_path=db_path,
        )
        cid = chat["id"]

        # Добавляем 12 сообщений (чтобы проверить окно 8 реплик и срабатывание рефлексии на >= 10)
        msg_ids = []
        sample_turns = [
            ("user", "Кто оставил этот шрам на твоем лице?"),
            ("assistant", "Отец на Агни Кай. Но теперь я сам выбираю свою честь."),
            ("user", "Помнишь чайную «Жасминовый дракон» в Ба Синг Се?"),
            ("assistant", "Да, дядя Айро заваривал там лучший жасминовый чай."),
            ("user", "Ты боишься молнии Азулы?"),
            ("assistant", "Дядя Айро научил меня перенаправлять молнию."),
            ("user", "А что с драконами Раном и Шо?"),
            ("assistant", "Они показали мне истинную природу огня — это жизнь."),
            ("user", "Какой приказ ты дашь страже дворца?"),
            ("assistant", "Усилить охрану и уважать каждого гражданина."),
            ("user", "Ну да, прям самый мудрый правитель в истории, ха-ха))"),
            ("assistant", "Ирония тут неуместна, я отвечаю делами, а не словами."),
        ]
        for role, content in sample_turns:
            mid = memory_db.add_message(cid, role, content, db_path=db_path)
            msg_ids.append(mid)

        # Создаем 2 старых эпизода (вне окна 8 последних реплик: id=1..2 и id=3..4)
        # и 1 свежий эпизод прямо внутри последних 8 сообщений (id=11..12), чтобы проверить его исключение
        memory_db.add_episode(
            chat_id=cid,
            summary="Зуко рассказал о дуэли Агни Кай и глубоком шраме от отца Озая.",
            importance=9,
            start_msg_id=msg_ids[0],
            end_msg_id=msg_ids[1],
            keywords="шрам, отец, Озай, Агни Кай, честь",
            db_path=db_path,
        )
        memory_db.add_episode(
            chat_id=cid,
            summary="В чайной «Жасминовый дракон» дядя Айро заваривал жасминовый чай.",
            importance=5,
            start_msg_id=msg_ids[2],
            end_msg_id=msg_ids[3],
            keywords="чайная, Жасминовый дракон, Айро, чай",
            db_path=db_path,
        )
        memory_db.add_episode(
            chat_id=cid,
            summary="Недавнее обсуждение шрама и иронии внутри текущего окна.",
            importance=10,
            start_msg_id=msg_ids[10],
            end_msg_id=msg_ids[11],
            keywords="шрам, ирония, текущий ход",
            db_path=db_path,
        )

        # Проверка трехфакторного поиска: свежий эпизод внутри окна 8 реплик должен быть исключен
        eps = memory_db.retrieve_episodic_memory(cid, "шрам отца Агни Кай", top_k=3, exclude_recent_window=8, db_path=db_path)
        assert len(eps) == 2
        assert all(ep["end_msg_id"] < msg_ids[4] for ep in eps)
        top_ep = eps[0]
        assert "дуэли Агни Кай" in top_ep["summary"]
        expected_score = round(0.25 * top_ep["recency"] + 0.35 * (top_ep["importance"] / 10.0) + 0.40 * top_ep["relevance"], 4)
        assert abs(top_ep["score"] - expected_score) < 1e-4
        assert len(top_ep["context_messages"]) >= 3  # start(1)..end(2)+2 => id 1..4

        # Проверка чистого KV-Cache префикса на новом чате (без старых эпизодов, рефлексий и сарказма)
        clean_chat = memory_db.create_chat(
            title="Джейн чистый чат",
            character_name="Патрик Джейн",
            system_prompt="Ты — Патрик Джейн, харизматичный менталист.",
            db_path=db_path,
        )
        memory_db.add_message(clean_chat["id"], "user", "Привет, Патрик!", db_path=db_path)
        memory_db.add_message(clean_chat["id"], "assistant", "Привет. Что привело тебя ко мне?", db_path=db_path)
        memory_db.add_message(clean_chat["id"], "user", "What would happen if we start?", db_path=db_path)
        clean_ctx, clean_eps = memory_db.assemble_chat_context(clean_chat["id"], "What would happen if we start?", db_path=db_path)
        assert not clean_eps
        assert len(clean_ctx) == 4  # Строго [system, user_1, asst_1, user_2] — никаких лишних вставок!
        assert clean_ctx[-1] == {"role": "user", "content": "What would happen if we start?"}

        # Проверка фильтрации EN/RU стоп-слов и коротких вопросов в локальном фолбэке
        heur = sleep_agent._heuristic_sleep_analysis(
            [{"role": "user", "content": "What would happen if we were to start here?"}],
            dict(memory_db.DEFAULT_MOOD_STATE),
            False,
        )
        assert heur["episode"] is None
        assert heur["mood_update"]["subtext_note"] == ""

        # Проверка сборки контекста со старыми эпизодами: messages[0] статичен,
        # старые эпизоды идут отдельным system-сообщением ПЕРЕД последним user, user-текст чистый!
        ctx_msgs_1, _ = memory_db.assemble_chat_context(cid, "Как насчет чая?", window_size=8, db_path=db_path)
        ctx_msgs_2, _ = memory_db.assemble_chat_context(cid, "А где сейчас Азула?", window_size=8, db_path=db_path)
        assert ctx_msgs_1[0]["role"] == "system"
        assert ctx_msgs_1[0]["content"] == ctx_msgs_2[0]["content"]  # Строго статичен!
        assert "Доверие" not in ctx_msgs_1[0]["content"] and "нейтральный" not in ctx_msgs_1[0]["content"]

        # Динамический блок добавлен отдельным system-сообщением прямо перед последним user-сообщением
        assert ctx_msgs_1[-2]["role"] == "system"
        assert "Внутренние воспоминания" in ctx_msgs_1[-2]["content"]
        assert "48/100" not in ctx_msgs_1[-2]["content"] and "доверие=" not in ctx_msgs_1[-2]["content"]
        assert ctx_msgs_1[-1] == {"role": "user", "content": "Как насчет чая?"}

        non_sys = [m for m in ctx_msgs_1 if m["role"] != "system"]
        # 8 исторических + 1 текущий запрос = 9 (ни одна реплика user не искажена)
        assert len(non_sys) == 9
        assert non_sys[-1]["content"] == "Как насчет чая?"

        # Проверка Sleep-Time агента в оффлайн-режиме (сарказм + рефлексия >=10 сообщений, без слова "Игрок:")
        sleep_res = sleep_agent.run_sleep_time_cycle(cid, api_key="", db_path=db_path)
        assert sleep_res["status"] == "ok"
        assert sleep_res["mood_state"]["sarcasm_detected"] is True
        assert len(sleep_res["reflection_ids"]) >= 1
        mem_after = memory_db.get_chat_memory(cid, db_path=db_path)
        for ep_item in mem_after["episodes"]:
            assert "Игрок:" not in ep_item["summary"] and "Персонаж ответил:" not in ep_item["summary"]

        # Повторный запуск на том же количестве сообщений не должен дублировать рефлексию
        sleep_res_2 = sleep_agent.run_sleep_time_cycle(cid, api_key="", db_path=db_path)
        assert len(sleep_res_2["reflection_ids"]) == 0

        # Проверка DPO-фидбэка: запись в jsonl + персистентность в SQLite dpo_feedback + применение эталона
        dpo_prompt_preview = sleep_agent.build_dpo_teacher_prompt(
            sys_prompt="Ты — Лорд Зуко.",
            prompt_text="Сәлем, Зуко!",
            rejected_text="Привет *улыбается*",
            feedback_clean="Нужен чистый казахский",
        )
        assert sleep_agent.DPO_MAX_TOKENS == 1400
        assert "*звездочках*" in dpo_prompt_preview and "*іс-әрекеттер*" in dpo_prompt_preview

        dpo_res = sleep_agent.generate_dpo_correction(
            chat_id=cid,
            msg_id=msg_ids[-1],
            user_feedback="Нужно больше теплоты в стиле дяди Айро",
            api_key="",
            rating="down",
            db_path=db_path,
            dpo_path=dpo_path,
        )
        assert dpo_res["saved_dpo"] is True and dpo_res["total_dpo_pairs"] == 1
        assert dpo_res["message_id"] == msg_ids[-1] and dpo_res["applied_to_chat"] is False
        dpo_lines = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert dpo_lines[0]["rejected"] == sample_turns[-1][1]
        assert dpo_lines[0]["character"] == "Лорд Зуко"

        # Проверка LEFT JOIN dpo_feedback через get_chat_messages (и обновление без дубликатов)
        msgs_with_dpo = memory_db.get_chat_messages(cid, db_path=db_path)
        last_msg_dpo = msgs_with_dpo[-1]["dpo_feedback"]
        assert last_msg_dpo is not None
        assert last_msg_dpo["rating"] == "down"
        assert last_msg_dpo["chosen_text"] == dpo_res["chosen"]
        assert last_msg_dpo["applied_to_chat"] is False

        # Повторный вызов save_dpo_feedback на тот же message_id обновляет запись (ON CONFLICT), не создавая дубликат
        updated_fb = memory_db.save_dpo_feedback(
            chat_id=cid,
            message_id=msg_ids[-1],
            rating="down",
            hint="Уточненная подсказка",
            rejected_text="Другой текст не должен затереть исходный rejected",
            chosen_text="*спокойно кивает* Пойдем, дядя Айро как раз заварил жасминовый чай.",
            db_path=db_path,
        )
        assert updated_fb["rejected_text"] == sample_turns[-1][1]  # Исходная ошибка сохранена!

        # Применение эталона в историю чата: обновляет messages.content и applied_to_chat=1, НЕ затирая rejected_text
        applied = memory_db.apply_chosen_to_message(cid, msg_ids[-1], db_path=db_path)
        assert applied is not None and applied["applied_to_chat"] is True
        assert applied["new_content"] == "*спокойно кивает* Пойдем, дядя Айро как раз заварил жасминовый чай."

        msgs_after_apply = memory_db.get_chat_messages(cid, db_path=db_path)
        assert msgs_after_apply[-1]["content"] == applied["new_content"]
        assert msgs_after_apply[-1]["dpo_feedback"]["applied_to_chat"] is True
        with memory_db._connect(db_path) as conn:
            row_fb = conn.execute("SELECT rejected_text, applied_to_chat FROM dpo_feedback WHERE message_id = ?", (msg_ids[-1],)).fetchone()
            assert row_fb["rejected_text"] == sample_turns[-1][1]
            assert int(row_fb["applied_to_chat"]) == 1

        # Проверка clone_chat и delete_chat (включая очистку FTS5)
        cloned = memory_db.clone_chat(cid, db_path=db_path)
        assert cloned is not None and "(ветка)" in cloned["title"]
        assert len(cloned["messages"]) == len(sample_turns)
        assert memory_db.delete_chat(cid, db_path=db_path) is True
        assert memory_db.get_chat(cid, db_path=db_path) is None
        assert memory_db.get_chat(cloned["id"], db_path=db_path) is not None

    print("[PASS] 3. SQLite + FTS5 + трехфакторная память + Sleep-Time + DPO + клон/удаление")


def test_engine_caps_and_fastapi_routes() -> None:
    hot = llama_engine.supports_hot_lora_swap()
    assert isinstance(hot, bool)

    route_paths = {getattr(r, "path", "") for r in app.routes}
    expected_routes = {
        "/api/chats",
        "/api/chats/{chat_id}",
        "/api/chats/{chat_id}/clone",
        "/api/chats/{chat_id}/memory",
        "/api/chats/{chat_id}/messages/{message_id}/apply_chosen",
        "/api/feedback/dpo",
        "/api/generate",
        "/api/profile_persona",
    }
    missing = expected_routes - route_paths
    assert not missing, f"Отсутствуют маршруты в app.py: {missing}"
    print("[PASS] 4. llama-server hot-swap={}, все REST-маршруты FastAPI зарегистрированы".format(hot))


def test_gated_retrieval_and_hybrid_rrf() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_hybrid_rrf.db"
        memory_db.init_db(db_path)

        chat = memory_db.create_chat(
            title="Тест гибридной памяти",
            character_name="Зуко",
            system_prompt="Ты — принц Зуко.",
            db_path=db_path,
        )
        cid = chat["id"]

        # 1. На свежем чате (до 8 сообщений, без архивных эпизодов) Gated Retrieval = False
        m1 = memory_db.add_message(cid, "user", "Менің қылышымның есімі — Қайрат.", db_path=db_path)
        m2 = memory_db.add_message(cid, "assistant", "Жақсы, есте сақтадым.", db_path=db_path)
        assert memory_db.has_archived_episodes(cid, exclude_recent_window=8, db_path=db_path) is False

        # Эпизод внутри окна 8 сообщений -> все еще False
        fresh_ep_id = memory_db.save_episode(
            chat_id=cid,
            summary="Болат қылыштың есімі Қайрат.",
            importance=7,
            start_msg_id=m1,
            end_msg_id=m2,
            keywords="қылыш, Қайрат",
            embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            embedding_model="unit_test_vec",
            db_path=db_path,
        )
        assert fresh_ep_id > 0
        assert memory_db.has_archived_episodes(cid, exclude_recent_window=8, db_path=db_path) is False

        # Добавляем еще 10 сообщений + более свежий отвлекающий архивный эпизод с ортогональным вектором
        m3 = memory_db.add_message(cid, "user", "Отряд разбил лагерь у реки.", db_path=db_path)
        m4 = memory_db.add_message(cid, "assistant", "Хорошо, дежурю первым.", db_path=db_path)
        distractor_ep_id = memory_db.save_episode(
            chat_id=cid,
            summary="Отряд разбил лагерь у северной реки и развел костер.",
            importance=9,
            start_msg_id=m3,
            end_msg_id=m4,
            keywords="лагерь, река, костер",
            embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            embedding_model="unit_test_vec",
            db_path=db_path,
        )
        assert distractor_ep_id > 0

        for idx in range(10):
            memory_db.add_message(cid, "user", f"Фоновая реплика {idx}", db_path=db_path)
            memory_db.add_message(cid, "assistant", f"Фоновый ответ {idx}", db_path=db_path)

        # Теперь старые эпизоды ушли за пределы окна 8 -> Gated Retrieval = True
        assert memory_db.has_archived_episodes(cid, exclude_recent_window=8, db_path=db_path) is True

        # 2. Запрос с НУЛЕВЫМ лексическим совпадением FTS5:
        #    без вектора выигрывает более свежий и важный дистрактор;
        #    с вектором Hybrid RRF поднимает целевой эпизод на 1-е место!
        zero_lex_query = "Какое название носит стальной клинок?"
        bm25_only = memory_db.retrieve_episodic_memory(
            cid, zero_lex_query, top_k=2, exclude_recent_window=8, query_embedding=None, db_path=db_path
        )
        assert bm25_only[0]["id"] == distractor_ep_id
        assert bm25_only[0]["bm25_rank"] is None

        hybrid_res = memory_db.retrieve_episodic_memory(
            cid,
            zero_lex_query,
            top_k=2,
            exclude_recent_window=8,
            query_embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            query_embedding_model="unit_test_vec",
            db_path=db_path,
        )
        assert hybrid_res[0]["id"] == fresh_ep_id
        assert hybrid_res[0]["bm25_rank"] is None
        assert hybrid_res[0]["vec_rank"] == 1
        assert hybrid_res[0]["vec_sim"] >= 0.99
        assert hybrid_res[0]["rrf_score"] > 0.45

        # 3. Проверка детерминированности офлайн-эмбеддинга и encode/decode round-trip
        v1, m_name = embeddings.embed_text("Менің қылышымның есімі — Қайрат", api_key="")
        v2, _ = embeddings.embed_text("Как называется мой стальной меч?", api_key="")
        assert m_name == embeddings.LOCAL_MODEL_NAME
        assert v1.shape == (embeddings.LOCAL_EMBED_DIM,) and v1.dtype == np.float32
        assert float(np.dot(v1, v2)) > 0.25  # Кросс-язычное сходство KZ <-> RU
        rt = memory_db.decode_vector(memory_db.encode_vector(v1), dim=embeddings.LOCAL_EMBED_DIM)
        assert rt is not None and np.allclose(v1, rt, atol=1e-6)

    print("[PASS] 5. Gated Retrieval + Hybrid RRF (BM25 + Dense Vector) + Cross-Lingual Embeddings")


def test_dual_tier_3b_engine_and_routing() -> None:
    # 1. Авто-переключение тира 1.5b <-> 3b в зависимости от наличия 3B GGUF
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        assert llama_engine.resolve_model_tier("auto", project_root=tmp_root) == "1.5b"
        assert llama_engine.resolve_model_tier("3b", project_root=tmp_root) == "1.5b"

        fake_3b = tmp_root / llama_engine.MODEL_TIER_FILES["3b"]
        fake_3b.parent.mkdir(parents=True, exist_ok=True)
        fake_3b.write_bytes(b"GGUF")
        assert llama_engine.resolve_model_tier("auto", project_root=tmp_root) == "3b"
        assert llama_engine.resolve_model_tier("1.5b", project_root=tmp_root) == "1.5b"

    # 2. Проверка CLI-команды 3B с q8_0 KV-Cache и Flash Attention
    eng = llama_engine.LlamaMultiLoraEngine()
    cmd_3b = eng.build_server_command("3b")
    assert llama_engine.MODEL_TIER_FILES["3b"] in cmd_3b
    caps = llama_engine.detect_server_capabilities()
    if caps["kv_cache_quant"]:
        assert "--cache-type-k" in cmd_3b and "--cache-type-v" in cmd_3b
        assert cmd_3b[cmd_3b.index("--cache-type-k") + 1] == "q8_0"
        assert cmd_3b[cmd_3b.index("--cache-type-v") + 1] == "q8_0"
    if caps["flash_attn"]:
        assert ("--flash-attn" in cmd_3b) or ("-fa" in cmd_3b)

    # 3. Адаптация весов ML-роутера под 3B-адаптеры и под чистую базу 3B
    adapters_3b = ["lora_ru_acting_3b", "lora_kz_acting_3b"]
    r_kz = llama_engine.route_lora_request(
        "Зуко, менімен жекпе-жекке шығасың ба?", model_tier="3b", active_adapter_names=adapters_3b
    )
    r_act = llama_engine.route_lora_request(
        "Я достаю свой меч! Покажи свою силу, капитан!", model_tier="3b", active_adapter_names=adapters_3b
    )
    r_emo = llama_engine.route_lora_request(
        "Что у тебя на душе и почему тебе так больно от прошлого?", model_tier="3b", active_adapter_names=adapters_3b
    )
    r_logic = llama_engine.route_lora_request(
        "Объясни пошагово, что такое энтропия в физике?", model_tier="3b", active_adapter_names=adapters_3b
    )
    r_en = llama_engine.route_lora_request(
        "Draw your blade, stranger!", model_tier="3b", active_adapter_names=adapters_3b
    )
    r_base_no_adapters = llama_engine.route_lora_request(
        "Привет, как дела?", model_tier="3b", active_adapter_names=[]
    )

    exp_kz = llama_engine.TIER_3B_OPTIMAL_SCALES["lora_kz_acting_3b"]
    exp_ru = llama_engine.TIER_3B_OPTIMAL_SCALES["lora_ru_acting_3b"]
    assert r_kz["weights"] == {"lora_ru_acting_3b": 0.0, "lora_kz_acting_3b": exp_kz}
    assert r_act["weights"] == {"lora_ru_acting_3b": exp_ru, "lora_kz_acting_3b": 0.0}
    assert r_emo["weights"] == {"lora_ru_acting_3b": exp_ru, "lora_kz_acting_3b": 0.0}
    assert r_logic["weights"] == {"lora_ru_acting_3b": 0.0, "lora_kz_acting_3b": 0.0}
    assert r_en["weights"] == {"lora_ru_acting_3b": 0.0, "lora_kz_acting_3b": 0.0}
    assert r_base_no_adapters["weights"] == {}

    # Сэмплинг и KZ-напоминание должны распознавать lora_kz_acting_3b
    assert llama_engine.get_sampling_params(r_kz["weights"])["temperature"] == 0.35
    sample_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Сәлем!"}]
    assert len(llama_engine.inject_kz_reminder_if_needed(sample_msgs, r_kz["weights"])) == 3

    print("[PASS] 6. Dual-Tier 1.5B/3B + q8_0 KV-Cache/Flash-Attn CLI + 3B Adapter Weight Mapping")


if __name__ == "__main__":
    test_key_sanitization()
    test_lora_router()
    test_sqlite_memory_fts5_and_sleep_dpo()
    test_engine_caps_and_fastapi_routes()
    test_gated_retrieval_and_hybrid_rrf()
    test_dual_tier_3b_engine_and_routing()
    print("\nALL STAGE 3A + SPRINT 2 + SPRINT 3 TESTS PASSED!")

