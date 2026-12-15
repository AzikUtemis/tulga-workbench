# Tulga AI Workbench

**Low-VRAM Dual-Tier Multi-LoRA Roleplay & Cognitive Memory System (`Qwen2.5-1.5B / 3B`, `q8_0` KV-Cache, Hybrid RRF Memory & On-Policy DPO on 4 GB VRAM)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE_Streaming-009688?logo=fastapi&logoColor=white)](#)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-CUDA_12.4_Hot--Swap-FF6F00)](#)
[![QLoRA](https://img.shields.io/badge/QLoRA-4--bit_NF4-7C3AED)](#)
[![DPO](https://img.shields.io/badge/Alignment-On--Policy_DPO-10B981)](#)
[![Memory](https://img.shields.io/badge/SQLite-FTS5_BM25_%2B_Dense_RRF-0EA5E9?logo=sqlite&logoColor=white)](#)
[![Hardware](https://img.shields.io/badge/GPU_Target-RTX_3050_4GB_VRAM-76B900?logo=nvidia&logoColor=white)](#)

🌐 **Тіл / Язык / Language:** [**🇰🇿 Қазақша**](#-қазақша) · [**🇷🇺 Русский**](#-русский) · [**🇬🇧 English**](#-english)

---

![Pareto Frontier: Quality vs Speed vs VRAM](reports/pareto_quality_speed_vram.png)

---

## 🇰🇿 Қазақша

### Жоба туралы
**Tulga AI Workbench** — тек **4 ГБ бейнежады (NVIDIA RTX 3050 Laptop, 8 ГБ RAM)** бар қарапайым ноутбукта қазақ, орыс және ағылшын тілдерінде тірі кейіпкерлік рөлдік диалогтарды (Roleplay) жүргізуге арналған толыққанды жергілікті (local-first) LLM инжиниринг жүйесі. Жоба C++ `llama.cpp` серверіндегі ыстықтай ауысатын **Dual-Tier Multi-LoRA** адаптерлерін, **үш факторлы кросс-тілдік гибридті жадты (FTS5 BM25 + Dense Vector RRF)**, фондық **Sleep-Time рефлексия агентін** және **Teacher-Student QLoRA SFT + On-Policy DPO** оқыту конвейерін біріктіреді.

### Негізгі архитектура
1. **Dual-Tier Multi-LoRA (`1.5B` және `3B` — 4 ГБ VRAM шегінде):**
   - `llama-server` (`-ngl 99`, `--lora-init-without-apply` + `POST /lora-adapters`) процесті қайта қоспай-ақ адаптер салмақтарын $W = W_0 + \sum_i \lambda_i \Delta W_i$ формуласымен динамикалық түрде ауыстырады.
   - **`Qwen2.5-3B-Instruct (Q4_K_M)`** моделі 8-биттік KV-кэш кванттауы (`--cache-type-k q8_0 --cache-type-v q8_0`) және `--flash-attn on` арқылы небәрі **`2.14 GB` (`2195 MiB`)** пиктік VRAM тұтынады және **`53.4 tok/s`** жылдамдық береді.
   - **Оқытылған CPU ML-роутері (`artifacts/lora_router.pkl`):** `FeatureUnion(char_wb 2..5 + word 1..2 TF-IDF)` + `Multinomial LogisticRegression` (`0 MB VRAM`, кідірісі `p50 = 0.126 ms`, `p99 = 0.244 ms`, holdout дәлдігі **`94.0%`**, `Macro-F1 = 0.9400`).
2. **Кросс-тілдік гибридті жад және Sleep-Time Compute:**
   - Статикалық жүйелік префикс (`messages[0]`) KV-Cache-ті 100% сақтайды (2+ жүрісте `TTFT` `411 ms`-тен **`39–50 ms`**-ке дейін түседі).
   - **Gated Retrieval + Hybrid RRF ($k=60$):** SQLite `FTS5 BM25` лексикалық іздеуі мен тығыз векторлық іздеуді біріктіріп, $\text{Score} = 0.25 \cdot \text{Recency} + 0.35 \cdot \frac{\text{Importance}}{10} + 0.40 \cdot \text{RRF}_{\text{norm}}$ формуласымен ескі эпизодтарды табады. 50 жүрістік `RU↔KZ` Needle-in-a-Haystack тестінде `Recall@3` көрсеткіші `0%` (Sliding Window) және `50%` (BM25 Only) деңгейінен **`90%`**-ға (`80%` кросс-тілдік `RU↔KZ`) көтерілді.
   - **Sleep-Time агенті** жауап берілгеннен кейін фонда (`0 ms` TTFT қоспай) эпизодтарды, сарказм/сенім күйін (`mood_state`) және рефлексияларды жаңартады, ал **Human-in-the-Loop DPO** модулі қате жауапты SQLite-та сақтай отырып, эталонды чат тарихына бір батырмамен енгізеді (`apply_chosen_to_message` — контекстің улануынан қорғау).

### 4 буынның салыстырмалы нәтижелері (Debiased Pairwise Judge)
Тәуелсіз төреші: **`openai/gpt-oss-20b`**, **Position-Swap Debiasing** стандарты (MT-Bench әдістемесі: әрбір жұп `(A, B)` және `(B, A)` ретімен екі рет бағаланады; тек екі ретте де сәйкес келген жеңіс есептеледі).

| Жүйе буыны | Peak VRAM | Speed (`tok/s`) | Avg TTFT (`ms`) | Action Rate | Win-Rate vs `1.5B Base` | W–L–T (`n`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.5B Base` | `1.12 GB (1147 MiB)` | `111.0` | `62.9` | `42.9%` | `50.0%` (база) | — |
| `1.5B Multi-LoRA (Stage 1)` | `1.29 GB (1319 MiB)` | `78.1` | `126.2` | `42.9%` | **`63.6%`** | `3W–0L–8T` (`n=11`) |
| `3B Base (q8_0 KV + FA)` | `2.01 GB (2055 MiB)` | `67.7` | `104.2` | `78.6%` | **`63.6%`** | `4W–1L–6T` (`n=11`) |
| **`3B Tulga Best (Stage 3)`** | **`2.14 GB (2195 MiB)`** | **`53.4`** | **`173.7`** | **`100.0%`** | **`75.0%`** | **`6W–0L–6T` (`n=12`)** |

- **Тікелей дуэль (`3B Tulga Best` vs `3B Base`):** **`62.5%` Win-Rate** (`3W–0L–9T`, **0 жеңіліс**, позициялық тұрақтылық **`75.0%`**).
- *Әдістемелік ескерту:* бағалау 4 домен бойынша теңгерімделген `n=11..12` күрделі промпт жиынтығында (`4 RU acting + 4 KZ acting + 2 RU logic + 2 EN acting`, әр жұпқа 22–24 екі жақты сұраныс) жүргізілді.

### Инженерлік шешімдер және теріс нәтижелер (Engineering Trade-offs & Negative Results)
- **Шағын ресурсты қазақ тіліндегі DPO Likelihood Displacement құбылысы:** ~50 жұпта (`lr=5e-5, beta=0.1`) орыс тіліндегі On-Policy DPO сәтті өтті (`loss: 0.537 -> 0.019`, токен дәлдігі `51.8% -> 55.1%`). Алайда қазақ тіліндегі DPO 8-қадамда `loss -> 1e-6` дейін қанығып, `rewards/margins` мәнін `18.81`-ге жеткізу үшін `rejected` (`-15.69`) қана емес, **`chosen` ықтималдығын да төмендетіп жіберді (`rewards/chosen: +0.08 -> -2.65`)**. Соның салдарынан токен дәлдігі **`-6.4%`**-ға (`47.3% -> 40.9%`) құлап, жалғамалы қазақ морфологиясы бұзылды.
- **Ablation арқылы табылған эмпирикалық шешім:** 36 конфигурациялық сынақтан кейін гибридті комбинация таңдалды: **`RU DPO @ scale 0.30` + `KZ SFT @ scale 0.35`**, ал `ru_logic` пен `en_acting` сұраныстары таза `3B Base` (`scale = 0.0`) моделіне бағытталды. Бұл латын сөздерінің араласуын жойып, `100%` актерлік `*іс-әрекеттерді*` қамтамасыз етті.

---

## 🇷🇺 Русский

### О проекте
**Tulga AI Workbench** — исследовательский и прикладной фреймворк локального ролевого ИИ, спроектированный под жесткий бюджет **4 ГБ VRAM (NVIDIA RTX 3050 Laptop, CUDA 12.4, 8 ГБ RAM)**. Система объединяет C++ движок `llama.cpp` с горячим переключением весов **Dual-Tier Multi-LoRA (`1.5B` / `3B`)**, обученный микро-роутер интентов (`0 МБ VRAM`), **кросс-язычную гибридную эпизодическую память (`SQLite FTS5 BM25 + Dense Vector RRF`)**, фонового **Sleep-Time агента** и полный цикл дообучения **QLoRA SFT + True On-Policy DPO**.

### Архитектура системы
1. **Dual-Tier Multi-LoRA (`1.5B` + `3B` с `q8_0` KV-Cache и Flash Attention):**
   - Единый процесс `llama-server.exe` загружает базовую GGUF-модель (`Q4_K_M`) и переключает веса LoRA-адаптеров на лету через `--lora-init-without-apply` + `POST /lora-adapters` ($W = W_0 + \sum_i \lambda_i \Delta W_i$) без перезапуска сервера и без лишнего сброса KV-Cache при сохранении языка реплик.
   - Для тира **`3B` (`Qwen2.5-3B-Instruct`)** квантизация KV-кэша `--cache-type-k q8_0 --cache-type-v q8_0` и `--flash-attn on` удерживают пиковое потребление видеопамяти на уровне **`2.14 GB` (`2195 MiB` из `4096 MiB`)** при скорости **`53.4 tok/s`** (`~67 tok/s` на логических и EN-запросах без LoRA-оверхеда).
   - **Обученный ML-роутер (`router_model.py`):** ансамбль символьных и словесных TF-IDF n-грамм (`char_wb 2..5` + `word 1..2`) с мультиклассовой логистической регрессией (`L-BFGS`, 5 классов: `kz_native`, `ru_acting`, `ru_emotional`, `ru_logic`, `en_acting`). Точность на стратифицированном отложенном тесте — **`94.0%`** (`Macro-F1 = 0.9400`), задержка на CPU — **`p50 = 0.126 ms`** (`p99 = 0.244 ms`), расход VRAM — **`0 MB`**.
2. **Трёхфакторная гибридная память и Sleep-Time Consolidation:**
   - **Сохранение префиксного KV-Cache:** `messages[0]` (Few-Shot досье + базовые правила роли) строго статичен на протяжении всего чата; динамические воспоминания инжектируются отдельным коротким `system`-блоком непосредственно перед последней репликой пользователя только при наличии релевантных фактов (**Gated Retrieval** — `0 ms` накладных расходов на коротких диалогах).
   - **Hybrid RRF ($k=60$):** объединяет ранги `SQLite FTS5 BM25` и косинусного векторного поиска (`gemini-embedding-001` онлайн / детерминированный `256-dim` кросс-язычный `local_char_hash` офлайн) в трёхфакторную формулу:
     $$\text{Score}(e) = 0.25 \cdot \text{Recency}(e) + 0.35 \cdot \frac{\text{Importance}(e)}{10} + 0.40 \cdot \text{RRF}_{\text{norm}}(e)$$
   - **Фоновый Sleep-Time агент (`sleep_agent.py`):** выполняется строго асинхронно после стриминга ответа (`0 ms` к TTFT/TPS), извлекает факты от 3-го лица в `episodes`, отслеживает иронию/сарказм и доверие (`mood_state`), каждые 10 реплик формирует долгосрочные `reflections` и собирает пары для **Human-in-the-Loop DPO** с защитой истории чата от «отравления контекста» (`apply_chosen_to_message`).

### Результаты экспериментов и графики

#### 1. Эволюция 4 поколений (`reports/eval_summary.json`, судья `openai/gpt-oss-20b`)
Оценка проведена независимой reasoning-моделью **`openai/gpt-oss-20b`** с протоколом **Position-Swap Debiasing** (каждая пара ответов оценивается дважды — в порядке `(A, B)` и `(B, A)`; победа засчитывается только при инвариантности к позиции, иначе фиксируется `tie`).

| Поколение системы | Peak VRAM (`nvidia-smi`) | Speed (`tok/s`) | Avg TTFT (`ms`) | Action Rate (`*...*`) | Lang Purity | Win-Rate vs `1.5B Base` | Баланс (`n`, Consistency) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.5B Base` | `1.12 GB (1147 MiB)` | `111.0` | `62.9` | `42.9%` | `100%` | `50.0%` | Базовая линия |
| `1.5B Multi-LoRA (Stage 1)` | `1.29 GB (1319 MiB)` | `78.1` | `126.2` | `42.9%` | `100%` | **`63.6%`** | `3W–0L–8T` (`n=11`, `63.6%`) |
| `3B Base (q8_0 KV + FA)` | `2.01 GB (2055 MiB)` | `67.7` | `104.2` | `78.6%` | `100%` | **`63.6%`** | `4W–1L–6T` (`n=11`, `72.7%`) |
| **`3B Tulga Best (Stage 3)`** | **`2.14 GB (2195 MiB)`** | **`53.4`** | **`173.7`** | **`100.0%`** | **`100%`** | **`75.0%`** | **`6W–0L–6T` (`n=12`, `66.7%`)** |

- **Очная дуэль `3B Tulga Best` vs `3B Base`:** **`62.5%` Win-Rate** (`3W–0L–9T`, **ни одного поражения**, согласованность судьи при перестановке позиций — **`75.0%`**).
- *Примечание о выборке:* парное судейство выполнено на сбалансированном подмножестве `n=11..12` многодоменных промптов (`4 RU acting + 4 KZ acting + 2 RU logic + 2 EN acting`), локальные замеры скорости/VRAM/эвристик — на полном наборе из 16 промптов (64 генерации).

#### 2. Кривые обучения QLoRA SFT + On-Policy DPO (`Qwen2.5-3B-Instruct`)
![Stage 3 SFT and DPO Training Curves](reports/stage3_3b_training_curves.png)

#### 3. 50-ходовый кросс-язычный бенчмарк памяти (Needle-in-a-Haystack `RU↔KZ`)
![50-Turn Cross-Lingual Memory Benchmark](reports/memory_niah_chart.png)

| Стратегия памяти (100 сообщений / 20 архивных эпизодов) | Recall@1 | Recall@3 | MRR | Monolingual R@3 | Cross-Lingual `RU↔KZ` R@3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Sliding Window (8 msgs)` | `0.00` | `0.00` | `0.0000` | `0.00` | `0.00` |
| `FTS5 BM25 Only` | `0.20` | `0.50` | `0.3500` | `0.80` | `0.20` |
| **`Hybrid RRF (Offline local_char_hash, 0 MB VRAM)`** | **`0.90`** | **`0.90`** | **`0.9000`** | **`1.00`** | **`0.80`** |
| **`Hybrid RRF (Gemini gemini-embedding-001)`** | **`0.80`** | **`0.90`** | **`0.8500`** | **`1.00`** | **`0.80`** |

#### 4. Инженерный бенчмарк 12 методов ускорения инференса (Этап 2, RTX 3050 4GB)
![Stage 2 Inference Acceleration Benchmark](reports/benchmark_charts.png)

Переход с `PyTorch FP16 + синхронный валидатор` (`10.31 tok/s`, `TTFT 981.6 ms`, `3.64 GB VRAM`) на `llama.cpp Q4_K_M + Prefix KV-Cache + сжатое Few-Shot досье` ускорил генерацию **в 8.5–10.7×** (`87–110 tok/s` на `1.5B`), сократил теплый `TTFT` **до `39.0 ms`** (в **25×**) и освободил видеопамять для перехода на `3B`-модель.

### Engineering Trade-offs & Negative Results (Инженерные компромиссы и отрицательные результаты)
1. **DPO Likelihood Displacement на малоресурсном казахском языке:**
   - На этапе `QLoRA SFT` (assistant-only loss masking) обе языковые ветки сошлись монотонно (`RU eval_loss: 1.8615 -> 1.7941`, `KZ eval_loss: 2.1523 -> 1.9516`).
   - На этапе `On-Policy DPO` (~50 пар, `beta=0.1, lr=5e-5`) русская модель выровнялась корректно (`loss: 0.537 -> 0.019`, `rewards/chosen` стабилен около `-0.01`, `mean_token_accuracy` выросла с `51.8%` до `55.1%`).
   - Однако на казахском языке DPO к 8-му шагу ушел в насыщение (`loss -> 1e-6`), раздув `rewards/margins` до `18.81` ценой обвала лог-вероятностей **обоих** ответов: `rewards/rejected -> -15.69`, а `rewards/chosen` упал с `+0.08` до **`-2.65`**, уронив точность предсказания токенов на **`-6.4%`** (`47.3% -> 40.9%`) и разрушив агглютинативные окончания.
   - **Эмпирическое решение через Ablation (`scripts/ablation_3b_adapters.py`):** серия из 36 замеров по сетке весов показала оптимум в гибридной сборке **`RU DPO @ scale 0.30` + `KZ SFT @ scale 0.35`**, а для `ru_logic` и `en_acting` — маршрутизацию напрямую на чистую базу `3B` (`scale = 0.0`). Это полностью убрало англоязычные вкрапления (`бравado` при `scale >= 0.45`), восстановило чистую казахскую морфологию и дало `100%` соблюдение сценических `*действий*`.
2. **Конфликт Speculative Decoding с активным LoRA-адаптером (`K4`):** подключение draft-модели `0.5B` без адаптера к target-модели `1.5B + LoRA` снижает acceptance rate и роняет скорость со `108.3` до `87.1 tok/s` при лишних `+200 МБ` VRAM — поэтому для `3B Multi-LoRA` выбрано сочетание `Q4_K_M + q8_0 KV-Cache + Flash Attention` без draft-модели.
3. **Экстремальное 2-битное квантование (`Q2_K`, `K5`):** дает `121.9 tok/s` при `0.97 GB VRAM`, но вызывает тяжелую деградацию падежей и словообразования в русском и казахском языках.

---

## 🇬🇧 English

### Overview
**Tulga AI Workbench** is a local-first bilingual/trilingual (Kazakh, Russian, English) roleplay and cognitive memory LLM system engineered to run comfortably inside a strict **4 GB VRAM budget (NVIDIA RTX 3050 Laptop GPU, CUDA 12.4, 8 GB system RAM)**. It combines a hot-swappable **Dual-Tier Multi-LoRA C++ inference engine (`llama.cpp`)**, a zero-VRAM **CPU ML intent router**, **Cross-Lingual Hybrid Episodic Memory (`SQLite FTS5 BM25 + Dense Vector RRF`)**, an asynchronous **Sleep-Time Consolidation Agent**, and a complete **Teacher-Student QLoRA SFT + True On-Policy DPO** alignment pipeline.

### System Architecture
- **Dual-Tier Multi-LoRA Engine (`llama_engine.py`):**
  - Dynamically switches between `Qwen2.5-1.5B-Instruct` (`1.29 GB VRAM`, `78.1 tok/s`) and **`Qwen2.5-3B-Instruct` (`Q4_K_M` + `q8_0` KV-Cache + Flash Attention: `2.14 GB VRAM`, `53.4 tok/s`)**, hot-swapping adapter scales via `POST /lora-adapters` ($W = W_0 + \sum_i \lambda_i \Delta W_i$) while preserving prefix KV-cache (`warm TTFT = 39–50 ms`).
- **Zero-VRAM Micro-Router (`router_model.py`):**
  - `FeatureUnion` of character (`char_wb`, 2–5) and word (1–2) TF-IDF n-grams + L-BFGS Multinomial Logistic Regression across 5 classes (`kz_native`, `ru_acting`, `ru_emotional`, `ru_logic`, `en_acting`): **`94.0%` holdout accuracy** (`0.9400` Macro-F1), **`0.126 ms` p50 latency** (`0.244 ms` p99), **`0 MB` VRAM**.
- **Three-Factor Hybrid Memory & Gated Retrieval (`memory_db.py`, `embeddings.py`, `sleep_agent.py`):**
  - Fuses lexical `SQLite FTS5 BM25` ranks with dense cosine similarity ranks (`gemini-embedding-001` online or deterministic `256-dim` cross-lingual `local_char_hash` offline) via **Reciprocal Rank Fusion ($k=60$)** weighted with exponential Recency and Episode Importance.
  - On our 50-turn Cross-Lingual Needle-in-a-Haystack benchmark (`RU↔KZ`, 100 messages, 20 archived episodes), **Hybrid RRF reaches `90%` Recall@3 (`80%` cross-lingual `RU↔KZ`, `100%` monolingual)** vs `50%` (`20%` cross-lingual) for BM25-only and `0%` for an 8-message sliding window.
  - **Sleep-Time Compute** runs asynchronously post-response (`0 ms` TTFT impact) to extract third-person episodic facts, track sarcasm/trust state, synthesize periodic reflections, and manage **Human-in-the-Loop DPO** with one-click context healing (`apply_chosen_to_message`).

### 4-Generation Benchmark Summary (Independent Judge: `openai/gpt-oss-20b`)
Evaluated with **Position-Swap Debiasing** (every pair judged in both `(A, B)` and `(B, A)` orders; inconsistent verdicts resolve to `tie`):

| System Generation | Peak VRAM | Speed (`tok/s`) | Avg TTFT (`ms`) | Action Rate | Win-Rate vs `1.5B Base` | W–L–T (`n`, Consistency) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.5B Base` | `1.12 GB (1147 MiB)` | `111.0` | `62.9` | `42.9%` | `50.0%` | Baseline |
| `1.5B Multi-LoRA (Stage 1)` | `1.29 GB (1319 MiB)` | `78.1` | `126.2` | `42.9%` | **`63.6%`** | `3W–0L–8T` (`n=11`, `63.6%`) |
| `3B Base (q8_0 KV + FA)` | `2.01 GB (2055 MiB)` | `67.7` | `104.2` | `78.6%` | **`63.6%`** | `4W–1L–6T` (`n=11`, `72.7%`) |
| **`3B Tulga Best (Stage 3)`** | **`2.14 GB (2195 MiB)`** | **`53.4`** | **`173.7`** | **`100.0%`** | **`75.0%`** | **`6W–0L–6T` (`n=12`, `66.7%`)** |

- **Direct Head-to-Head (`3B Tulga Best` vs `3B Base`):** **`62.5%` Win-Rate** (`3W–0L–9T`, **0 losses**, **`75.0%`** position-swap consistency).
- *Sample-size note:* Pairwise LLM-as-a-Judge scores reflect a balanced `n=11..12` multi-domain subset (`4 RU acting + 4 KZ acting + 2 RU logic + 2 EN acting`, 22–24 position-swapped judge calls per pair); hardware telemetry and heuristic rates cover all 16 benchmark prompts (64 generations).

### Engineering Trade-offs & Negative Results
- **Catching DPO Likelihood Displacement on Low-Resource Kazakh:** While Stage A QLoRA SFT (assistant-only loss masking) converged cleanly for both Russian (`eval_loss: 1.86 -> 1.79`) and Kazakh (`eval_loss: 2.15 -> 1.95`), Stage B On-Policy DPO (~50 pairs, `beta=0.1, lr=5e-5`) exhibited asymmetric behavior. Russian DPO aligned cleanly (`token_acc: 51.8% -> 55.1%`, `rewards/chosen ≈ -0.01`), whereas Kazakh DPO saturated to `loss = 1e-6` by step 8—inflating `rewards/margins` to `18.81` by pushing **both** `rejected` (`-15.69`) and `chosen` (`rewards/chosen: +0.08 -> -2.65`) log-probabilities negative, dropping token accuracy by **`-6.4%`** (`47.3% -> 40.9%`) and degrading agglutinative Kazakh morphology.
- **Data-Driven Ablation Resolution (`scripts/ablation_3b_adapters.py`):** Across 36 controlled generations spanning Base, SFT (`0.35, 0.55`), and DPO (`0.30, 0.45, 0.70`), we selected an asymmetric production routing policy: **`RU DPO @ scale 0.30`** (eliminating Latin token leaks observed at `>= 0.45`) + **`KZ SFT @ scale 0.35`** (preserving clean Kazakh grammar while achieving `100%` stage-direction adherence), while routing `ru_logic` and `en_acting` directly to unadapted **`3B Base` (`scale = 0.0`, `~67 tok/s`)**.

---

## 🚀 Quickstart (Windows & Linux)

### 1. Clone & Setup Python Environment
```powershell
# Windows (PowerShell)
git clone https://github.com/<your-username>/tulga-workbench.git
cd tulga-workbench
python -m venv venv
.\venv\Scripts\pip install -r requirements.txt matplotlib
```

```bash
# Linux / WSL2 (Bash)
git clone https://github.com/<your-username>/tulga-workbench.git
cd tulga-workbench
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt matplotlib
```

### 2. Download `llama.cpp` Engine & GGUF Models
```powershell
# Download CUDA llama-server + Qwen2.5-1.5B GGUF baseline
python setup_stage2_engine.py

# Download Qwen2.5-3B-Instruct Q4_K_M GGUF (resumable HTTP Range downloader)
python scripts/download_3b_model.py
```
Place the Stage 3 GGUF LoRA adapters (`lora_ru_acting_3b-f16.gguf` and `lora_kz_acting_3b_sft-f16.gguf`, trained via `notebooks/Tulga_Stage3_3B_SFT_DPO.ipynb` or downloaded from Hugging Face Hub) into `checkpoints/stage3_3b/adapters_gguf/`.

### 3. Run Unit Tests & Launch Workbench UI
```powershell
# Run fast CPU unit-test suite (SQLite FTS5, Hybrid RRF, ML Router, Dual-Tier 1.5B/3B)
python test_stage3a.py

# Start FastAPI server (open http://127.0.0.1:8000)
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

### 4. Reproduce Benchmarks
```powershell
python scripts/train_router.py                         # Train 5-class TF-IDF + L-BFGS micro-router
python scripts/benchmark_memory.py --mode offline      # 50-turn RU<->KZ Needle-in-a-Haystack benchmark
python -u scripts/ablation_3b_adapters.py              # 36-run SFT vs DPO scale ablation on 3B
python -u scripts/eval_judge.py --stage generate       # 4-generation local GPU benchmark
python -u scripts/eval_judge.py --stage report         # Aggregate metrics & build Pareto chart
```

---

## 📂 Repository Structure

```text
tulga-workbench/
├── app.py                              # FastAPI server, SSE streaming, REST API & Persona Profiler
├── llama_engine.py                     # Dual-tier (1.5B/3B) llama-server manager, q8_0 KV-Cache & hot-swap LoRA
├── router_model.py                     # Zero-VRAM TF-IDF + L-BFGS 5-class Multi-LoRA micro-router
├── memory_db.py                        # SQLite persistence, FTS5 BM25 + Dense Vector RRF & Gated Retrieval
├── embeddings.py                       # Gemini Embedding REST client + deterministic 256-dim cross-lingual hash
├── sleep_agent.py                      # Async Sleep-Time Consolidation (episodes, sarcasm/mood, DPO teacher)
├── test_stage3a.py                     # 6-suite CPU verification tests
├── artifacts/lora_router.pkl           # Trained 5-class ML router artifact (601 KB, <0.25 ms latency)
├── notebooks/
│   └── Tulga_Stage3_3B_SFT_DPO.ipynb   # Reproducible Colab Tesla T4 QLoRA SFT + On-Policy DPO pipeline
├── scripts/
│   ├── train_router.py                 # Router dataset builder & stratified holdout evaluator
│   ├── benchmark_memory.py             # 50-turn Cross-Lingual Needle-in-a-Haystack benchmark
│   ├── download_3b_model.py            # Resumable HTTP Range downloader for Qwen2.5-3B GGUF
│   ├── build_distill_dpo_dataset.py    # Teacher-Student SFT & True On-Policy DPO dataset generator
│   ├── ablation_3b_adapters.py         # 3B SFT vs DPO checkpoint & scale ablation diagnostic
│   └── eval_judge.py                   # 4-generation benchmark + Position-Swap Debiased LLM-as-a-Judge
├── static/                             # Dark-themed Web UI (Multi-LoRA algebra bars, Sleep-Time & DPO inspector)
└── reports/                            # Reproducible JSON/CSV logs, Pareto & NIAH charts, HF Model Card
```

---

## 🔗 Links & Author

- **GitHub:** [https://github.com/](https://github.com/)
- **Hugging Face Hub:** [https://huggingface.co/](https://huggingface.co/)
- **LinkedIn:** [https://www.linkedin.com/](https://www.linkedin.com/)
