---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
license: apache-2.0
language:
  - kk
  - ru
  - en
pipeline_tag: text-generation
tags:
  - lora
  - qlora
  - dpo
  - roleplay
  - gguf
  - llama-cpp
  - kazakh
  - russian
  - low-vram
---

# Tulga AI — Qwen2.5-3B-Instruct Bilingual Roleplay LoRA Adapters (GGUF & PEFT)

Low-VRAM bilingual (Russian & Kazakh) dramatic roleplay LoRA adapters trained on top of **`Qwen/Qwen2.5-3B-Instruct`** for **Tulga AI Workbench**, engineered to run at **`53.4 tok/s`** within **`2.14 GB` peak VRAM** on a 4 GB laptop GPU (NVIDIA RTX 3050) via `llama.cpp` (`Q4_K_M` base + `q8_0` KV-cache + Flash Attention + dynamic hot-swap).

---

## 📦 Included GGUF Adapters (`adapters_gguf/`)

| File | Size | Stage | Recommended Scale | Status |
| :--- | :---: | :---: | :---: | :--- |
| `lora_ru_acting_3b-f16.gguf` | `57.1 MB` | QLoRA SFT + On-Policy DPO | **`0.30`** | **Production default for Russian roleplay (`ru_acting`, `ru_emotional`)** |
| `lora_kz_acting_3b_sft-f16.gguf` | `57.1 MB` | QLoRA SFT (Assistant-Masked) | **`0.35`** | **Production default for Kazakh roleplay (`kz_native`)** |
| `lora_ru_acting_3b_sft-f16.gguf` | `57.1 MB` | QLoRA SFT | `0.35–0.55` | Ablation checkpoint (pre-DPO) |
| `lora_kz_acting_3b-f16.gguf` | `57.1 MB` | QLoRA SFT + On-Policy DPO | `0.30` (research only) | Ablation checkpoint exhibiting DPO likelihood displacement |

> **Routing Note:** For factual/analytical Russian queries (`ru_logic`) and English roleplay (`en_acting`), set both adapter scales to **`0.0`** via `POST /lora-adapters` so `Qwen2.5-3B-Instruct` runs unadapted at `~67 tok/s` with zero LoRA interference.

---

## 🚀 Usage with `llama.cpp` (`llama-server`)

```bash
./llama-server \
  --host 127.0.0.1 --port 8092 \
  -m models_gguf/qwen2.5-3b-instruct-q4_k_m.gguf \
  -c 2048 -np 1 -ngl 99 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --lora checkpoints/stage3_3b/adapters_gguf/lora_ru_acting_3b-f16.gguf,checkpoints/stage3_3b/adapters_gguf/lora_kz_acting_3b_sft-f16.gguf \
  --lora-init-without-apply
```

Hot-swap active adapter weights per turn without restarting the process or flushing the prefix KV-cache:

```bash
# Activate Russian Acting (DPO @ 0.30)
curl -X POST http://127.0.0.1:8092/lora-adapters \
  -H "Content-Type: application/json" \
  -d '[{"id": 0, "scale": 0.30}, {"id": 1, "scale": 0.0}]'

# Activate Kazakh Acting (SFT @ 0.35)
curl -X POST http://127.0.0.1:8092/lora-adapters \
  -H "Content-Type: application/json" \
  -d '[{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.35}]'
```

---

## 🔬 Training Details

- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` (`4-bit NF4` double quantization during training on Tesla T4 14.56 GB VRAM).
- **LoRA Configuration:** `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Stage A — Teacher-Student QLoRA SFT:**
  - 2-turn multi-archetype ChatML dialogues with Few-Shot character dossiers, filtered for zero AI clichés, mandatory `*stage actions*`, and 100% language purity (including Kazakh-only `*іс-әрекеттер*`).
  - **Strict Assistant-Only Loss Masking:** `-100` labels on all `system` and `user` tokens (`2` epochs, `lr = 2e-4`, cosine scheduler, `paged_adamw_8bit`).
  - Convergence: `RU eval_loss: 1.8615 -> 1.7941`; `KZ eval_loss: 2.1523 -> 1.9516`.
- **Stage B — True On-Policy DPO (`trl.DPOTrainer`):**
  - Combines `human_in_the_loop` user corrections from SQLite with true on-policy `rejected` generations sampled directly from local `llama-server` against Teacher `chosen` responses (`beta = 0.1`, `lr = 5e-5`, `max_length = 768`).

---

## 📊 Evaluation & Negative Results (DPO Likelihood Displacement)

Evaluated on an NVIDIA RTX 3050 Laptop GPU (4 GB VRAM) using **Position-Swap Debiased Pairwise LLM-as-a-Judge** (`openai/gpt-oss-20b`, balanced multi-domain subset `n = 11..12` prompts, 22–24 swapped judge calls per pair; speed/VRAM measured over all 16 benchmark prompts):

| Configuration | Peak VRAM | Speed (`tok/s`) | Action Rate | Debiased Win-Rate vs `1.5B Base` | Head-to-Head vs `3B Base` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B Base` | `1.12 GB` | `111.0` | `42.9%` | `50.0%` | — |
| `Qwen2.5-1.5B Multi-LoRA` | `1.29 GB` | `78.1` | `42.9%` | `63.6%` (`3W-0L-8T`) | — |
| `Qwen2.5-3B Base (q8_0 KV + FA)` | `2.01 GB` | `67.7` | `78.6%` | `63.6%` (`4W-1L-6T`) | `37.5%` |
| **`Qwen2.5-3B Tulga Best (RU DPO 0.30 + KZ SFT 0.35)`** | **`2.14 GB`** | **`53.4`** | **`100.0%`** | **`75.0%` (`6W-0L-6T`)** | **`62.5%` (`3W-0L-9T`, `75%` consistency)** |

### Limitations & Negative Results
During Stage B DPO (~50 pairs, `lr = 5e-5`), Russian DPO improved token accuracy (`51.8% -> 55.1%`) while keeping `rewards/chosen` stable (`-0.0145`). On low-resource Kazakh, however, DPO exhibited **Likelihood Displacement**: loss saturated to `1e-6` by step 8 and maximized the margin (`+18.81`) by depressing **both** `rejected` (`-15.69`) and `chosen` (`rewards/chosen: +0.08 -> -2.65`) log-probabilities, reducing token accuracy by `-6.4%` (`47.3% -> 40.9%`) and harming agglutinative Kazakh suffixes. Controlled 36-run ablation confirmed that pairing **`RU DPO @ 0.30`** with **`KZ SFT @ 0.35`** delivers the highest grammatical fidelity and `100%` stage-action compliance.
