"""Скрипт легковесного LoRA-файнтюнинга Qwen/Qwen2.5-0.5B-Instruct на GPU по dataset.txt.

Обучает адаптер отвечать от лица 4 игровых персонажей (Мечник, Пират, Учёный, Кибер-андроид)
на русском и казахском языках.
Результат сохраняется в checkpoints/tulga-qwen-lora.
"""
import os
import re
import random
import argparse
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "checkpoints/tulga-qwen-lora"
DATASET_PATH = "dataset.txt"


def parse_dialogs(dataset_path: str = DATASET_PATH):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Файл датасета {dataset_path} не найден! Запустите generate_dataset.py.")

    with open(dataset_path, "r", encoding="utf-8") as f:
        content = f.read()

    raw_dialogs = [d.strip() for d in content.split("\n\n") if d.strip()]
    pattern = re.compile(
        r"\[ЛИЧНОСТЬ\]:\s*(.*?)\n\[ВОПРОС\]:\s*(.*?)\n\[ОТВЕТ\]:\s*(.*?)(?:\||$)",
        re.DOTALL
    )

    items = []
    for d in raw_dialogs:
        m = pattern.search(d)
        if m:
            personality = m.group(1).strip()
            question = m.group(2).strip()
            answer = m.group(3).strip()
            if personality and question and answer:
                items.append((personality, question, answer))

    print(f"[Dataset] Успешно загружено {len(items)} диалогов из {dataset_path}")
    return items


class RoleplayDataset(Dataset):
    def __init__(self, items, tokenizer, max_length: int = 256):
        self.examples = []
        for personality, question, answer in items:
            # 1. Форматирование через официальный шаблон сообщений Qwen
            messages = [
                {"role": "system", "content": personality},
                {"role": "user", "content": question}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            full_text = prompt + answer + "<|im_end|>\n"

            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)

            if len(full_ids) > max_length:
                full_ids = full_ids[:max_length]

            input_ids = torch.tensor(full_ids, dtype=torch.long)
            labels = input_ids.clone()

            # Маскируем токены промпта (-100), чтобы лосс считался только на реплике персонажа
            prompt_len = min(len(prompt_ids), len(labels))
            labels[:prompt_len] = -100

            self.examples.append((input_ids, labels))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def collate_fn(batch, pad_token_id: int):
    input_ids = [item[0] for item in batch]
    labels = [item[1] for item in batch]

    max_len = max(len(x) for x in input_ids)

    padded_inputs = []
    padded_labels = []
    attention_masks = []

    for inp, lbl in zip(input_ids, labels):
        pad_len = max_len - len(inp)
        if pad_len > 0:
            padded_inp = torch.cat([inp, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            padded_lbl = torch.cat([lbl, torch.full((pad_len,), -100, dtype=torch.long)])
            att_mask = torch.cat([torch.ones(len(inp), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])
        else:
            padded_inp = inp
            padded_lbl = lbl
            att_mask = torch.ones(len(inp), dtype=torch.long)

        padded_inputs.append(padded_inp)
        padded_labels.append(padded_lbl)
        attention_masks.append(att_mask)

    return (
        torch.stack(padded_inputs),
        torch.stack(attention_masks),
        torch.stack(padded_labels)
    )


def train_lora(
    steps: int = 250,
    batch_size: int = 4,
    grad_accum_steps: int = 2,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_length: int = 256,
    output_dir: str = OUTPUT_DIR
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Запуск LoRA файнтюнинга Qwen-0.5B на {device.upper()} ===")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Загрузка токенизатора
    print(f"[1/4] Загрузка токенизатора {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Загрузка базовой модели в fp16
    print(f"[2/4] Загрузка базовой модели {MODEL_ID} в FP16...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map=device
    )

    # 3. Применение LoRA адаптера
    print(f"[3/4] Инициализация LoRA адаптера (r={lora_r}, alpha={lora_alpha})...")
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Подготовка датасета
    raw_items = parse_dialogs(DATASET_PATH)
    dataset = RoleplayDataset(raw_items, tokenizer, max_length=max_length)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    print(f"[4/4] Старт обучения: {steps} шагов, batch_size={batch_size}, accum={grad_accum_steps}...")
    model.train()

    step = 0
    accum_loss = 0.0
    optimizer.zero_grad()

    data_iter = iter(dataloader)
    while step < steps:
        try:
            batch_inputs, batch_masks, batch_labels = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch_inputs, batch_masks, batch_labels = next(data_iter)

        batch_inputs = batch_inputs.to(device)
        batch_masks = batch_masks.to(device)
        batch_labels = batch_labels.to(device)

        outputs = model(
            input_ids=batch_inputs,
            attention_mask=batch_masks,
            labels=batch_labels
        )
        loss = outputs.loss / grad_accum_steps
        loss.backward()
        accum_loss += loss.item()

        if (step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        step += 1

        if step % 25 == 0 or step == steps:
            cur_loss = accum_loss * grad_accum_steps / min(25, step)
            print(f"Step {step:4d}/{steps} | Loss: {cur_loss:.4f} | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            accum_loss = 0.0

    print(f"\n--> Обучение завершено! Сохранение LoRA адаптера в: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[Успешно] LoRA адаптер сохранен в {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=250, help="Количество шагов обучения")
    parser.add_argument("--batch-size", type=int, default=4, help="Размер батча")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Каталог для сохранения весов LoRA")
    args = parser.parse_args()

    train_lora(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        output_dir=args.output_dir
    )
