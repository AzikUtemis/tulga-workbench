import os
import re
import random
import argparse
import torch
import generate_dataset as gd
from model import TulgaLM, SimpleTokenizer, WordTokenizer

parser = argparse.ArgumentParser(description="Обучение Tulga AI (Char-LM или Word-LM)")
parser.add_argument("--tokenizer", choices=["word", "char"], default="word", help="Тип токенизации: word или char")
parser.add_argument("--steps", type=int, default=1500, help="Количество шагов обучения (по умолчанию 1500)")
parser.add_argument("--save-every", type=int, default=300, help="Периодичность сохранения чекпоинта")
parser.add_argument("--block-size", type=int, default=0, help="Длина контекста (0: авто: 128 для word, 256 для char)")
parser.add_argument("--batch-size", type=int, default=32, help="Размер батча")
parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
args = parser.parse_args()

# Конфигурация обучения
BLOCK_SIZE = args.block_size if args.block_size > 0 else (128 if args.tokenizer == "word" else 256)
BATCH_SIZE = args.batch_size
EMBED_DIM = 256
NUM_HEADS = 8
NUM_LAYERS = 4
MAX_STEPS = args.steps
CHECKPOINT_EVERY = args.save_every
LEARNING_RATE = args.lr
ALIGNED_BATCH_RATIO = 0.75
EVAL_BATCHES = 20
SEED = 1337
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_PATH = gd.DATASET_PATH

random.seed(SEED)
torch.manual_seed(SEED)
os.makedirs("checkpoints", exist_ok=True)


def dataset_is_stale(path: str) -> bool:
    """Датасет устарел, если его нет, он старше генератора или записан не в ролевом формате."""
    if not os.path.exists(path):
        return True
    if os.path.getmtime(path) < os.path.getmtime(gd.__file__):
        return True
    with open(path, "r", encoding="utf-8") as f:
        return f.read(len(gd.DATASET_HEADER)) != gd.DATASET_HEADER


# 1. Подготовка обучающего текста
if dataset_is_stale(DATASET_PATH):
    print(f"{DATASET_PATH} отсутствует или устарел — генерирую ролевой датасет...")
    gd.generate_dataset(DATASET_PATH)

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    text_data = f.read()

# 2. Инициализация токенизатора
if args.tokenizer == "word":
    tokenizer = WordTokenizer(text_data)
    ckpt_prefix = "tulga-word-step"
else:
    tokenizer = SimpleTokenizer(text_data)
    ckpt_prefix = "tulga-step"

dialogs = [d for d in text_data.split(gd.DIALOG_SEPARATOR) if d.strip()]
n_train = int(0.9 * len(dialogs))


def prepare_split(split_dialogs: list[str]):
    all_tokens = []
    starts = []
    for d in split_dialogs:
        chunk = d + gd.DIALOG_SEPARATOR
        toks = tokenizer.encode(chunk)
        starts.append(len(all_tokens))
        all_tokens.extend(toks)

    data = torch.tensor(all_tokens, dtype=torch.long)
    if len(data) <= BLOCK_SIZE + 1:
        raise ValueError(f"Слишком мало данных ({len(data)} токенов) для BLOCK_SIZE={BLOCK_SIZE}")
    valid_starts = [s for s in starts if s + BLOCK_SIZE + 1 <= len(data)]
    return data, valid_starts


train_data, train_starts = prepare_split(dialogs[:n_train])
val_data, val_starts = prepare_split(dialogs[n_train:])


def get_batch(split: str):
    data, starts = (train_data, train_starts) if split == "train" else (val_data, val_starts)
    ix = []
    for _ in range(BATCH_SIZE):
        if starts and random.random() < ALIGNED_BATCH_RATIO:
            ix.append(random.choice(starts))
        else:
            ix.append(random.randint(0, len(data) - BLOCK_SIZE - 1))
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(split: str) -> float:
    model.eval()
    losses = [model(*get_batch(split))[1].item() for _ in range(EVAL_BATCHES)]
    model.train()
    return sum(losses) / len(losses)


# 3. Инициализация модели и оптимизатора
model = TulgaLM(
    vocab_size=tokenizer.vocab_size,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    block_size=BLOCK_SIZE
).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

print(f"Старт обучения Tulga AI ({args.tokenizer.upper()}-LM) на устройстве: {DEVICE}")
print(f"Размер словаря: {tokenizer.vocab_size} токенов | Контекст: {BLOCK_SIZE} | Параметров: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
print(f"Диалогов: {len(dialogs)} (train {n_train} / val {len(dialogs) - n_train}) | Токенов: {len(train_data) + len(val_data)}")

model.train()
for step in range(1, MAX_STEPS + 1):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step:4d} | Train Loss: {loss.item():.4f}")

    # Сохранение чекпоинта
    if step % CHECKPOINT_EVERY == 0 or step == MAX_STEPS:
        val_loss = estimate_loss("val")
        ckpt_path = f"checkpoints/{ckpt_prefix}-{step}.pt"
        tmp_path = ckpt_path + ".tmp"
        torch.save({
            "step": step,
            "model_state_dict": model.state_dict(),
            "loss": loss.item(),
            "val_loss": val_loss,
            "tokenizer_type": args.tokenizer,
            "tokenizer_words": getattr(tokenizer, "words", []),
            "tokenizer_chars": getattr(tokenizer, "chars", []),
            "config": {
                "vocab_size": tokenizer.vocab_size,
                "embed_dim": EMBED_DIM,
                "num_heads": NUM_HEADS,
                "num_layers": NUM_LAYERS,
                "block_size": BLOCK_SIZE
            }
        }, tmp_path)
        os.replace(tmp_path, ckpt_path)
        print(f"--> Чекпоинт сохранен: {ckpt_path} (Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f})")