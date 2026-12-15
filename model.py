import math
import re
import torch
import torch.nn as nn
from torch.nn import functional as F

class SimpleTokenizer:
    """Токенизатор на уровне символов/юникода для исследовательских задач."""
    def __init__(self, text: str = "", chars: list[str] | None = None):
        if chars is not None:
            self.chars = list(chars)
        else:
            self.chars = sorted(list(set(text))) if text else []
        self.vocab_size = len(self.chars) + 2  # +2 для <pad> и <unk>
        self.char_to_id = {ch: i + 2 for i, ch in enumerate(self.chars)}
        self.char_to_id["<pad>"] = 0
        self.char_to_id["<unk>"] = 1
        self.id_to_char = {i: ch for ch, i in self.char_to_id.items()}

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id.get(ch, 1) for ch in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join([self.id_to_char.get(t, "") for t in tokens if t > 1])


class WordTokenizer:
    """Токенизатор на уровне слов и пунктуации для Word-level LM."""
    TOKEN_REGEX = re.compile(r"\w+(?:-\w+)*|[^\w\s]|\s+", re.UNICODE)

    def __init__(self, text: str = "", vocab: list[str] | None = None):
        if vocab is not None:
            self.words = list(vocab)
        elif text:
            tokens = self.tokenize(text)
            self.words = sorted(list(set(tokens)))
        else:
            self.words = []

        self.vocab_size = len(self.words) + 2  # +2 для <pad> и <unk>
        self.word_to_id = {w: i + 2 for i, w in enumerate(self.words)}
        self.word_to_id["<pad>"] = 0
        self.word_to_id["<unk>"] = 1
        self.id_to_word = {i: w for w, i in self.word_to_id.items()}

    def tokenize(self, text: str) -> list[str]:
        return self.TOKEN_REGEX.findall(text)

    def encode(self, text: str) -> list[int]:
        tokens = self.tokenize(text)
        return [self.word_to_id.get(tok, 1) for tok in tokens]

    def decode(self, tokens: list[int]) -> str:
        return "".join([self.id_to_word.get(t, "") for t in tokens if t > 1])


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, block_size: int):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.c_attn = nn.Linear(embed_dim, 3 * embed_dim)
        self.c_proj = nn.Linear(embed_dim, embed_dim)
        
        # Каузальная маска
        self.register_buffer("bias", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, block_size: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, block_size)
        self.ln_2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class TulgaLM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256, num_heads: int = 8, num_layers: int = 4, block_size: int = 128):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, block_size) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss