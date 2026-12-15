"""
Tulga AI Workbench — Спринт 2: Легковесный обученный ML-роутер Multi-LoRA
(0 MB VRAM, < 1 ms CPU inference).

Архитектура:
- FeatureUnion:
    1) TfidfVectorizer (analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, norm="l2")
    2) TfidfVectorizer (analyzer="word", ngram_range=(1, 2), sublinear_tf=True, norm="l2")
- Классификатор: Multinomial Logistic Regression (C=3.0, class_weight="balanced", L-BFGS)
  на 5 классов: kz_native, ru_acting, ru_emotional, ru_logic, en_acting.

Реализовано на чистом NumPy + стандартном pickle (без тяжелых зависимостей),
сохраняет математическую эквивалентность sklearn FeatureUnion + LogisticRegression.
"""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ROUTER_ARTIFACT = PROJECT_ROOT / "artifacts" / "lora_router.pkl"

INTENT_CLASSES: tuple[str, ...] = (
    "kz_native",
    "ru_acting",
    "ru_emotional",
    "ru_logic",
    "en_acting",
)

# Экспериментально подтвержденная карта безопасных аддитивных весов (без интерференции):
# - kz_native: строго без примеси англоязычных адаптеров
# - ru_logic: чистый логический адаптер без смешения
# - ru_emotional / ru_acting: без lora_ru_logic (чтобы не навязывать тон вежливого чат-бота)
# - en_acting: мягкая композиция anime_rp + psyche
INTENT_TO_WEIGHTS: dict[str, dict[str, float]] = {
    "kz_native": {
        "lora_ru_logic": 0.0,
        "lora_kz_native": 0.75,
        "lora_psyche": 0.0,
        "lora_anime_rp": 0.0,
    },
    "ru_logic": {
        "lora_ru_logic": 0.65,
        "lora_kz_native": 0.0,
        "lora_psyche": 0.0,
        "lora_anime_rp": 0.0,
    },
    "ru_emotional": {
        "lora_ru_logic": 0.0,
        "lora_kz_native": 0.0,
        "lora_psyche": 0.35,
        "lora_anime_rp": 0.15,
    },
    "ru_acting": {
        "lora_ru_logic": 0.0,
        "lora_kz_native": 0.0,
        "lora_psyche": 0.25,
        "lora_anime_rp": 0.25,
    },
    "en_acting": {
        "lora_ru_logic": 0.0,
        "lora_kz_native": 0.0,
        "lora_psyche": 0.25,
        "lora_anime_rp": 0.30,
    },
}

_WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_WS_RE = re.compile(r"\s+")

# Вспомогательные константы для безопасного heuristic_fallback (если артефакт отсутствует)
_KZ_SPECIFIC_LETTERS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")
_KZ_MARKER_WORDS = {
    "сәлем", "сәлеметсіз", "қалай", "қалайсың", "кімсің", "көмектес", "көмек",
    "менімен", "шайқас", "жекпе-жек", "намыс", "маған", "жауап", "сен", "бірақ",
    "қазақ", "рахмет", "неге", "ақыл", "сезім", "жүрек", "қорқыныш", "тағдыр",
    "жаны", "батыр", "патша", "салем", "калай", "кимсин", "жаксы", "жок",
}
_EMOTION_ROOTS = (
    "страх", "боиш", "чувств", "больн", "боль", "одинок", "груст", "обид",
    "душ", "сердц", "стыд", "виноват", "предат", "довер", "шрам", "тоск",
    "слез", "слёз", "жалост", "ненавист", "любов", "пережива", "раска",
    "тревог", "эмоц", "прости", "устал", "пустот",
)
_LOGIC_ROOTS = (
    "объясн", "почему работает", "как работает", "реши", "докажи", "логик",
    "факт", "в чем разница", "сравни", "алгоритм", "формул", "задач",
    "рассчитай", "сколько", "что такое", "научн", "анализ", "пошагов",
    "теорем", "математ", "физик", "програм", "код", "определени",
)


def _extract_char_wb_ngrams(text: str, min_n: int = 2, max_n: int = 5) -> list[str]:
    """Извлекает символьные n-граммы внутри границ слов (аналог sklearn analyzer='char_wb')."""
    lowered = _WS_RE.sub(" ", (text or "").strip().lower())
    if not lowered:
        return []
    ngrams: list[str] = []
    for token in lowered.split(" "):
        if not token:
            continue
        padded = f" {token} "
        t_len = len(padded)
        for n in range(min_n, max_n + 1):
            if t_len < n:
                break
            for i in range(t_len - n + 1):
                ngrams.append(padded[i : i + n])
    return ngrams


def _extract_word_ngrams(text: str, min_n: int = 1, max_n: int = 2) -> list[str]:
    """Извлекает словесные n-граммы (аналог sklearn analyzer='word')."""
    tokens = _WORD_TOKEN_RE.findall((text or "").lower())
    if not tokens:
        return []
    ngrams: list[str] = []
    t_len = len(tokens)
    for n in range(min_n, max_n + 1):
        if n == 1:
            ngrams.extend(tokens)
        elif t_len >= n:
            for i in range(t_len - n + 1):
                ngrams.append(" ".join(tokens[i : i + n]))
    return ngrams


class TfidfBlock:
    """Легковесный блок TF-IDF (sublinear_tf=True, smooth_idf=True, norm='l2')."""

    def __init__(
        self,
        analyzer: str = "char_wb",
        ngram_range: tuple[int, int] = (2, 5),
        min_df: int = 1,
        sublinear_tf: bool = True,
    ) -> None:
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.empty(0, dtype=np.float32)

    def _tokenize(self, text: str) -> list[str]:
        if self.analyzer == "char_wb":
            return _extract_char_wb_ngrams(text, self.ngram_range[0], self.ngram_range[1])
        return _extract_word_ngrams(text, self.ngram_range[0], self.ngram_range[1])

    def fit(self, texts: list[str]) -> "TfidfBlock":
        n_docs = len(texts)
        df_counter: Counter[str] = Counter()
        for t in texts:
            df_counter.update(set(self._tokenize(t)))

        kept = sorted(tok for tok, df in df_counter.items() if df >= self.min_df)
        self.vocab_ = {tok: idx for idx, tok in enumerate(kept)}
        # smooth_idf=True: log((1 + n_docs) / (1 + df)) + 1.0 (как в scikit-learn)
        idf = np.empty(len(kept), dtype=np.float32)
        for tok, idx in self.vocab_.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counter[tok])) + 1.0
        self.idf_ = idf
        return self

    def transform_single_sparse(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Возвращает (indices, l2_normalized_values) только для ненулевых признаков (<0.1 ms)."""
        tokens = self._tokenize(text)
        if not tokens or not self.vocab_:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        counts: dict[int, int] = {}
        vocab = self.vocab_
        for tok in tokens:
            idx = vocab.get(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1

        if not counts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        indices = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
        raw_tf = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
        if self.sublinear_tf:
            tf = 1.0 + np.log(raw_tf)
        else:
            tf = raw_tf
        vals = tf * self.idf_[indices]
        norm = float(np.linalg.norm(vals))
        if norm > 0.0:
            vals /= norm
        return indices, vals

    def transform_dense(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab_)), dtype=np.float64)
        for row_idx, t in enumerate(texts):
            idxs, vals = self.transform_single_sparse(t)
            if idxs.size > 0:
                mat[row_idx, idxs] = vals
        return mat


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def _train_multinomial_lbfgs(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    C: float = 3.0,
    max_iter: int = 1000,
    class_weight: str = "balanced",
    tol: float = 1e-6,
    history_size: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Обучает мультиклассовую логистическую регрессию с L2-регуляризацией (C)
    и сбалансированными весами классов методом two-loop L-BFGS с Armijo line search.
    """
    n_samples, n_features = X.shape
    sample_weights = np.ones(n_samples, dtype=np.float64)
    if class_weight == "balanced":
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        cls_w = n_samples / (n_classes * counts)
        sample_weights = cls_w[y]

    Y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
    Y_onehot[np.arange(n_samples), y] = 1.0
    reg = 1.0 / float(C)

    n_w = n_classes * n_features
    theta = np.zeros(n_w + n_classes, dtype=np.float64)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        W = params[:n_w].reshape(n_classes, n_features)
        b = params[n_w:]
        logits = X @ W.T + b
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
        log_probs = shifted - log_sum_exp[:, None]
        probs = np.exp(log_probs)

        nll = -np.sum(sample_weights * log_probs[np.arange(n_samples), y])
        l2 = 0.5 * reg * float(np.sum(W * W))
        loss = float(nll + l2)

        diff = (probs - Y_onehot) * sample_weights[:, None]
        grad_W = diff.T @ X + reg * W
        grad_b = np.sum(diff, axis=0)
        grad = np.concatenate([grad_W.ravel(), grad_b])
        return loss, grad

    f_val, g_val = loss_and_grad(theta)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(max_iter):
        g_norm = float(np.max(np.abs(g_val)))
        if g_norm <= tol:
            break

        # Two-loop recursion L-BFGS
        q = g_val.copy()
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho_k * float(np.dot(s_k, q))
            alphas.append(a)
            q -= a * y_k

        if s_hist:
            sy = float(np.dot(s_hist[-1], y_hist[-1]))
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = sy / max(yy, 1e-12)
        else:
            gamma = 1.0 / max(float(np.linalg.norm(g_val)), 1.0)
        r = gamma * q

        for s_k, y_k, rho_k, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            beta = rho_k * float(np.dot(y_k, r))
            r += s_k * (a - beta)

        direction = -r
        dg = float(np.dot(direction, g_val))
        if dg >= 0.0:
            direction = -g_val
            dg = float(np.dot(direction, g_val))

        # Backtracking Armijo line search
        step = 1.0
        c1 = 1e-4
        next_theta = theta
        next_f = f_val
        next_g = g_val
        accepted = False
        for _ls in range(25):
            cand_theta = theta + step * direction
            cand_f, cand_g = loss_and_grad(cand_theta)
            if cand_f <= f_val + c1 * step * dg:
                next_theta, next_f, next_g = cand_theta, cand_f, cand_g
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break

        s_k = next_theta - theta
        y_k = next_g - g_val
        sy = float(np.dot(s_k, y_k))
        if sy > 1e-12:
            s_hist.append(s_k)
            y_hist.append(y_k)
            rho_hist.append(1.0 / sy)
            if len(s_hist) > history_size:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)

        theta, f_val, g_val = next_theta, next_f, next_g

    W_final = theta[:n_w].reshape(n_classes, n_features).astype(np.float32)
    b_final = theta[n_w:].astype(np.float32)
    return W_final, b_final


class LoraRouterPipeline:
    """
    Сериализуемый конвейер FeatureUnion(char_wb TF-IDF + word TF-IDF) + LogisticRegression.
    Оптимизирован под мгновенный sparse single-query инференс на CPU (< 0.5 ms).
    """

    def __init__(
        self,
        classes: list[str] | tuple[str, ...] = INTENT_CLASSES,
        C: float = 3.0,
        max_iter: int = 1000,
    ) -> None:
        self.classes_: list[str] = list(classes)
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.char_tfidf = TfidfBlock(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        self.word_tfidf = TfidfBlock(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.coef_: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.intercept_: np.ndarray = np.empty(0, dtype=np.float32)
        self.char_dim_: int = 0

    def fit(self, texts: list[str], labels: list[str]) -> "LoraRouterPipeline":
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y = np.array([class_to_idx[lbl] for lbl in labels], dtype=np.int64)

        self.char_tfidf.fit(texts)
        self.word_tfidf.fit(texts)
        X_char = self.char_tfidf.transform_dense(texts)
        X_word = self.word_tfidf.transform_dense(texts)
        self.char_dim_ = X_char.shape[1]
        X = np.hstack([X_char, X_word])

        self.coef_, self.intercept_ = _train_multinomial_lbfgs(
            X=X,
            y=y,
            n_classes=len(self.classes_),
            C=self.C,
            max_iter=self.max_iter,
            class_weight="balanced",
        )
        return self

    def predict_proba_single(self, text: str) -> np.ndarray:
        """Считает вероятности 5 классов напрямую по разреженным индексам (без плотного вектора)."""
        c_idx, c_val = self.char_tfidf.transform_single_sparse(text)
        w_idx, w_val = self.word_tfidf.transform_single_sparse(text)

        logits = self.intercept_.astype(np.float64, copy=True)
        if c_idx.size > 0:
            logits += self.coef_[:, c_idx] @ c_val
        if w_idx.size > 0:
            shifted_idx = w_idx + self.char_dim_
            logits += self.coef_[:, shifted_idx] @ w_val

        shifted = logits - float(np.max(logits))
        exp_l = np.exp(shifted)
        return exp_l / float(np.sum(exp_l))

    def predict_single(self, text: str) -> tuple[str, float, dict[str, float]]:
        probs = self.predict_proba_single(text)
        best_i = int(np.argmax(probs))
        prob_map = {cls: round(float(probs[i]), 4) for i, cls in enumerate(self.classes_)}
        return self.classes_[best_i], float(probs[best_i]), prob_map

    def predict(self, texts: list[str]) -> list[str]:
        return [self.predict_single(t)[0] for t in texts]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: str | Path) -> "LoraRouterPipeline":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, LoraRouterPipeline):
            raise TypeError(f"Неожиданный тип артефакта роутера: {type(obj)}")
        return obj


def heuristic_route_intent(user_text: str) -> tuple[str, float]:
    """Безопасный эвристический фолбэк, если артефакт artifacts/lora_router.pkl не найден."""
    text = (user_text or "").strip()
    text_low = text.lower()
    words = re.findall(r"[\w\-]+", text_low, re.UNICODE)

    has_kz_chars = any(ch in _KZ_SPECIFIC_LETTERS for ch in text)
    has_kz_words = any(w in _KZ_MARKER_WORDS for w in words)
    if has_kz_chars or has_kz_words:
        return "kz_native", 0.90

    cyrillic_cnt = len(re.findall(r"[а-яА-ЯёЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]", text))
    latin_cnt = len(re.findall(r"[a-zA-Z]", text))
    if cyrillic_cnt == 0 and latin_cnt >= 3:
        return "en_acting", 0.90

    is_emo = any(r in text_low for r in _EMOTION_ROOTS)
    is_logic = any(r in text_low for r in _LOGIC_ROOTS)
    if is_logic and not is_emo:
        return "ru_logic", 0.80
    if is_emo:
        return "ru_emotional", 0.78
    return "ru_acting", 0.75


def intent_to_weights(intent: str) -> dict[str, float]:
    """Безопасное отображение класса интента в аддитивные веса 4 GGUF LoRA-адаптеров."""
    base = INTENT_TO_WEIGHTS.get(intent, INTENT_TO_WEIGHTS["ru_acting"])
    return dict(base)


class MultiLoraMLRouter:
    """
    Обертка над обученным артефактом artifacts/lora_router.pkl (0 MB VRAM, < 1 ms CPU).
    Если артефакт отсутствует или поврежден, прозрачно переключается на heuristic_fallback.
    """

    def __init__(self, artifact_path: str | Path | None = None) -> None:
        self.artifact_path = Path(artifact_path) if artifact_path is not None else DEFAULT_ROUTER_ARTIFACT
        self._pipeline: LoraRouterPipeline | None = None
        self._load_error: str = ""
        self._load_artifact()

    def _load_artifact(self) -> None:
        if not self.artifact_path.exists():
            self._pipeline = None
            self._load_error = f"Файл модели не найден: {self.artifact_path}"
            return
        try:
            self._pipeline = LoraRouterPipeline.load(self.artifact_path)
            self._load_error = ""
        except Exception as exc:
            self._pipeline = None
            self._load_error = str(exc)

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def reload(self) -> bool:
        self._load_artifact()
        return self.is_loaded

    def route(self, user_text: str) -> dict[str, Any]:
        """
        Классифицирует пользовательский запрос и возвращает:
        {"weights": {...}, "intent": str, "confidence": float, "source": "ml_router" | "heuristic_fallback"}
        """
        clean_text = (user_text or "").strip()
        if not clean_text:
            return {
                "weights": intent_to_weights("ru_acting"),
                "intent": "ru_acting",
                "confidence": 1.0,
                "source": "ml_router" if self._pipeline is not None else "heuristic_fallback",
            }

        if self._pipeline is None and self.artifact_path.exists():
            self._load_artifact()

        if self._pipeline is not None:
            intent, conf, _ = self._pipeline.predict_single(clean_text)
            return {
                "weights": intent_to_weights(intent),
                "intent": intent,
                "confidence": round(float(conf), 4),
                "source": "ml_router",
            }

        intent, conf = heuristic_route_intent(clean_text)
        return {
            "weights": intent_to_weights(intent),
            "intent": intent,
            "confidence": round(float(conf), 4),
            "source": "heuristic_fallback",
        }


_DEFAULT_ROUTER: MultiLoraMLRouter | None = None


def get_default_router() -> MultiLoraMLRouter:
    """Возвращает синглтон MultiLoraMLRouter, загружаемый один раз при старте."""
    global _DEFAULT_ROUTER
    if _DEFAULT_ROUTER is None:
        _DEFAULT_ROUTER = MultiLoraMLRouter()
    return _DEFAULT_ROUTER
