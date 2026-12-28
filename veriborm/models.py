"""Online base learners with leak-free incremental standardization and exact byte accounting."""

from __future__ import annotations

import copy
import numpy as np


class OnlineStandardScaler:
    """Welford online feature standardizer (zero future-stream leakage)."""

    def __init__(self, n_features: int, eps: float = 1e-8) -> None:
        self.n_features = int(n_features)
        self.eps = float(eps)
        self.count: int = 0
        self.mean = np.zeros(self.n_features, dtype=np.float64)
        self.m2 = np.zeros(self.n_features, dtype=np.float64)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.count < 2:
            return x.copy()
        var = self.m2 / max(self.count - 1, 1)
        std = np.sqrt(np.maximum(var, self.eps))
        return (x - self.mean) / std

    def learn_one(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        return self.transform(x)

    def memory_bytes(self) -> int:
        return int(self.mean.nbytes + self.m2.nbytes + 24)


class OnlineLinearSGD:
    """Binary or multiclass online logistic/softmax regression with L2 regularization."""

    def __init__(
        self,
        n_features: int,
        n_classes: int = 2,
        lr: float = 0.1,
        l2: float = 1e-4,
        standardize: bool = True,
    ) -> None:
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.standardize = bool(standardize)
        self.scaler = OnlineStandardScaler(self.n_features) if standardize else None
        if self.n_classes == 2:
            self.w = np.zeros(self.n_features, dtype=np.float64)
            self.b = 0.0
        else:
            self.w = np.zeros((self.n_classes, self.n_features), dtype=np.float64)
            self.b = np.zeros(self.n_classes, dtype=np.float64)
        self.n_updates = 0

    def _prep(self, x: np.ndarray, update_scaler: bool = False) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.scaler is None:
            return x
        return self.scaler.learn_one(x) if update_scaler else self.scaler.transform(x)

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        z_x = self._prep(x, update_scaler=False)
        if self.n_classes == 2:
            logit = float(np.dot(self.w, z_x) + self.b)
            logit = float(np.clip(logit, -30.0, 30.0))
            p1 = 1.0 / (1.0 + np.exp(-logit))
            return np.array([1.0 - p1, p1], dtype=np.float64)
        logits = self.w @ z_x + self.b
        logits = logits - np.max(logits)
        exps = np.exp(np.clip(logits, -30.0, 30.0))
        return exps / np.sum(exps)

    def predict_one(self, x: np.ndarray) -> int:
        return int(np.argmax(self.predict_proba_one(x)))

    def learn_one(self, x: np.ndarray, y: int) -> None:
        z_x = self._prep(x, update_scaler=True)
        if self.n_classes == 2:
            logit = float(np.dot(self.w, z_x) + self.b)
            logit = float(np.clip(logit, -30.0, 30.0))
            p1 = 1.0 / (1.0 + np.exp(-logit))
            err = p1 - float(y)
            self.w -= self.lr * (err * z_x + self.l2 * self.w)
            self.b -= self.lr * err
        else:
            probs = self.predict_proba_one(x)
            one_hot = np.zeros(self.n_classes, dtype=np.float64)
            one_hot[int(y)] = 1.0
            err = probs - one_hot
            self.w -= self.lr * (np.outer(err, z_x) + self.l2 * self.w)
            self.b -= self.lr * err
        self.n_updates += 1

    def clone(self) -> "OnlineLinearSGD":
        return copy.deepcopy(self)

    def memory_bytes(self) -> int:
        b_bytes = 8 if isinstance(self.b, float) else int(self.b.nbytes)
        scaler_bytes = self.scaler.memory_bytes() if self.scaler is not None else 0
        return int(self.w.nbytes + b_bytes + scaler_bytes + 32)
