"""Canonical fair baselines for Phase 3 streaming & continual learning benchmarks.

All baselines implement the exact same prequential interface:
    predict_one(x) -> int
    predict_proba_one(x) -> np.ndarray
    learn_one(x, y) -> None
    memory_bytes() -> int
"""

from __future__ import annotations

import math
import numpy as np

from .models import OnlineLinearSGD


class DDMResetSGD:
    """DDM (Gama et al., 2004) drift detector wrapping OnlineLinearSGD with full model reset."""

    def __init__(
        self,
        n_features: int,
        n_classes: int = 2,
        lr: float = 0.2,
        l2: float = 1e-4,
        min_instances: int = 30,
        out_control_level: float = 3.0,
    ) -> None:
        self.n_features = n_features
        self.n_classes = n_classes
        self.lr = lr
        self.l2 = l2
        self.min_instances = min_instances
        self.out_control_level = out_control_level
        self.model = OnlineLinearSGD(n_features, n_classes, lr=lr, l2=l2)
        self._reset_ddm()
        self.n_resets = 0

    def _reset_ddm(self) -> None:
        self.n = 0
        self.p = 0.0
        self.p_min = float("inf")
        self.s_min = float("inf")

    def predict_one(self, x: np.ndarray) -> int:
        return self.model.predict_one(x)

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba_one(x)

    def learn_one(self, x: np.ndarray, y: int) -> None:
        y_pred = self.model.predict_one(x)
        err = 1.0 if y_pred != int(y) else 0.0
        self.n += 1
        self.p += (err - self.p) / self.n
        s = math.sqrt(max(self.p * (1.0 - self.p) / self.n, 1e-12))

        if self.n >= self.min_instances:
            if self.p + s < self.p_min + self.s_min:
                self.p_min = self.p
                self.s_min = s
            if self.p + s >= self.p_min + self.out_control_level * self.s_min:
                # Drift detected -> reset model and detector
                self.model = OnlineLinearSGD(self.n_features, self.n_classes, lr=self.lr, l2=self.l2)
                self._reset_ddm()
                self.n_resets += 1

        self.model.learn_one(x, int(y))

    def memory_bytes(self) -> int:
        return self.model.memory_bytes() + 48


class ADWINResetSGD:
    """Two-subwindow Hoeffding-bound drift detector (ADWIN-style, clock=1) + OnlineLinearSGD reset."""

    def __init__(
        self,
        n_features: int,
        n_classes: int = 2,
        lr: float = 0.2,
        l2: float = 1e-4,
        delta: float = 0.002,
        max_window: int = 256,
        min_subwindow: int = 20,
    ) -> None:
        self.n_features = n_features
        self.n_classes = n_classes
        self.lr = lr
        self.l2 = l2
        self.delta = delta
        self.max_window = max_window
        self.min_subwindow = min_subwindow
        self.model = OnlineLinearSGD(n_features, n_classes, lr=lr, l2=l2)
        self.window: list[float] = []
        self.n_resets = 0

    def predict_one(self, x: np.ndarray) -> int:
        return self.model.predict_one(x)

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba_one(x)

    def _detect_drift(self) -> bool:
        n = len(self.window)
        if n < 2 * self.min_subwindow:
            return False
        arr = np.asarray(self.window, dtype=np.float64)
        # Check balanced & recent splits (clock=1 exact check)
        for split in (n // 2, n - self.min_subwindow):
            if split < self.min_subwindow or (n - split) < self.min_subwindow:
                continue
            w0, w1 = arr[:split], arr[split:]
            n0, n1 = len(w0), len(w1)
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps_cut = math.sqrt((1.0 / (2.0 * m)) * math.log(4.0 * n / self.delta))
            if (float(np.mean(w1)) - float(np.mean(w0))) >= eps_cut:
                return True
        return False

    def learn_one(self, x: np.ndarray, y: int) -> None:
        y_pred = self.model.predict_one(x)
        err = 1.0 if y_pred != int(y) else 0.0
        self.window.append(err)
        if len(self.window) > self.max_window:
            self.window.pop(0)
        if self._detect_drift():
            self.model = OnlineLinearSGD(self.n_features, self.n_classes, lr=self.lr, l2=self.l2)
            self.window = []
            self.n_resets += 1
        self.model.learn_one(x, int(y))

    def memory_bytes(self) -> int:
        return self.model.memory_bytes() + len(self.window) * 8 + 32


class ReservoirERSGD:
    """Experience Replay with Reservoir Sampling (equal replay steps & exact byte accounting)."""

    def __init__(
        self,
        n_features: int,
        n_classes: int = 2,
        lr: float = 0.2,
        l2: float = 1e-4,
        buffer_size: int = 64,
        replay_batch: int = 2,
        seed: int = 0,
    ) -> None:
        self.n_features = n_features
        self.n_classes = n_classes
        self.model = OnlineLinearSGD(n_features, n_classes, lr=lr, l2=l2)
        self.buffer_size = int(buffer_size)
        self.replay_batch = int(replay_batch)
        self.rng = np.random.default_rng(seed)
        self.buf_x: list[np.ndarray] = []
        self.buf_y: list[int] = []
        self.seen = 0

    def predict_one(self, x: np.ndarray) -> int:
        return self.model.predict_one(x)

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba_one(x)

    def learn_one(self, x: np.ndarray, y: int) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.model.learn_one(x, int(y))
        if self.buf_x:
            k = min(self.replay_batch, len(self.buf_x))
            idxs = self.rng.choice(len(self.buf_x), size=k, replace=False)
            for idx in idxs:
                self.model.learn_one(self.buf_x[int(idx)], self.buf_y[int(idx)])
        # Reservoir update
        self.seen += 1
        if len(self.buf_x) < self.buffer_size:
            self.buf_x.append(x.copy())
            self.buf_y.append(int(y))
        else:
            j = int(self.rng.integers(0, self.seen))
            if j < self.buffer_size:
                self.buf_x[j] = x.copy()
                self.buf_y[j] = int(y)

    def memory_bytes(self) -> int:
        return self.model.memory_bytes() + len(self.buf_x) * (self.n_features * 8 + 8)


class AGEMSGD:
    """A-GEM (Chaudhry et al., ICLR 2019) gradient projection on online linear SGD."""

    def __init__(
        self,
        n_features: int,
        lr: float = 0.2,
        l2: float = 1e-4,
        buffer_size: int = 64,
        ref_batch: int = 8,
        seed: int = 0,
    ) -> None:
        self.n_features = n_features
        self.model = OnlineLinearSGD(n_features, n_classes=2, lr=lr, l2=l2)
        self.buffer_size = int(buffer_size)
        self.ref_batch = int(ref_batch)
        self.rng = np.random.default_rng(seed)
        self.buf_x: list[np.ndarray] = []
        self.buf_y: list[int] = []
        self.seen = 0

    def predict_one(self, x: np.ndarray) -> int:
        return self.model.predict_one(x)

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba_one(x)

    def _grad_binary(self, z_x: np.ndarray, y: int) -> tuple[np.ndarray, float]:
        logit = float(np.clip(np.dot(self.model.w, z_x) + self.model.b, -30.0, 30.0))
        p1 = 1.0 / (1.0 + math.exp(-logit))
        err = p1 - float(y)
        return err * z_x + self.model.l2 * self.model.w, err

    def learn_one(self, x: np.ndarray, y: int) -> None:
        x = np.asarray(x, dtype=np.float64)
        z_x = self.model._prep(x, update_scaler=True)
        gw, gb = self._grad_binary(z_x, int(y))

        if len(self.buf_x) >= 2:
            k = min(self.ref_batch, len(self.buf_x))
            idxs = self.rng.choice(len(self.buf_x), size=k, replace=False)
            rw = np.zeros_like(gw)
            rb = 0.0
            for idx in idxs:
                rz = self.model._prep(self.buf_x[int(idx)], update_scaler=False)
                g_i, b_i = self._grad_binary(rz, self.buf_y[int(idx)])
                rw += g_i
                rb += b_i
            rw /= k
            rb /= k
            dot = float(np.dot(gw, rw) + gb * rb)
            if dot < 0.0:
                denom = float(np.dot(rw, rw) + rb * rb) + 1e-12
                scale = dot / denom
                gw = gw - scale * rw
                gb = gb - scale * rb

        self.model.w -= self.model.lr * gw
        self.model.b -= self.model.lr * gb
        self.model.n_updates += 1

        # Reservoir update
        self.seen += 1
        if len(self.buf_x) < self.buffer_size:
            self.buf_x.append(x.copy())
            self.buf_y.append(int(y))
        else:
            j = int(self.rng.integers(0, self.seen))
            if j < self.buffer_size:
                self.buf_x[j] = x.copy()
                self.buf_y[j] = int(y)

    def memory_bytes(self) -> int:
        return self.model.memory_bytes() + len(self.buf_x) * (self.n_features * 8 + 8)


class DERPlusPlusSGD:
    """DER++ (Buzzega et al., NeurIPS 2020) combining label replay + dark-knowledge logit MSE.
    Explicitly accounts for stored logits in memory_bytes()!"""

    def __init__(
        self,
        n_features: int,
        lr: float = 0.2,
        l2: float = 1e-4,
        buffer_size: int = 56,
        alpha_logit: float = 0.1,
        beta_label: float = 0.5,
        replay_batch: int = 2,
        seed: int = 0,
    ) -> None:
        self.n_features = n_features
        self.model = OnlineLinearSGD(n_features, n_classes=2, lr=lr, l2=l2)
        self.buffer_size = int(buffer_size)
        self.alpha_logit = float(alpha_logit)
        self.beta_label = float(beta_label)
        self.replay_batch = int(replay_batch)
        self.rng = np.random.default_rng(seed)
        self.buf_x: list[np.ndarray] = []
        self.buf_y: list[int] = []
        self.buf_logit: list[float] = []
        self.seen = 0

    def predict_one(self, x: np.ndarray) -> int:
        return self.model.predict_one(x)

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba_one(x)

    def learn_one(self, x: np.ndarray, y: int) -> None:
        x = np.asarray(x, dtype=np.float64)
        z_x = self.model._prep(x, update_scaler=True)
        cur_logit = float(np.clip(np.dot(self.model.w, z_x) + self.model.b, -30.0, 30.0))
        p1 = 1.0 / (1.0 + math.exp(-cur_logit))
        err = p1 - float(y)
        gw = err * z_x + self.model.l2 * self.model.w
        gb = err

        if self.buf_x:
            k = min(self.replay_batch, len(self.buf_x))
            idxs = self.rng.choice(len(self.buf_x), size=k, replace=False)
            for idx in idxs:
                rz = self.model._prep(self.buf_x[int(idx)], update_scaler=False)
                r_logit = float(np.clip(np.dot(self.model.w, rz) + self.model.b, -30.0, 30.0))
                r_p1 = 1.0 / (1.0 + math.exp(-r_logit))
                # Logit distillation MSE gradient + label CE gradient
                d_logit = 2.0 * self.alpha_logit * (r_logit - self.buf_logit[int(idx)]) / k
                d_label = self.beta_label * (r_p1 - float(self.buf_y[int(idx)])) / k
                gw += (d_logit + d_label) * rz
                gb += d_logit + d_label

        self.model.w -= self.model.lr * gw
        self.model.b -= self.model.lr * gb
        self.model.n_updates += 1

        # Reservoir update storing (x, y, logit)
        self.seen += 1
        if len(self.buf_x) < self.buffer_size:
            self.buf_x.append(x.copy())
            self.buf_y.append(int(y))
            self.buf_logit.append(cur_logit)
        else:
            j = int(self.rng.integers(0, self.seen))
            if j < self.buffer_size:
                self.buf_x[j] = x.copy()
                self.buf_y[j] = int(y)
                self.buf_logit[j] = cur_logit

    def memory_bytes(self) -> int:
        # Explicitly includes stored float64 logits (+8 bytes per slot)!
        return self.model.memory_bytes() + len(self.buf_x) * (self.n_features * 8 + 16)
