"""Decoupled OOD abstention filters: Static Euclidean (ablation), Relative Mahalanobis, and L2-kNN."""

from __future__ import annotations

import numpy as np


class EuclideanOOD:
    """Simple centroid Euclidean distance OOD scorer (v1.0-style baseline for ablation)."""

    def __init__(self, n_features: int) -> None:
        self.n_features = int(n_features)
        self.sum_x = np.zeros(self.n_features, dtype=np.float64)
        self.count = 0

    def update(self, x: np.ndarray, y: int | None = None) -> None:
        self.sum_x += np.asarray(x, dtype=np.float64)
        self.count += 1

    def score_id(self, x: np.ndarray) -> float:
        """Higher score = more in-distribution (negative distance)."""
        if self.count == 0:
            return 0.0
        mean = self.sum_x / self.count
        return -float(np.linalg.norm(np.asarray(x, dtype=np.float64) - mean))


class RelativeMahalanobisOOD:
    """Relative Mahalanobis Distance (Ren et al., 2021) for improved near-OOD separation.

    RMD_k(x) = MD_k(x) - MD_0(x), where MD_0 is the class-agnostic marginal Mahalanobis distance.
    Returns negative min_k RMD_k(x) so higher score = more in-distribution.
    """

    def __init__(self, n_features: int, n_classes: int = 2, reg: float = 1e-3, max_points: int = 512) -> None:
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.reg = float(reg)
        self.max_points = int(max_points)
        self._x_buf: list[np.ndarray] = []
        self._y_buf: list[int] = []
        self._dirty = True
        self._mu0 = np.zeros(self.n_features, dtype=np.float64)
        self._prec0 = np.eye(self.n_features, dtype=np.float64)
        self._class_mu: dict[int, np.ndarray] = {}
        self._prec_tied = np.eye(self.n_features, dtype=np.float64)

    def update(self, x: np.ndarray, y: int) -> None:
        self._x_buf.append(np.asarray(x, dtype=np.float64).copy())
        self._y_buf.append(int(y))
        if len(self._x_buf) > self.max_points:
            self._x_buf.pop(0)
            self._y_buf.pop(0)
        self._dirty = True

    def _refit(self) -> None:
        if len(self._x_buf) < self.n_features + 2:
            self._dirty = False
            return
        X = np.vstack(self._x_buf)
        y = np.asarray(self._y_buf, dtype=np.int64)
        self._mu0 = np.mean(X, axis=0)
        cov0 = np.cov(X, rowvar=False) + self.reg * np.eye(self.n_features)
        self._prec0 = np.linalg.pinv(cov0)

        self._class_mu = {}
        residuals = []
        for c in np.unique(y):
            Xc = X[y == c]
            if len(Xc) > 0:
                mu_c = np.mean(Xc, axis=0)
                self._class_mu[int(c)] = mu_c
                residuals.append(Xc - mu_c)
        if residuals:
            R = np.vstack(residuals)
            cov_tied = (R.T @ R) / max(len(R) - 1, 1) + self.reg * np.eye(self.n_features)
            self._prec_tied = np.linalg.pinv(cov_tied)
        self._dirty = False

    def score_id(self, x: np.ndarray) -> float:
        if self._dirty:
            self._refit()
        if not self._class_mu:
            return 0.0
        x = np.asarray(x, dtype=np.float64)
        d0 = x - self._mu0
        md0 = float(d0 @ self._prec0 @ d0)
        best_rmd = float("inf")
        for mu_c in self._class_mu.values():
            dc = x - mu_c
            md_c = float(dc @ self._prec_tied @ dc)
            rmd = md_c - md0
            if rmd < best_rmd:
                best_rmd = rmd
        return -best_rmd

    def memory_bytes(self) -> int:
        return int(len(self._x_buf) * (self.n_features * 8 + 8) + 2 * self.n_features * self.n_features * 8)


class L2KNNOOD:
    """Non-parametric kNN OOD scorer on L2-normalized features (Sun et al., ICML 2022)."""

    def __init__(self, n_features: int, k: int = 10, max_points: int = 512) -> None:
        self.n_features = int(n_features)
        self.k = int(k)
        self.max_points = int(max_points)
        self._buf: list[np.ndarray] = []

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        norm = float(np.linalg.norm(x))
        return x / norm if norm > 1e-12 else x.copy()

    def update(self, x: np.ndarray, y: int | None = None) -> None:
        self._buf.append(self._normalize(x))
        if len(self._buf) > self.max_points:
            self._buf.pop(0)

    def score_id(self, x: np.ndarray) -> float:
        """Negative distance to k-th nearest normalized neighbor (higher = more ID)."""
        if not self._buf:
            return 0.0
        z = self._normalize(x)
        mat = np.vstack(self._buf)
        dists = np.linalg.norm(mat - z, axis=1)
        k_eff = min(self.k, len(dists))
        kth = float(np.partition(dists, k_eff - 1)[k_eff - 1])
        return -kth

    def memory_bytes(self) -> int:
        return int(len(self._buf) * self.n_features * 8)
