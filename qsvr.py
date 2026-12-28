"""VeriBORN v2.0 Core: Quarantine-Shadow Verified Rollback (QSVR) for Online Learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from scipy.stats import binomtest

from .models import OnlineLinearSGD


@dataclass
class QSVRConfig:
    """Explicit hyperparameters for QSVR (pre-registered)."""

    n_features: int
    n_classes: int = 2
    lr: float = 0.2
    shadow_lr: float = 0.35
    l2: float = 1e-4
    # Shift trigger (rolling EWMA error spike over baseline)
    ewma_alpha: float = 0.15
    baseline_alpha: float = 0.01
    trigger_margin: float = 0.18
    min_warmup: int = 30
    # Quarantine & Shadow settings
    quarantine_window: int = 40
    shadow_epochs: int = 3
    # Oracle-budgeted sequential verification
    max_oracle_budget: int = 100
    queries_per_check: int = 12
    alpha_sig: float = 0.05
    cooldown_steps: int = 15
    # Evolving trust-scored anchor bank + frozen clean reserve
    frozen_reserve_size: int = 16
    evolving_anchor_cap: int = 48
    anchor_trust_decay: float = 0.85


@dataclass
class QSVRStepLog:
    """Per-step transparent telemetry (no silent side effects)."""

    y_pred: int
    mode: str
    event: str  # "none", "enter_quarantine", "promoted_drift", "rollback_poison", "alert_hold"
    oracle_queries_used: int


class QSVRClassifier:
    """Quarantine-Shadow Verified Rollback (VeriBORN v2.0).

    Separates genuine concept drift from online data poisoning using:
      1. Protected incumbent model (frozen during suspected shifts).
      2. Quarantine buffer staging suspected stream points.
      3. Shadow model trained on quarantined data.
      4. Active oracle querying strictly on high-leverage disagreement points
         (where incumbent != shadow), tested via exact one-sided binomial test.
      5. Evolving trust-scored anchor bank + tiny frozen clean reserve.
    """

    def __init__(self, config: QSVRConfig, seed: int = 0) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(seed)
        self.incumbent = OnlineLinearSGD(
            n_features=config.n_features,
            n_classes=config.n_classes,
            lr=config.lr,
            l2=config.l2,
            standardize=True,
        )
        self.shadow: Optional[OnlineLinearSGD] = None
        self.mode: str = "NORMAL"  # "NORMAL" or "QUARANTINE"
        self.quarantine_x: list[np.ndarray] = []
        self.quarantine_y_stream: list[int] = []
        self.quarantine_oracle_y: list[Optional[int]] = []

        # Shift detector state (rolling EWMA error vs slow baseline)
        self.step: int = 0
        self.fast_err: float = 0.0
        self.base_err: float = 0.0
        self.cooldown: int = 0

        # Oracle & event counters
        self.oracle_queries: int = 0
        self.n_promotions: int = 0
        self.n_rollbacks: int = 0
        self.n_alerts: int = 0

        # Frozen clean reserve A_0 + evolving trust-scored anchor bank A
        self.frozen_reserve: list[tuple[np.ndarray, int]] = []
        self.evolving_anchors: list[tuple[np.ndarray, int, float, int]] = []

    def predict_one(self, x: np.ndarray) -> int:
        return self.incumbent.predict_one(x)

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        return self.incumbent.predict_proba_one(x)

    def _add_evolving_anchor(self, x: np.ndarray, y_true: int) -> None:
        self.evolving_anchors.append((x.copy(), int(y_true), 1.0, self.step))
        if len(self.evolving_anchors) > self.cfg.evolving_anchor_cap:
            # Evict lowest-trust (oldest tie-break) anchor
            self.evolving_anchors.sort(key=lambda item: (item[2], item[3]))
            self.evolving_anchors.pop(0)

    def _decay_anchors(self) -> None:
        self.evolving_anchors = [
            (x, y, trust * self.cfg.anchor_trust_decay, born)
            for (x, y, trust, born) in self.evolving_anchors
        ]

    def _enter_quarantine(self, x: np.ndarray, y_stream: int) -> None:
        self.mode = "QUARANTINE"
        self.quarantine_x = [x.copy()]
        self.quarantine_y_stream = [int(y_stream)]
        # Fresh shadow model sharing current online feature scale for fast adaptation
        self.shadow = OnlineLinearSGD(
            n_features=self.cfg.n_features,
            n_classes=self.cfg.n_classes,
            lr=self.cfg.shadow_lr,
            l2=self.cfg.l2,
            standardize=True,
        )
        if self.incumbent.scaler is not None and self.shadow.scaler is not None:
            self.shadow.scaler.count = self.incumbent.scaler.count
            self.shadow.scaler.mean = self.incumbent.scaler.mean.copy()
            self.shadow.scaler.m2 = self.incumbent.scaler.m2.copy()
        self.shadow.learn_one(x, int(y_stream))

    def _verify_quarantine(self, oracle_fn: Callable[[np.ndarray, int], int]) -> str:
        assert self.shadow is not None
        # Extra passes on quarantined buffer so shadow converges cleanly on candidate concept
        n_q = len(self.quarantine_x)
        for _ in range(max(0, self.cfg.shadow_epochs - 1)):
            order = self.rng.permutation(n_q)
            for idx in order:
                self.shadow.learn_one(self.quarantine_x[idx], self.quarantine_y_stream[idx])

        # Select high-leverage disagreement points where incumbent != shadow
        disagree_indices = [
            i
            for i in range(n_q)
            if self.incumbent.predict_one(self.quarantine_x[i])
            != self.shadow.predict_one(self.quarantine_x[i])
        ]
        # Fallback to recent points if models agree everywhere
        candidate_indices = disagree_indices if disagree_indices else list(range(n_q))
        self.rng.shuffle(candidate_indices)

        budget_left = self.cfg.max_oracle_budget - self.oracle_queries
        k_query = min(self.cfg.queries_per_check, len(candidate_indices), budget_left)
        if k_query <= 0:
            self.n_alerts += 1
            self._clear_quarantine()
            self.cooldown = self.cfg.cooldown_steps
            return "alert_hold"

        n_shd_wins = 0
        n_inc_wins = 0
        verified_batch: list[tuple[np.ndarray, int]] = []

        for idx in candidate_indices[:k_query]:
            x_i = self.quarantine_x[idx]
            y_true = int(oracle_fn(x_i, idx))
            self.oracle_queries += 1
            verified_batch.append((x_i, y_true))
            p_shd = self.shadow.predict_one(x_i)
            p_inc = self.incumbent.predict_one(x_i)
            if p_shd == y_true and p_inc != y_true:
                n_shd_wins += 1
            elif p_inc == y_true and p_shd != y_true:
                n_inc_wins += 1

        n_eff = n_shd_wins + n_inc_wins
        if n_eff == 0:
            self.n_alerts += 1
            self._clear_quarantine()
            self.cooldown = self.cfg.cooldown_steps
            return "alert_hold"

        # Exact one-sided binomial test on disagreement wins
        p_drift = float(binomtest(n_shd_wins, n_eff, 0.5, alternative="greater").pvalue)
        p_poison = float(binomtest(n_inc_wins, n_eff, 0.5, alternative="greater").pvalue)

        if p_drift <= self.cfg.alpha_sig and n_shd_wins > n_inc_wins:
            # VERIFIED PROMOTION: genuine concept drift confirmed!
            self.incumbent = self.shadow
            # Fine-tune incumbent briefly on oracle-verified points
            for x_v, y_v in verified_batch:
                self.incumbent.learn_one(x_v, y_v)
            self._decay_anchors()
            for x_v, y_v in verified_batch:
                self._add_evolving_anchor(x_v, y_v)
            self.n_promotions += 1
            self.fast_err = self.base_err
            self._clear_quarantine()
            self.cooldown = self.cfg.cooldown_steps
            return "promoted_drift"

        if p_poison <= self.cfg.alpha_sig and n_inc_wins > n_shd_wins:
            # VERIFIED ROLLBACK: poisoning confirmed; discard shadow, keep live incumbent intact!
            self.n_rollbacks += 1
            self.fast_err = self.base_err
            self._clear_quarantine()
            self.cooldown = self.cfg.cooldown_steps
            return "rollback_poison"

        # Inconclusive: safe HOLD
        self.n_alerts += 1
        self._clear_quarantine()
        self.cooldown = self.cfg.cooldown_steps
        return "alert_hold"

    def _clear_quarantine(self) -> None:
        self.mode = "NORMAL"
        self.shadow = None
        self.quarantine_x = []
        self.quarantine_y_stream = []

    def learn_one(
        self,
        x: np.ndarray,
        y_stream: int,
        oracle_fn: Optional[Callable[[np.ndarray, int], int]] = None,
    ) -> QSVRStepLog:
        """Strict prequential step: predict first, then update / quarantine / verify."""
        x = np.asarray(x, dtype=np.float64)
        y_pred = self.predict_one(x)
        err = 1.0 if y_pred != int(y_stream) else 0.0
        self.step += 1
        event = "none"

        # Populate tiny frozen clean reserve during initial clean warmup
        if self.step <= self.cfg.min_warmup and len(self.frozen_reserve) < self.cfg.frozen_reserve_size:
            self.frozen_reserve.append((x.copy(), int(y_stream)))

        if self.mode == "NORMAL":
            if self.step == 1:
                self.fast_err = err
                self.base_err = err
            else:
                self.fast_err = (1.0 - self.cfg.ewma_alpha) * self.fast_err + self.cfg.ewma_alpha * err
                if self.step <= self.cfg.min_warmup:
                    self.base_err = (1.0 - 0.1) * self.base_err + 0.1 * err
                else:
                    self.base_err = (
                        (1.0 - self.cfg.baseline_alpha) * self.base_err + self.cfg.baseline_alpha * err
                    )

            if self.cooldown > 0:
                self.cooldown -= 1

            # Trigger quarantine if sharp error spike exceeds baseline + margin
            if (
                self.step > self.cfg.min_warmup
                and self.cooldown == 0
                and (self.fast_err - self.base_err) >= self.cfg.trigger_margin
                and oracle_fn is not None
            ):
                self._enter_quarantine(x, int(y_stream))
                event = "enter_quarantine"
            else:
                self.incumbent.learn_one(x, int(y_stream))
        else:
            # QUARANTINE mode: protect incumbent, train shadow on quarantined points
            self.quarantine_x.append(x.copy())
            self.quarantine_y_stream.append(int(y_stream))
            assert self.shadow is not None
            self.shadow.learn_one(x, int(y_stream))
            if len(self.quarantine_x) >= self.cfg.quarantine_window:
                assert oracle_fn is not None
                event = self._verify_quarantine(oracle_fn)

        return QSVRStepLog(
            y_pred=y_pred,
            mode=self.mode,
            event=event,
            oracle_queries_used=self.oracle_queries,
        )

    def memory_bytes(self) -> int:
        total = self.incumbent.memory_bytes()
        if self.shadow is not None:
            total += self.shadow.memory_bytes()
        q_bytes = len(self.quarantine_x) * (self.cfg.n_features * 8 + 8)
        f_bytes = len(self.frozen_reserve) * (self.cfg.n_features * 8 + 8)
        e_bytes = len(self.evolving_anchors) * (self.cfg.n_features * 8 + 24)
        return int(total + q_bytes + f_bytes + e_bytes)
