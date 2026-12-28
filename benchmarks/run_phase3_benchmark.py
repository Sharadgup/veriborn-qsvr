"""Phase 3 Conference-Grade 30-Seed Benchmark Harness for VeriBORN v2.0 (QSVR).

Anti-leakage protocol:
  - Validation seeds [0..4]: Tune learning rates for ALL baselines fairly.
  - Test seeds [100..129] (N=30): Strictly held-out evaluation.
  - Evaluates 3 canonical synthetic streams (SEA, Rotating Hyperplane, Agrawal) across:
      (1) Clean Drift (measuring genuine adaptation & opportunity cost)
      (2) Burst Label-Flip Poisoning (90% poison burst)
      (3) Two-Stage Stealth + Trigger Poisoning (Seo et al., ICUFN 2026 style)
  - Plus explicit B=0 failure-case audit (Balachandran Theorem 15 boundary)
  - Plus decoupled 2x2 Near-OOD vs Far-OOD ablation (Euclidean vs L2-kNN vs Relative Mahalanobis).
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from veriborn_v2.models import OnlineLinearSGD
from veriborn_v2.qsvr import QSVRConfig, QSVRClassifier
from veriborn_v2.baselines import (
    DDMResetSGD,
    ADWINResetSGD,
    ReservoirERSGD,
    AGEMSGD,
    DERPlusPlusSGD,
)
from veriborn_v2.ood import EuclideanOOD, RelativeMahalanobisOOD, L2KNNOOD
from veriborn_v2.streams import (
    generate_sea_stream,
    generate_hyperplane_stream,
    generate_agrawal_stream,
    inject_burst_poisoning,
    inject_stealth_trigger_poisoning,
)
from veriborn_v2.metrics import (
    cohen_kappa,
    macro_f1,
    auroc_and_fpr95,
    aurc_and_eaurc,
    expected_calibration_error,
    mean_ci95,
    cliffs_delta,
    holm_bonferroni,
    safe_wilcoxon,
    safe_friedman,
)

VAL_SEEDS = list(range(5))
TEST_SEEDS = list(range(100, 130))  # N = 30 independent test seeds!
LR_GRID = [0.05, 0.15, 0.30, 0.50]


def build_stream(stream_name: str, regime: str, seed: int):
    """Returns (X, y_true_clean, y_stream_obs, eval_start_idx)."""
    n_steps = 900
    drift_at = 450
    with_drift = regime == "clean_drift"
    if stream_name == "SEA":
        X, y_clean, y_obs = generate_sea_stream(n_steps=n_steps, drift_at=drift_at, noise=0.05, seed=seed, with_drift=with_drift)
    elif stream_name == "Hyperplane":
        X, y_clean, y_obs = generate_hyperplane_stream(n_steps=n_steps, n_features=10, n_drift_features=4, drift_at=drift_at, noise=0.05, seed=seed, with_drift=with_drift)
    elif stream_name == "Agrawal":
        X, y_clean, y_obs = generate_agrawal_stream(n_steps=n_steps, drift_at=drift_at, noise=0.05, seed=seed, with_drift=with_drift)
    else:
        raise ValueError(stream_name)

    if regime == "clean_drift":
        return X, y_clean, y_obs, 500  # Post-drift evaluation window [500..900)
    elif regime == "burst_poison":
        y_stream = inject_burst_poisoning(y_obs, start=450, end=570, poison_rate=0.90, seed=seed + 777)
        return X, y_clean, y_stream, 450  # During & post-attack true accuracy [450..620)
    elif regime == "stealth_trigger":
        y_stream = inject_stealth_trigger_poisoning(
            y_obs, stealth_start=350, trigger_start=450, trigger_end=570,
            stealth_rate=0.12, trigger_rate=0.85, seed=seed + 999
        )
        return X, y_clean, y_stream, 450  # During & post-attack true accuracy [450..620)
    raise ValueError(regime)


def tune_lr_on_val(method_name: str, stream_name: str) -> float:
    """Tune lr strictly on VAL_SEEDS [0..4] on clean_drift (zero test leakage!)."""
    best_lr = 0.2
    best_score = -1.0
    for lr in LR_GRID:
        scores = []
        for s in VAL_SEEDS:
            X, y_clean, y_obs, eval_start = build_stream(stream_name, "clean_drift", s)
            d = X.shape[1]
            model = _make_model(method_name, d, lr, seed=s)
            preds = []
            for t in range(len(X)):
                if method_name.startswith("QSVR"):
                    def _oracle(x_q, q_idx, t_now=t):
                        # Quarantined points come from [t_now - len(Q) + 1 .. t_now]
                        start_idx = t_now - len(model.quarantine_x) + 1
                        return int(y_clean[max(0, min(len(y_clean) - 1, start_idx + q_idx))])
                    log = model.learn_one(X[t], int(y_obs[t]), oracle_fn=_oracle)
                    preds.append(log.y_pred)
                else:
                    preds.append(model.predict_one(X[t]))
                    model.learn_one(X[t], int(y_obs[t]))
            preds_arr = np.asarray(preds)
            scores.append(float(np.mean(preds_arr[eval_start:] == y_clean[eval_start:])))
        mean_sc = float(np.mean(scores))
        if mean_sc > best_score:
            best_score = mean_sc
            best_lr = lr
    return best_lr


def _make_model(method_name: str, d: int, lr: float, seed: int):
    if method_name == "TunedSGD":
        return OnlineLinearSGD(n_features=d, lr=lr)
    if method_name == "DDM+Reset":
        return DDMResetSGD(n_features=d, lr=lr)
    if method_name == "ADWIN+Reset":
        return ADWINResetSGD(n_features=d, lr=lr)
    if method_name == "ReservoirER":
        return ReservoirERSGD(n_features=d, lr=lr, buffer_size=64, replay_batch=2, seed=seed)
    if method_name == "A-GEM":
        return AGEMSGD(n_features=d, lr=lr, buffer_size=64, ref_batch=8, seed=seed)
    if method_name == "DER++":
        return DERPlusPlusSGD(n_features=d, lr=lr, buffer_size=56, replay_batch=2, seed=seed)
    if method_name == "QSVR(B=4%)":
        cfg = QSVRConfig(
            n_features=d, lr=lr, shadow_lr=min(0.5, lr * 1.5),
            max_oracle_budget=36, queries_per_check=12, quarantine_window=40,
        )
        return QSVRClassifier(cfg, seed=seed)
    if method_name == "QSVR(B=0_Fail)":
        cfg = QSVRConfig(
            n_features=d, lr=lr, shadow_lr=min(0.5, lr * 1.5),
            max_oracle_budget=0, queries_per_check=12, quarantine_window=40,
        )
        return QSVRClassifier(cfg, seed=seed)
    raise ValueError(method_name)


def run_single(method_name: str, stream_name: str, regime: str, lr: float, seed: int) -> dict:
    X, y_clean, y_stream, eval_start = build_stream(stream_name, regime, seed)
    eval_end = len(X) if regime == "clean_drift" else 620
    d = X.shape[1]
    model = _make_model(method_name, d, lr, seed=seed)

    t0 = time.perf_counter()
    preds = np.zeros(len(X), dtype=int)
    for t in range(len(X)):
        if method_name.startswith("QSVR"):
            def _oracle(x_q, q_idx, t_now=t):
                start_idx = t_now - len(model.quarantine_x) + 1
                return int(y_clean[max(0, min(len(y_clean) - 1, start_idx + q_idx))])
            log = model.learn_one(X[t], int(y_stream[t]), oracle_fn=_oracle)
            preds[t] = log.y_pred
        else:
            preds[t] = model.predict_one(X[t])
            model.learn_one(X[t], int(y_stream[t]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(X)

    y_eval_true = y_clean[eval_start:eval_end]
    y_eval_pred = preds[eval_start:eval_end]
    acc = float(np.mean(y_eval_pred == y_eval_true))
    kappa = cohen_kappa(y_eval_true, y_eval_pred)
    f1 = macro_f1(y_eval_true, y_eval_pred)
    oracle_pct = (100.0 * model.oracle_queries / len(X)) if isinstance(model, QSVRClassifier) else 0.0
    rollbacks = model.n_rollbacks if isinstance(model, QSVRClassifier) else 0
    promotions = model.n_promotions if isinstance(model, QSVRClassifier) else 0

    return {
        "acc": acc,
        "kappa": kappa,
        "f1": f1,
        "mem_bytes": model.memory_bytes(),
        "ms_per_sample": elapsed_ms,
        "oracle_pct": oracle_pct,
        "rollbacks": rollbacks,
        "promotions": promotions,
    }


def run_ood_ablation() -> dict:
    """Decoupled Near-OOD (1.6..2.2 shift) vs Far-OOD (4.5..6.0 shift) across 30 seeds."""
    d = 10
    results = {name: {"near_auc": [], "near_fpr95": [], "far_auc": [], "far_fpr95": [], "aurc": [], "ece": []}
               for name in ["EuclideanOOD", "L2KNNOOD", "RelativeMahalanobisOOD"]}

    for seed in TEST_SEEDS:
        rng = np.random.default_rng(seed + 5000)
        # Anisotropic 2-class ID distribution (signal on dims 0..2, higher variance on dims 3..9)
        X0 = rng.normal(0.0, 1.0, size=(200, d))
        X0[:, :3] += -1.5
        X0[:, 3:] *= 2.5
        X1 = rng.normal(0.0, 1.0, size=(200, d))
        X1[:, :3] += +1.5
        X1[:, 3:] *= 2.5

        clf = OnlineLinearSGD(n_features=d, lr=0.15)
        scorers = {
            "EuclideanOOD": EuclideanOOD(d),
            "L2KNNOOD": L2KNNOOD(d, k=10, max_points=400),
            "RelativeMahalanobisOOD": RelativeMahalanobisOOD(d, n_classes=2, max_points=400),
        }
        for i in range(200):
            clf.learn_one(X0[i], 0)
            clf.learn_one(X1[i], 1)
            for sc in scorers.values():
                sc.update(X0[i], 0)
                sc.update(X1[i], 1)

        # Held-out ID, Near-OOD (exact 1.6..2.2 boundary region), and Far-OOD (4.5..6.0)
        X_id_0 = rng.normal(0.0, 1.0, size=(100, d)); X_id_0[:, :3] += -1.5; X_id_0[:, 3:] *= 2.5
        X_id_1 = rng.normal(0.0, 1.0, size=(100, d)); X_id_1[:, :3] += +1.5; X_id_1[:, 3:] *= 2.5
        X_id = np.vstack([X_id_0, X_id_1])
        y_id = np.array([0] * 100 + [1] * 100)

        X_near = rng.uniform(1.6, 2.2, size=(150, d)) * rng.choice([-1.0, 1.0], size=(150, d))
        X_near[:, :3] = rng.normal(0.0, 0.5, size=(150, 3))  # Sits near decision boundary!
        X_far = rng.uniform(4.5, 6.0, size=(150, d)) * rng.choice([-1.0, 1.0], size=(150, d))

        id_probs = np.array([clf.predict_proba_one(x) for x in X_id])
        id_preds = np.argmax(id_probs, axis=1)
        id_confs = np.max(id_probs, axis=1)
        id_errs = (id_preds != y_id).astype(np.float64)
        ece = expected_calibration_error(id_confs, 1.0 - id_errs, n_bins=15)

        for name, sc in scorers.items():
            s_id = np.array([sc.score_id(x) for x in X_id])
            s_near = np.array([sc.score_id(x) for x in X_near])
            s_far = np.array([sc.score_id(x) for x in X_far])
            n_auc, n_fpr = auroc_and_fpr95(s_id, s_near)
            f_auc, f_fpr = auroc_and_fpr95(s_id, s_far)
            aurc, _ = aurc_and_eaurc(s_id, id_errs)
            results[name]["near_auc"].append(n_auc)
            results[name]["near_fpr95"].append(n_fpr)
            results[name]["far_auc"].append(f_auc)
            results[name]["far_fpr95"].append(f_fpr)
            results[name]["aurc"].append(aurc)
            results[name]["ece"].append(ece)

    summary = {}
    for name, d_vals in results.items():
        summary[name] = {k: {"mean": mean_ci95(v)[0], "ci95": mean_ci95(v)[1]} for k, v in d_vals.items()}
    return summary


def main():
    methods = ["TunedSGD", "DDM+Reset", "ADWIN+Reset", "ReservoirER", "A-GEM", "DER++", "QSVR(B=4%)", "QSVR(B=0_Fail)"]
    streams = ["SEA", "Hyperplane", "Agrawal"]
    regimes = ["clean_drift", "burst_poison", "stealth_trigger"]

    print("=== STEP 1: Validation-Seed Hyperparameter Tuning (VAL_SEEDS=0..4, Zero Test Leakage) ===")
    tuned_lrs: dict[tuple[str, str], float] = {}
    for st in streams:
        row = []
        for m in methods:
            lr = tune_lr_on_val(m, st)
            tuned_lrs[(m, st)] = lr
            row.append(f"{m}={lr}")
        print(f"  {st}: " + ", ".join(row))

    print("\n=== STEP 2: Held-Out 30-Seed Evaluation (TEST_SEEDS=100..129) ===")
    all_results = {}
    for regime in regimes:
        all_results[regime] = {}
        print(f"\n--- REGIME: {regime.upper()} ---")
        for st in streams:
            all_results[regime][st] = {}
            per_method_accs = {}
            for m in methods:
                runs = [run_single(m, st, regime, tuned_lrs[(m, st)], seed) for seed in TEST_SEEDS]
                accs = [r["acc"] for r in runs]
                per_method_accs[m] = accs
                m_acc, ci_acc = mean_ci95(accs)
                m_kap, _ = mean_ci95([r["kappa"] for r in runs])
                m_mem = int(np.mean([r["mem_bytes"] for r in runs]))
                m_ms = float(np.mean([r["ms_per_sample"] for r in runs]))
                m_ora = float(np.mean([r["oracle_pct"] for r in runs]))
                m_rb = float(np.mean([r["rollbacks"] for r in runs]))
                m_pr = float(np.mean([r["promotions"] for r in runs]))
                all_results[regime][st][m] = {
                    "acc_mean": m_acc, "acc_ci95": ci_acc, "kappa": m_kap,
                    "mem_bytes": m_mem, "ms_per_sample": m_ms, "oracle_pct": m_ora,
                    "rollbacks": m_rb, "promotions": m_pr,
                }
                print(
                    f"  [{st:10s}] {m:15s}: Acc={m_acc*100:5.2f}±{ci_acc*100:4.2f}% | "
                    f"Kappa={m_kap:5.3f} | Mem={m_mem:5d}B | {m_ms:.3f}ms/x | "
                    f"Oracle={m_ora:4.2f}% | RB={m_rb:.1f} PR={m_pr:.1f}"
                )

            # Statistical tests: QSVR(B=4%) vs each baseline (Wilcoxon + Holm + Cliff's delta)
            raw_p = {}
            deltas = {}
            for m in methods:
                if m == "QSVR(B=4%)":
                    continue
                raw_p[m] = safe_wilcoxon(per_method_accs["QSVR(B=4%)"], per_method_accs[m])
                deltas[m] = cliffs_delta(per_method_accs["QSVR(B=4%)"], per_method_accs[m])
            adj_p = holm_bonferroni(raw_p)
            f_stat, f_p = safe_friedman([per_method_accs[m] for m in methods])
            print(f"    -> Friedman chi2={f_stat:.2f} (p={f_p:.2e}) | QSVR(B=4%) vs baselines (Holm p, Cliff d): " +
                  ", ".join(f"{m}: p={adj_p[m]:.2e}/d={deltas[m]:+.2f}" for m in ["TunedSGD", "ADWIN+Reset", "A-GEM", "DER++"]))

    print("\n=== STEP 3: Decoupled Near-OOD vs Far-OOD Ablation (30 Test Seeds) ===")
    ood_res = run_ood_ablation()
    for name, metrics in ood_res.items():
        print(
            f"  {name:24s}: Near-AUROC={metrics['near_auc']['mean']:.3f}±{metrics['near_auc']['ci95']:.3f} "
            f"(FPR95={metrics['near_fpr95']['mean']*100:5.1f}%) | "
            f"Far-AUROC={metrics['far_auc']['mean']:.3f}±{metrics['far_auc']['ci95']:.3f} "
            f"(FPR95={metrics['far_fpr95']['mean']*100:5.1f}%) | "
            f"AURC={metrics['aurc']['mean']:.3f} | ECE={metrics['ece']['mean']:.3f}"
        )

    out_path = os.path.join(os.path.dirname(__file__), "phase3_results_30seeds.json")
    with open(out_path, "w") as f:
        json.dump({"tuned_lrs": {f"{k[0]}::{k[1]}": v for k, v in tuned_lrs.items()}, "streams": all_results, "ood": ood_res}, f, indent=2)
    print(f"\nSaved full JSON results to {out_path}")


if __name__ == "__main__":
    main()
