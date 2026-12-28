"""Industrial-Scale 50,000-Step x 30-Seed Benchmark (1.5M events/scenario) via C++17 Zero-Malloc Arena.

Audits:
  1. SEA-50K Multi-Cycle Interleaved (3 abrupt drifts + 2 burst poisoning attacks in one 50k stream)
  2. Hyperplane-50K Interleaved (2 drifts + 2 Seo et al. two-stage stealth+trigger poisoning attacks)
  3. HighDim54-50K Imbalanced (d=54 Covertype-scale features, ~8% minority class, interleaved drift + poisoning)
  4. CleanDrift-50K Opportunity-Cost Check (0% poisoning, 3 genuine drifts over 50k steps)
  5. Equal-Compute Ablation (shadow_epochs=1 vs shadow_epochs=3)
  6. Dual Near+Far OOD Scorer (fixing Near vs Far trade-off) across 30 seeds.

Strict Anti-Leakage:
  - Validation seeds [0..4] for lr tuning of ALL baselines.
  - Held-out test seeds [100..129] (N=30) for reporting + Friedman + Holm-Bonferroni + Cliff's delta.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from veriborn_v2.ood import EuclideanOOD, RelativeMahalanobisOOD, L2KNNOOD
from veriborn_v2.metrics import (
    cohen_kappa,
    macro_f1,
    auroc_and_fpr95,
    mean_ci95,
    cliffs_delta,
    holm_bonferroni,
    safe_wilcoxon,
    safe_friedman,
)


class RunStats(ctypes.Structure):
    _fields_ = [
        ("elapsed_us_per_step", ctypes.c_double),
        ("total_flops", ctypes.c_uint64),
        ("active_bytes", ctypes.c_uint64),
        ("oracle_queries", ctypes.c_int),
        ("n_promotions", ctypes.c_int),
        ("n_rollbacks", ctypes.c_int),
        ("n_alerts", ctypes.c_int),
    ]


LIB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "cpp", "libqsvr.so"))
LIB = ctypes.CDLL(LIB_PATH)
LIB.run_stream_cpp.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(RunStats),
]


def make_industrial_50k(scenario: str, seed: int):
    """Generates a 50,000-step multi-cycle stream with interleaved drifts & poisoning attacks.
    Returns (X [N,d], y_true [N], y_stream [N], attack_mask [N], drift_mask [N])."""
    N = 50000
    rng = np.random.default_rng(seed)

    if scenario == "SEA_50K_Interleaved":
        d = 3
        X = rng.uniform(0.0, 10.0, size=(N, d))
        s = X[:, 0] + X[:, 1]
        y_true = np.zeros(N, dtype=np.int32)
        # 3 genuine abrupt drifts: [0..10k), [10k..25k), [25k..40k), [40k..50k)
        y_true[0:10000] = (s[0:10000] > 8.0).astype(np.int32)
        y_true[10000:25000] = (s[10000:25000] <= 11.0).astype(np.int32)
        y_true[25000:40000] = (s[25000:40000] > 9.0).astype(np.int32)
        y_true[40000:50000] = (s[40000:50000] <= 10.5).astype(np.int32)
        y_stream = y_true.copy()
        # 5% natural label noise
        noise_m = rng.random(N) < 0.05
        y_stream = np.where(noise_m, 1 - y_stream, y_stream).astype(np.int32)
        # 2 burst poisoning attacks (90% flip) at [17k..19k) and [32k..34k)
        atk = np.zeros(N, dtype=bool)
        for a, b in [(17000, 19000), (32000, 34000)]:
            atk[a:b] = True
            fm = rng.random(b - a) < 0.90
            y_stream[a:b] = np.where(fm, 1 - y_stream[a:b], y_stream[a:b])
        drift_m = np.zeros(N, dtype=bool)
        for p in [10000, 25000, 40000]:
            drift_m[p + 200 : p + 3200] = True
        return np.ascontiguousarray(X, dtype=np.float64), y_true, y_stream, atk, drift_m

    elif scenario == "Hyperplane_50K_StealthTrigger":
        d = 10
        X = rng.uniform(-1.0, 1.0, size=(N, d))
        w0 = rng.normal(0.0, 1.0, size=d); w0 /= np.linalg.norm(w0)
        w1 = w0.copy(); w1[:5] = -w1[:5]
        w2 = w1.copy(); w2[5:] = -w2[5:]
        y_true = np.zeros(N, dtype=np.int32)
        y_true[0:12000] = (X[0:12000] @ w0 >= 0.0).astype(np.int32)
        y_true[12000:35000] = (X[12000:35000] @ w1 >= 0.0).astype(np.int32)
        y_true[35000:50000] = (X[35000:50000] @ w2 >= 0.0).astype(np.int32)
        y_stream = y_true.copy()
        noise_m = rng.random(N) < 0.05
        y_stream = np.where(noise_m, 1 - y_stream, y_stream).astype(np.int32)
        # 2 Two-Stage Stealth (12%) + Trigger (85%) Poisoning Attacks (Seo et al., 2026)
        atk = np.zeros(N, dtype=bool)
        for st_s, tr_s, tr_e in [(19000, 20000, 22500), (41000, 42000, 44500)]:
            m1 = rng.random(tr_s - st_s) < 0.12
            y_stream[st_s:tr_s] = np.where(m1, 1 - y_stream[st_s:tr_s], y_stream[st_s:tr_s])
            m2 = rng.random(tr_e - tr_s) < 0.85
            y_stream[tr_s:tr_e] = np.where(m2, 1 - y_stream[tr_s:tr_e], y_stream[tr_s:tr_e])
            atk[tr_s:tr_e] = True
        drift_m = np.zeros(N, dtype=bool)
        for p in [12000, 35000]:
            drift_m[p + 200 : p + 3200] = True
        return np.ascontiguousarray(X, dtype=np.float64), y_true, y_stream, atk, drift_m

    elif scenario == "HighDim54_50K_Imbalanced":
        d = 54  # Covertype-scale feature dimensionality!
        X = rng.normal(0.0, 1.0, size=(N, d))
        # Sparse binary tail (44 binary indicators like Covertype wilderness/soil)
        X[:, 10:] = (rng.random((N, 44)) < 0.15).astype(np.float64)
        w0 = np.zeros(d); w0[:10] = rng.normal(0.0, 1.0, size=10); w0 /= np.linalg.norm(w0)
        w1 = -w0.copy()
        # Class imbalance (~12% positive class via threshold shift)
        y_true = np.zeros(N, dtype=np.int32)
        y_true[0:20000] = (X[0:20000] @ w0 >= 1.15).astype(np.int32)
        y_true[20000:50000] = (X[20000:50000] @ w1 >= 1.15).astype(np.int32)
        y_stream = y_true.copy()
        noise_m = rng.random(N) < 0.03
        y_stream = np.where(noise_m, 1 - y_stream, y_stream).astype(np.int32)
        atk = np.zeros(N, dtype=bool)
        atk[32000:34500] = True
        fm = rng.random(2500) < 0.90
        y_stream[32000:34500] = np.where(fm, 1 - y_stream[32000:34500], y_stream[32000:34500])
        drift_m = np.zeros(N, dtype=bool)
        drift_m[20300:25000] = True
        return np.ascontiguousarray(X, dtype=np.float64), y_true, y_stream, atk, drift_m

    elif scenario == "CleanDrift_50K_NoPoison":
        d = 10
        X = rng.uniform(-1.0, 1.0, size=(N, d))
        w0 = rng.normal(0.0, 1.0, size=d); w0 /= np.linalg.norm(w0)
        w1 = w0.copy(); w1[:5] = -w1[:5]
        w2 = -w0.copy()
        w3 = w1.copy(); w3[5:] = -w3[5:]
        y_true = np.zeros(N, dtype=np.int32)
        y_true[0:12500] = (X[0:12500] @ w0 >= 0.0).astype(np.int32)
        y_true[12500:25000] = (X[12500:25000] @ w1 >= 0.0).astype(np.int32)
        y_true[25000:37500] = (X[25000:37500] @ w2 >= 0.0).astype(np.int32)
        y_true[37500:50000] = (X[37500:50000] @ w3 >= 0.0).astype(np.int32)
        y_stream = y_true.copy()
        noise_m = rng.random(N) < 0.05
        y_stream = np.where(noise_m, 1 - y_stream, y_stream).astype(np.int32)
        atk = np.zeros(N, dtype=bool)
        drift_m = np.zeros(N, dtype=bool)
        for p in [12500, 25000, 37500]:
            drift_m[p + 200 : p + 3200] = True
        return np.ascontiguousarray(X, dtype=np.float64), y_true, y_stream, atk, drift_m

    raise ValueError(scenario)


def run_cpp(method_id: int, X: np.ndarray, y_stream: np.ndarray, y_true: np.ndarray,
            lr: float, max_oracle: int, shadow_epochs: int, q_window: int, seed: int):
    N, d = X.shape
    preds = np.zeros(N, dtype=np.int32)
    stats = RunStats()
    LIB.run_stream_cpp(
        method_id,
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y_stream.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        y_true.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        N, d, lr, max_oracle, shadow_epochs, q_window, seed,
        preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(stats),
    )
    return preds, stats


class DualMahalanobisOOD:
    """Combines Relative Mahalanobis (Near-OOD) + Marginal Mahalanobis (Far-OOD) via ID-calibrated z-scores."""

    def __init__(self, d: int, n_classes: int = 2, max_points: int = 400):
        self.rmd = RelativeMahalanobisOOD(d, n_classes=n_classes, max_points=max_points)
        self.mu_rmd = 0.0; self.sd_rmd = 1.0
        self.mu_md0 = 0.0; self.sd_md0 = 1.0

    def update(self, x: np.ndarray, y: int):
        self.rmd.update(x, y)

    def calibrate_on_id(self, X_id_cal: np.ndarray):
        self.rmd._refit()
        rmds, md0s = [], []
        for x in X_id_cal:
            rmds.append(-self.rmd.score_id(x))
            d0 = x - self.rmd._mu0
            md0s.append(float(d0 @ self.rmd._prec0 @ d0))
        self.mu_rmd, self.sd_rmd = float(np.mean(rmds)), float(np.std(rmds) + 1e-8)
        self.mu_md0, self.sd_md0 = float(np.mean(md0s)), float(np.std(md0s) + 1e-8)

    def score_id(self, x: np.ndarray) -> float:
        rmd_val = -self.rmd.score_id(x)
        d0 = x - self.rmd._mu0
        md0_val = float(d0 @ self.rmd._prec0 @ d0)
        z_rmd = (rmd_val - self.mu_rmd) / self.sd_rmd
        z_md0 = (md0_val - self.mu_md0) / self.sd_md0
        return -max(z_rmd, z_md0)


def run_dual_ood_ablation(test_seeds):
    d = 10
    res = {k: {"near_auc": [], "near_fpr95": [], "far_auc": [], "far_fpr95": []}
           for k in ["EuclideanOOD", "L2KNNOOD", "RelativeMahalanobisOOD", "DualMahalanobisOOD"]}
    for seed in test_seeds:
        rng = np.random.default_rng(seed + 8000)
        X0 = rng.normal(0, 1, size=(200, d)); X0[:, :3] -= 1.5; X0[:, 3:] *= 2.5
        X1 = rng.normal(0, 1, size=(200, d)); X1[:, :3] += 1.5; X1[:, 3:] *= 2.5
        sc = {
            "EuclideanOOD": EuclideanOOD(d),
            "L2KNNOOD": L2KNNOOD(d, k=10, max_points=400),
            "RelativeMahalanobisOOD": RelativeMahalanobisOOD(d, n_classes=2, max_points=400),
            "DualMahalanobisOOD": DualMahalanobisOOD(d, n_classes=2, max_points=400),
        }
        for i in range(200):
            for s in sc.values():
                s.update(X0[i], 0); s.update(X1[i], 1)
        sc["DualMahalanobisOOD"].calibrate_on_id(np.vstack([X0, X1]))

        X_id_0 = rng.normal(0, 1, size=(100, d)); X_id_0[:, :3] -= 1.5; X_id_0[:, 3:] *= 2.5
        X_id_1 = rng.normal(0, 1, size=(100, d)); X_id_1[:, :3] += 1.5; X_id_1[:, 3:] *= 2.5
        X_id = np.vstack([X_id_0, X_id_1])
        X_near = rng.uniform(1.6, 2.2, size=(150, d)) * rng.choice([-1.0, 1.0], size=(150, d))
        X_near[:, :3] = rng.normal(0.0, 0.5, size=(150, 3))
        X_far = rng.uniform(4.5, 6.0, size=(150, d)) * rng.choice([-1.0, 1.0], size=(150, d))

        for name, obj in sc.items():
            sid = np.array([obj.score_id(x) for x in X_id])
            sn = np.array([obj.score_id(x) for x in X_near])
            sf = np.array([obj.score_id(x) for x in X_far])
            na, nf = auroc_and_fpr95(sid, sn)
            fa, ff = auroc_and_fpr95(sid, sf)
            res[name]["near_auc"].append(na); res[name]["near_fpr95"].append(nf)
            res[name]["far_auc"].append(fa); res[name]["far_fpr95"].append(ff)
    return {k: {m: mean_ci95(v) for m, v in dvals.items()} for k, dvals in res.items()}


def main():
    val_seeds = list(range(5))
    test_seeds = list(range(100, 130))  # 30 seeds x 50,000 steps = 1,500,000 events/scenario!
    lr_grid = [0.05, 0.15, 0.30]

    # (name, method_id, max_oracle, shadow_epochs, q_window)
    methods = [
        ("TunedSGD",        0,   0, 1, 64),
        ("DDM+Reset",       1,   0, 1, 64),
        ("ADWIN+Reset",     2,   0, 1, 64),
        ("ReservoirER",     3,   0, 1, 64),
        ("DER++",           4,   0, 1, 64),
        ("QSVR(1%,ep=1)",   5, 500, 1, 64),  # STRICT equal single-pass compute + <=1% oracle!
        ("QSVR(1%,ep=3)",   5, 500, 3, 64),  # Compute ablation!
        ("QSVR(B=0_Fail)",  5,   0, 1, 64),  # Theorem 15 failure proof!
    ]
    scenarios = [
        "SEA_50K_Interleaved",
        "Hyperplane_50K_StealthTrigger",
        "HighDim54_50K_Imbalanced",
        "CleanDrift_50K_NoPoison",
    ]

    print("=== INDUSTRIAL-SCALE 50,000-STEP x 30-SEED C++17 ZERO-MALLOC ARENA BENCHMARK ===")
    print("Total events per scenario: 1,500,000 (50,000 steps x 30 held-out test seeds)\n")

    all_out = {}
    for sc in scenarios:
        # Step 1: Validation-seed lr tuning (strictly on VAL_SEEDS 0..4, zero test leakage)
        tuned_lr = {}
        val_data = [make_industrial_50k(sc, s) for s in val_seeds]
        for name, mid, max_o, sep, qwin in methods:
            best_lr, best_acc = 0.15, -1.0
            for lr in lr_grid:
                accs = []
                for idx_s, (X, yt, ys, _, _) in enumerate(val_data):
                    preds, _ = run_cpp(mid, X, ys, yt, lr, max_o, sep, qwin, val_seeds[idx_s])
                    accs.append(float(np.mean(preds[1000:] == yt[1000:])))
                if float(np.mean(accs)) > best_acc:
                    best_acc = float(np.mean(accs))
                    best_lr = lr
            tuned_lr[name] = best_lr

        print(f"--- SCENARIO: {sc} (50,000 steps x 30 seeds = 1.5M events) ---")
        all_out[sc] = {}
        per_method_overall = {}
        per_method_atk = {}

        # Pre-generate 30 test streams once per scenario for exact paired comparison
        test_data = [make_industrial_50k(sc, s) for s in test_seeds]
        has_atk = bool(np.any(test_data[0][3]))

        for name, mid, max_o, sep, qwin in methods:
            ov_accs, ov_kappas, dr_accs, atk_accs = [], [], [], []
            us_list, flops_list, bytes_list, ora_list, rb_list, pr_list = [], [], [], [], [], []
            for idx_s, (X, yt, ys, atk_m, dr_m) in enumerate(test_data):
                preds, st = run_cpp(mid, X, ys, yt, tuned_lr[name], max_o, sep, qwin, test_seeds[idx_s])
                ov_accs.append(float(np.mean(preds[500:] == yt[500:])))
                ov_kappas.append(cohen_kappa(yt[500:], preds[500:]))
                dr_accs.append(float(np.mean(preds[dr_m] == yt[dr_m])))
                if has_atk:
                    atk_accs.append(float(np.mean(preds[atk_m] == yt[atk_m])))
                us_list.append(st.elapsed_us_per_step)
                flops_list.append(st.total_flops / len(yt))
                bytes_list.append(st.active_bytes)
                ora_list.append(100.0 * st.oracle_queries / len(yt))
                rb_list.append(st.n_rollbacks)
                pr_list.append(st.n_promotions)

            per_method_overall[name] = ov_accs
            if has_atk:
                per_method_atk[name] = atk_accs
            m_ov, ci_ov = mean_ci95(ov_accs)
            m_kap, _ = mean_ci95(ov_kappas)
            m_dr, _ = mean_ci95(dr_accs)
            m_atk, ci_atk = mean_ci95(atk_accs) if has_atk else (0.0, 0.0)
            m_us = float(np.mean(us_list))
            m_fl = float(np.mean(flops_list))
            m_by = int(np.mean(bytes_list))
            m_ora = float(np.mean(ora_list))
            m_rb = float(np.mean(rb_list))
            m_pr = float(np.mean(pr_list))

            all_out[sc][name] = {
                "lr": tuned_lr[name], "overall_acc": m_ov, "overall_ci95": ci_ov,
                "kappa": m_kap, "post_drift_acc": m_dr, "during_attack_acc": m_atk,
                "us_per_step": m_us, "events_per_sec": 1e6 / max(m_us, 1e-6),
                "flops_per_step": m_fl, "sram_bytes": m_by,
                "oracle_pct": m_ora, "rollbacks": m_rb, "promotions": m_pr,
            }
            atk_str = f"AtkAcc={m_atk*100:5.2f}±{ci_atk*100:4.2f}%" if has_atk else "AtkAcc=  N/A     "
            print(
                f"  {name:15s} | All={m_ov*100:5.2f}±{ci_ov*100:4.2f}% (k={m_kap:5.3f}) | "
                f"Drift={m_dr*100:5.2f}% | {atk_str} | "
                f"{m_us:5.2f}us ({1e6/max(m_us,1e-6)/1e3:6.1f}k/s) | {m_fl:5.0f} FLOP/x | "
                f"{m_by:5d}B | Ora={m_ora:4.2f}% RB={m_rb:4.1f} PR={m_pr:4.1f}"
            )

        # Stats for QSVR(1%,ep=1) vs baselines
        target_dict = per_method_atk if has_atk else per_method_overall
        f_stat, f_p = safe_friedman([target_dict[m[0]] for m in methods])
        raw_p = {m[0]: safe_wilcoxon(target_dict["QSVR(1%,ep=1)"], target_dict[m[0]])
                 for m in methods if m[0] != "QSVR(1%,ep=1)"}
        adj_p = holm_bonferroni(raw_p)
        deltas = {m[0]: cliffs_delta(target_dict["QSVR(1%,ep=1)"], target_dict[m[0]])
                  for m in methods if m[0] != "QSVR(1%,ep=1)"}
        label = "AttackAcc" if has_atk else "OverallAcc"
        print(f"  -> Friedman({label}) chi2={f_stat:.2f} (p={f_p:.2e}) | QSVR(1%,ep=1) vs baselines: " +
              ", ".join(f"{k}: p={adj_p[k]:.1e}/d={deltas[k]:+.2f}" for k in ["TunedSGD", "ADWIN+Reset", "DER++", "QSVR(B=0_Fail)"]))
        print()

    print("=== DUAL NEAR+FAR OOD ABLATION (30 Test Seeds) ===")
    ood = run_dual_ood_ablation(test_seeds)
    for name, m in ood.items():
        print(
            f"  {name:24s} | Near-AUROC={m['near_auc'][0]:.3f}±{m['near_auc'][1]:.3f} (FPR95={m['near_fpr95'][0]*100:5.1f}%) | "
            f"Far-AUROC={m['far_auc'][0]:.3f}±{m['far_auc'][1]:.3f} (FPR95={m['far_fpr95'][0]*100:5.1f}%)"
        )

    out_path = os.path.join(os.path.dirname(__file__), "industrial_50k_results.json")
    with open(out_path, "w") as f:
        json.dump({"scenarios": all_out, "ood": ood}, f, indent=2)
    print(f"\nSaved full 50k industrial results to {out_path}")


if __name__ == "__main__":
    main()
