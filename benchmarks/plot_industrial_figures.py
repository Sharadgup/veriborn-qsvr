"""Generate publication-grade 300-DPI benchmark figures and CSV summary directly from industrial_50k_results.json."""

import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JSON_PATH = os.path.join(BASE_DIR, "benchmarks", "industrial_50k_results.json")
CSV_PATH = os.path.join(BASE_DIR, "benchmarks", "industrial_50k_summary.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

with open(JSON_PATH, "r") as f:
    data = json.load(f)

scenarios = data["scenarios"]
ood = data["ood"]

# 1. Export clean CSV summary directly from verified JSON
csv_cols = [
    "scenario", "method", "tuned_lr", "overall_acc_pct", "overall_ci95_pct",
    "cohen_kappa", "post_drift_acc_pct", "during_attack_acc_pct",
    "us_per_step", "events_per_sec", "flops_per_step", "sram_bytes",
    "oracle_pct", "rollbacks", "promotions",
]
with open(CSV_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(csv_cols)
    for sc_name, methods in scenarios.items():
        for m_name, v in methods.items():
            w.writerow([
                sc_name, m_name, v["lr"],
                round(v["overall_acc"] * 100, 3), round(v["overall_ci95"] * 100, 3),
                round(v["kappa"], 4), round(v["post_drift_acc"] * 100, 3),
                round(v["during_attack_acc"] * 100, 3),
                round(v["us_per_step"], 4), round(v["events_per_sec"], 1),
                round(v["flops_per_step"], 1), int(v["sram_bytes"]),
                round(v["oracle_pct"], 4), round(v["rollbacks"], 2), round(v["promotions"], 2),
            ])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Palette (accessible, publication-grade)
COLORS = {
    "TunedSGD": "#64748b",
    "ADWIN+Reset": "#94a3b8",
    "ReservoirER": "#f59e0b",
    "DER++": "#d97706",
    "QSVR(B=0_Fail)": "#ef4444",
    "QSVR(1%,ep=1)": "#0f766e",
    "QSVR(1%,ep=3)": "#14b8a6",
}

# --- Figure 1: Attack Accuracy (3 Poisoned Scenarios) + Clean Drift Overall Accuracy ---
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]})

poison_scs = ["SEA_50K_Interleaved", "Hyperplane_50K_StealthTrigger", "HighDim54_50K_Imbalanced"]
poison_labels = ["SEA-50K\n(Burst 90%)", "Hyperplane-50K\n(Stealth 12% → 85%)", "HighDim54-50K\n(Imbalanced 90%)"]
plot_methods = ["TunedSGD", "ADWIN+Reset", "ReservoirER", "DER++", "QSVR(B=0_Fail)", "QSVR(1%,ep=1)"]
short_names = {
    "TunedSGD": "TunedSGD",
    "ADWIN+Reset": "ADWIN+Reset",
    "ReservoirER": "ReservoirER",
    "DER++": "DER++",
    "QSVR(B=0_Fail)": "QSVR (B=0 Fail)",
    "QSVR(1%,ep=1)": "QSVR v2.2 (1%, ep=1)",
}

ax = axes[0]
x = np.arange(len(poison_scs))
width = 0.13
for idx, m in enumerate(plot_methods):
    vals = [scenarios[sc][m]["during_attack_acc"] * 100 for sc in poison_scs]
    offset = (idx - (len(plot_methods) - 1) / 2.0) * width
    bars = ax.bar(x + offset, vals, width, label=short_names[m], color=COLORS[m], edgecolor="white", linewidth=0.6)
    if m == "QSVR(1%,ep=1)":
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color="#0f766e")

ax.set_ylabel("Accuracy During Poisoning Attack (%)", fontsize=10.5, fontweight="bold")
ax.set_title("A. Poisoning Resilience (50,000 Steps × 30 Unseen Seeds)", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xticks(x)
ax.set_xticklabels(poison_labels, fontsize=9.5)
ax.set_ylim(0, 108)
ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5, ncol=2, loc="upper left")

# Right panel: CleanDrift_50K_NoPoison Overall Accuracy (Opportunity-Cost Check)
ax2 = axes[1]
clean_methods = ["TunedSGD", "ADWIN+Reset", "ReservoirER", "DER++", "QSVR(1%,ep=1)"]
clean_vals = [scenarios["CleanDrift_50K_NoPoison"][m]["overall_acc"] * 100 for m in clean_methods]
clean_errs = [scenarios["CleanDrift_50K_NoPoison"][m]["overall_ci95"] * 100 for m in clean_methods]
y_pos = np.arange(len(clean_methods))
bars2 = ax2.barh(y_pos, clean_vals, xerr=clean_errs, color=[COLORS[m] for m in clean_methods],
                 edgecolor="white", height=0.58, capsize=3)
ax2.set_yticks(y_pos)
ax2.set_yticklabels([short_names[m] for m in clean_methods], fontsize=9)
ax2.set_xlabel("Overall Accuracy (%)", fontsize=10.5, fontweight="bold")
ax2.set_title("B. Clean Drift (0% Poison)\nOpportunity-Cost Check", fontsize=11.5, fontweight="bold", pad=10)
ax2.set_xlim(65, 103)
for b, v in zip(bars2, clean_vals):
    ax2.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")

fig.suptitle("VeriBORN v2.2 (QSVR) — 6,000,000-Event Industrial Benchmark (C++17 Zero-Malloc Arena)",
             fontsize=13, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join(FIG_DIR, "fig1_attack_and_clean_drift.png"), dpi=300)
plt.close()

# --- Figure 2: Hardware Efficiency (Throughput, FLOPs Parity, SRAM, Oracle Budget) ---
fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
all_scs = ["SEA_50K_Interleaved", "Hyperplane_50K_StealthTrigger", "HighDim54_50K_Imbalanced", "CleanDrift_50K_NoPoison"]
sc_short = ["SEA-50K\n(d=3)", "Hyperplane\n(d=10)", "HighDim54\n(d=54)", "CleanDrift\n(d=10)"]
x4 = np.arange(len(all_scs))

# 2A: Throughput (M events/s)
ax = axes[0, 0]
q_thr = [scenarios[s]["QSVR(1%,ep=1)"]["events_per_sec"] / 1e6 for s in all_scs]
adw_thr = [scenarios[s]["ADWIN+Reset"]["events_per_sec"] / 1e6 for s in all_scs]
der_thr = [scenarios[s]["DER++"]["events_per_sec"] / 1e6 for s in all_scs]
w = 0.25
ax.bar(x4 - w, q_thr, w, label="QSVR v2.2 (1%, ep=1)", color="#0f766e")
ax.bar(x4, adw_thr, w, label="ADWIN+Reset", color="#94a3b8")
ax.bar(x4 + w, der_thr, w, label="DER++", color="#d97706")
for i, v in enumerate(q_thr):
    ax.text(i - w, v + 0.08, f"{v:.2f}M", ha="center", fontsize=8, fontweight="bold", color="#0f766e")
ax.set_ylabel("Throughput (Million events/sec)", fontweight="bold")
ax.set_title("A. Native C++17 Single-Core Throughput", fontweight="bold")
ax.set_xticks(x4); ax.set_xticklabels(sc_short)
ax.set_ylim(0, max(q_thr + adw_thr + der_thr) * 1.2)
ax.legend(fontsize=8.5)

# 2B: Model-only FLOPs/event ratio vs TunedSGD (excludes sliding-window detector scans)
ax = axes[0, 1]
q_ratio = [scenarios[s]["QSVR(1%,ep=1)"]["flops_per_step"] / scenarios[s]["TunedSGD"]["flops_per_step"] for s in all_scs]
der_ratio = [scenarios[s]["DER++"]["flops_per_step"] / scenarios[s]["TunedSGD"]["flops_per_step"] for s in all_scs]
er_ratio = [scenarios[s]["ReservoirER"]["flops_per_step"] / scenarios[s]["TunedSGD"]["flops_per_step"] for s in all_scs]
ax.bar(x4 - w, q_ratio, w, label="QSVR v2.2 (ep=1)", color="#0f766e")
ax.bar(x4, der_ratio, w, label="DER++", color="#d97706")
ax.bar(x4 + w, er_ratio, w, label="ReservoirER", color="#f59e0b")
ax.axhline(1.0, color="#334155", linestyle="--", linewidth=1.2, label="TunedSGD Parity (1.0×)")
for i, v in enumerate(q_ratio):
    ax.text(i - w, v + 0.06, f"{v:.2f}×", ha="center", fontsize=8, fontweight="bold", color="#0f766e")
ax.set_ylabel("Model-Only FLOPs / Event (vs. TunedSGD)", fontweight="bold")
ax.set_title("B. Model-Only FLOP Ratio (Excl. Detector Scans)", fontweight="bold")
ax.set_xticks(x4); ax.set_xticklabels(sc_short)
ax.set_ylim(0, 2.85)
ax.legend(fontsize=8)

# 2C: Exact Active SRAM Footprint (KB)
ax = axes[1, 0]
q_kb = [scenarios[s]["QSVR(1%,ep=1)"]["sram_bytes"] / 1024.0 for s in all_scs]
bars_kb = ax.bar(x4, q_kb, 0.45, color="#0284c7", edgecolor="white")
for b, v in zip(bars_kb, q_kb):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f} KB", ha="center", fontsize=9, fontweight="bold", color="#0369a1")
ax.set_ylabel("Active Arena SRAM (KB)", fontweight="bold")
ax.set_title("C. Zero-Malloc Fixed-Arena Memory Footprint", fontweight="bold")
ax.set_xticks(x4); ax.set_xticklabels(sc_short)
ax.set_ylim(0, max(q_kb) * 1.22)

# 2D: Actual Oracle Budget Used (%) vs 1.0% Ceiling
ax = axes[1, 1]
q_ora = [scenarios[s]["QSVR(1%,ep=1)"]["oracle_pct"] for s in all_scs]
bars_ora = ax.bar(x4, q_ora, 0.45, color="#0f766e", edgecolor="white", label="Actual Oracle Queries Used")
ax.axhline(1.0, color="#ef4444", linestyle="--", linewidth=1.3, label="Allowed Budget Cap (1.00%)")
for b, v in zip(bars_ora, q_ora):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}%", ha="center", fontsize=9, fontweight="bold", color="#0f766e")
ax.set_ylabel("Oracle Queries (% of 50,000 Stream)", fontweight="bold")
ax.set_title("D. Actual Oracle Budget Consumption (5×–20× Under Cap)", fontweight="bold")
ax.set_xticks(x4); ax.set_xticklabels(sc_short)
ax.set_ylim(0, 1.18)
ax.legend(fontsize=8.5, loc="upper right")

fig.suptitle("VeriBORN v2.2 Hardware Efficiency, SRAM Footprint & Oracle Economy", fontsize=13, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(FIG_DIR, "fig2_hardware_and_oracle_efficiency.png"), dpi=300)
plt.close()

# --- Figure 3: Dual Near + Far OOD Ablation (30 Test Seeds) ---
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
ood_names = ["EuclideanOOD", "L2KNNOOD", "RelativeMahalanobisOOD", "DualMahalanobisOOD"]
ood_labels = ["Euclidean\n(v1.0)", "L2-kNN\n(Sun et al.)", "Relative MD\n(Ren et al.)", "Dual MD\n(VeriBORN v2)"]
xo = np.arange(len(ood_names))
w2 = 0.34

# 3A: AUROC
ax = axes[0]
near_auc = [ood[n]["near_auc"][0] for n in ood_names]
near_ci = [ood[n]["near_auc"][1] for n in ood_names]
far_auc = [ood[n]["far_auc"][0] for n in ood_names]
far_ci = [ood[n]["far_auc"][1] for n in ood_names]
b1 = ax.bar(xo - w2/2, near_auc, w2, yerr=near_ci, label="Near-OOD AUROC", color="#0284c7", capsize=3)
b2 = ax.bar(xo + w2/2, far_auc, w2, yerr=far_ci, label="Far-OOD AUROC", color="#0f766e", capsize=3)
for b, v in zip(b1, near_auc):
    ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
for b, v in zip(b2, far_auc):
    ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_ylabel("AUROC (Higher is Better)", fontweight="bold")
ax.set_title("A. Near-OOD vs Far-OOD AUROC (30 Seeds)", fontweight="bold")
ax.set_xticks(xo); ax.set_xticklabels(ood_labels, fontsize=9)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=8.5)

# 3B: FPR@95
ax = axes[1]
near_fpr = [ood[n]["near_fpr95"][0] * 100 for n in ood_names]
far_fpr = [ood[n]["far_fpr95"][0] * 100 for n in ood_names]
b3 = ax.bar(xo - w2/2, near_fpr, w2, label="Near-OOD FPR@95", color="#f97316")
b4 = ax.bar(xo + w2/2, far_fpr, w2, label="Far-OOD FPR@95", color="#ef4444")
for b, v in zip(b3, near_fpr):
    ax.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
for b, v in zip(b4, far_fpr):
    ax.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
ax.set_ylabel("FPR@95% TPR (Lower is Better, %)", fontweight="bold")
ax.set_title("B. False Positive Rate at 95% Recall", fontweight="bold")
ax.set_xticks(xo); ax.set_xticklabels(ood_labels, fontsize=9)
ax.set_ylim(0, 115)
ax.legend(fontsize=8.5)

fig.suptitle("DualMahalanobisOOD Solves Near-OOD & Far-OOD Simultaneously", fontsize=12.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join(FIG_DIR, "fig3_dual_ood_ablation.png"), dpi=300)
plt.close()

# --- Figure 4: Equal-Compute Ablation (ep=1 vs ep=3) & Overall Accuracy Comparison ---
fig, ax = plt.subplots(figsize=(10.5, 4.8))
ep_methods = ["TunedSGD", "ADWIN+Reset", "DER++", "QSVR(B=0_Fail)", "QSVR(1%,ep=1)", "QSVR(1%,ep=3)"]
ep_labels = {
    "TunedSGD": "TunedSGD",
    "ADWIN+Reset": "ADWIN+Reset",
    "DER++": "DER++",
    "QSVR(B=0_Fail)": "QSVR (B=0 Fail)",
    "QSVR(1%,ep=1)": "QSVR v2.2 (ep=1)",
    "QSVR(1%,ep=3)": "QSVR v2.2 (ep=3)",
}
w3 = 0.13
for idx, m in enumerate(ep_methods):
    vals = [scenarios[s][m]["overall_acc"] * 100 for s in all_scs]
    offset = (idx - (len(ep_methods) - 1) / 2.0) * w3
    bars = ax.bar(x4 + offset, vals, w3, label=ep_labels[m], color=COLORS[m], edgecolor="white", linewidth=0.5)
    if m == "QSVR(1%,ep=1)":
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#0f766e")

ax.set_ylabel("Overall Accuracy Across 50,000 Steps (%)", fontweight="bold")
ax.set_title("Overall Stream Accuracy & Strict Equal-Compute Verification (ep=1 vs ep=3)", fontsize=11.5, fontweight="bold")
ax.set_xticks(x4); ax.set_xticklabels(sc_short, fontsize=9.5)
ax.set_ylim(65, 102)
ax.legend(ncol=3, fontsize=8.5, loc="lower right", frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig4_overall_and_compute_ablation.png"), dpi=300)
plt.close()

print("Generated 4 figures in figures/ and CSV summary in benchmarks/industrial_50k_summary.csv")
