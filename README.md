# VeriBORN v2.2 (`QSVR`)

**Oracle-Budgeted Verified Rollback for Online Linear Streams Under Concept Drift and Label-Flip Poisoning**

[[https://img.shields.io/badge/Status-Pre--Registered_Benchmark_Locked-0f766e]](#)
[[https://img.shields.io/badge/Engine-C%2B%2B17_Zero--Malloc_Arena-0284c7]](#architecture)
[[https://img.shields.io/badge/Scale-6%2C000%2C000_Events_(50k%C3%9730]-334155)](#industrial-benchmark-results)
[[https://img.shields.io/badge/Author-Sharad_Gupta-475569]](#citation--related-work)

**VeriBORN v2.2 (`QSVR` — Quarantine, Shadow-Verify, Rollback)** is a reproducible continual-learning framework designed to separate **genuine concept drift** from **adversarial label-flip poisoning** under a strict oracle label budget (`≤ 1%` ceiling, `0.05% – 0.21%` actual usage). It ships with a **zero-malloc C++17 fixed-arena engine** (`6.8 KB – 69.3 KB` active SRAM, `1.67M – 3.37M events/sec` on a single CPU core) alongside a clean Python reference implementation.

---

## Key Results at a Glance

### 1. Poisoning Resilience & Clean-Drift Opportunity Cost

![Figure 1](figures/fig1_attack_and_clean_drift.png)



*Figure 1: (A) Accuracy during active poisoning attacks across three 50,000-step × 30-seed scenarios (1.5M events each) under strict single-pass compute (`ep=1`). (B) Clean-drift opportunity-cost check with 0% poisoning, showing `0.0` false rollbacks and only a `-0.54%` delta vs. unconstrained `TunedSGD`.*

### 2. Hardware Efficiency, SRAM Footprint & Oracle Economy

![Figure 2](figures/fig2_hardware_and_oracle_efficiency.png)

*Figure 2: (A) Single-core C++17 throughput (`1.67M – 3.37M events/s`). (B) FLOPs per event relative to `TunedSGD` (`0.98×` on SEA and `0.99×` on Hyperplane because `SHIELD_FROZEN` skips poisoned gradient updates). (C) Exact active fixed-arena SRAM footprint. (D) Actual oracle budget used (`0.05% – 0.21%`), well below the `1.00%` ceiling.*

### 3. Dual Near-OOD + Far-OOD Ablation

![Figure 3](figures/fig3_dual_ood_ablation.png)

*Figure 3: `DualMahalanobisOOD` combines Relative Mahalanobis (Near-OOD) and Marginal Mahalanobis (Far-OOD) via ID-calibrated z-scores across 30 unseen test seeds, eliminating the single-metric trade-off seen in VeriBORN v1.0.*

### 4. Overall Accuracy & Equal-Compute Ablation (`ep=1` vs. `ep=3`)

![Figure 4](figures/fig4_overall_and_compute_ablation.png)

*Figure 4: Overall accuracy over 50,000 steps per scenario. Single-pass `ep=1` matches multi-pass `ep=3` within `±0.26%`, confirming performance comes from verified quarantine/rollback rather than extra gradient compute.*

---

## Architecture

Every mechanism lives in a fixed, `alignas(64)` contiguous C++17 arena (`cpp/qsvr_arena.cpp`) with **zero dynamic heap allocations (`malloc`/`new`) in the hot loop**:

1. **Pre-Shift Clean Checkpointing (`ckpt_clean`)**: Periodically snapshots the incumbent model every 100 steps *only* when the live error window is calm (`rec64 ≤ base_err + 0.07`) and the active reserve audit passes—preventing pre-detection poisoning contamination during the 20–30 step trigger latency.
2. **Conjunction Frozen-Reserve Stealth Auditing**: Audits the frozen clean reserve (`res_x`) and active-regime verified anchors (`anc_x`, baseline accuracy capped at `0.92` to prevent overfit) every 100 steps. An audit alarm fires when **both** reserve accuracy drops and live error rises (`rec64 > base_err + 0.05`), or after 300 steps of sustained moderate elevation (catching slow 12% stealth preconditioning attacks).
3. **Calibrated Two-Subwindow Hoeffding Trigger (`δ = 0.001`)**: Suppresses noisy false alarms on clean streams while reacting sharply to abrupt poisoning or drift bursts.
4. **Oracle-Budgeted Shadow Verification & `SHIELD_FROZEN`**: Disagreement sampling between `ckpt_clean` and the quarantined `shadow` model triggers a one-sided binomial test on at most `12` oracle labels per check. Confirmed drift promotes the shadow model and refreshes verified anchors; confirmed poisoning restores `ckpt_clean` and enters read-only `SHIELD_FROZEN` mode (skipping poisoned updates until stream error normalizes, with a 1,500-step re-probe guard for genuine drift).

---

## Industrial Benchmark Results

All benchmarks execute **50,000 steps × 30 held-out test seeds (`100..129`) = 1,500,000 events per scenario** (`6,000,000` events total). Hyperparameters (`lr ∈ {0.05, 0.15, 0.30}`) are tuned strictly on separate validation seeds (`0..4`) with zero test leakage.

| Scenario (1.5M events each) | Method (`ep=1` unless noted) | Overall Acc (95% CI) | Cohen's κ | Post-Drift Acc | During-Attack Acc | Throughput | FLOP/x | SRAM | Oracle % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEA_50K_Interleaved** ($d=3$, 3 drifts + 2 burst 90% attacks) | TunedSGD | 89.85 ± 0.04% | 0.789 | 97.33% | 11.47 ± 0.23% | 20.44M/s | 69 | 120 B | 0.00% |
| | DDM+Reset | 89.85 ± 0.04% | 0.789 | 97.41% | 8.37 ± 0.28% | 19.09M/s | 69 | 168 B | 0.00% |
| | ADWIN+Reset | 90.03 ± 0.03% | 0.793 | 97.49% | 6.61 ± 0.18% | 3.52M/s | 69 | 2.2 KB | 0.00% |
| | ReservoirER | 74.26 ± 0.64% | 0.432 | 65.70% | 33.37 ± 2.44% | 8.16M/s | 171 | 1.9 KB | 0.00% |
| | DER++ | 75.72 ± 0.72% | 0.456 | 70.92% | 33.39 ± 2.14% | 7.35M/s | 105 | 2.1 KB | 0.00% |
| | QSVR (`B=0` Fail Proof) | 89.36 ± 0.06% | 0.779 | 95.00% | 19.99 ± 0.37% | 3.44M/s | 77 | 6.7 KB | 0.00% |
| | **QSVR v2.2 (1%, ep=1)** | **96.94 ± 0.05%** | **0.936** | **97.14%** | **97.02 ± 0.37%** | **3.37M/s** | **68** | **6.7 KB** | **0.17%** |
| | QSVR v2.2 (1%, ep=3) | 96.96 ± 0.05% | 0.936 | 97.20% | 97.02 ± 0.37% | 3.36M/s | 69 | 6.7 KB | 0.17% |
| **Hyperplane_50K_StealthTrigger** ($d=10$, 2 drifts + 2 stealth 12%→85% attacks) | TunedSGD | 87.05 ± 0.04% | 0.741 | 95.58% | 14.09 ± 0.25% | 7.74M/s | 216 | 288 B | 0.00% |
| | ADWIN+Reset | 87.08 ± 0.05% | 0.742 | 95.67% | 13.19 ± 0.30% | 2.64M/s | 216 | 2.3 KB | 0.00% |
| | ReservoirER | 72.35 ± 1.09% | 0.447 | 62.96% | 39.98 ± 1.80% | 3.60M/s | 528 | 5.5 KB | 0.00% |
| | DER++ | 70.90 ± 1.34% | 0.418 | 61.37% | 29.52 ± 2.12% | 3.15M/s | 350 | 5.3 KB | 0.00% |
| | QSVR (`B=0` Fail Proof) | 87.25 ± 0.08% | 0.745 | 94.08% | 21.32 ± 0.47% | 3.20M/s | 246 | 15.1 KB | 0.00% |
| | **QSVR v2.2 (1%, ep=1)** | **94.65 ± 0.12%** | **0.893** | **95.08%** | **90.84 ± 0.76%** | **3.22M/s** | **213** | **15.1 KB** | **0.21%** |
| | QSVR v2.2 (1%, ep=3) | 94.64 ± 0.11% | 0.893 | 95.13% | 90.77 ± 0.71% | 3.19M/s | 218 | 15.1 KB | 0.21% |
| **HighDim54_50K_Imbalanced** ($d=54$, ~12% minority, 2.5k 90% attack) | TunedSGD | 89.97 ± 0.04% | 0.585 | 93.27% | 20.37 ± 0.31% | 2.07M/s | 1,140 | 1.3 KB | 0.00% |
| | ADWIN+Reset | 89.82 ± 0.04% | 0.580 | 93.27% | 15.95 ± 0.32% | 1.43M/s | 1,140 | 3.3 KB | 0.00% |
| | ReservoirER | 83.85 ± 0.56% | 0.318 | 81.00% | 49.17 ± 1.31% | 0.96M/s | 2,772 | 28.6 KB | 0.00% |
| | DER++ | 84.62 ± 0.26% | 0.281 | 82.06% | 47.52 ± 1.07% | 0.95M/s | 1,890 | 25.6 KB | 0.00% |
| | QSVR (`B=0` Fail Proof) | 90.18 ± 0.07% | 0.591 | 93.20% | 30.65 ± 0.99% | 1.62M/s | 1,270 | 67.7 KB | 0.00% |
| | **QSVR v2.2 (1%, ep=1)** | **93.79 ± 0.12%** | **0.713** | **92.84%** | **93.97 ± 0.32%** | **1.67M/s** | **1,199** | **67.7 KB** | **0.12%** |
| | QSVR v2.2 (1%, ep=3) | 93.64 ± 0.15% | 0.706 | 92.76% | 93.71 ± 0.43% | 1.69M/s | 1,209 | 67.7 KB | 0.10% |
| **CleanDrift_50K_NoPoison** ($d=10$, 3 drifts, 0% poison) | TunedSGD | 95.81 ± 0.03% | 0.916 | 95.68% | N/A | 7.98M/s | 216 | 288 B | 0.00% |
| | ADWIN+Reset | 95.89 ± 0.04% | 0.918 | 95.73% | N/A | 2.68M/s | 216 | 2.3 KB | 0.00% |
| | ReservoirER | 74.61 ± 1.33% | 0.492 | 63.98% | N/A | 3.78M/s | 528 | 5.5 KB | 0.00% |
| | DER++ | 72.73 ± 1.61% | 0.455 | 60.73% | N/A | 3.22M/s | 350 | 5.3 KB | 0.00% |
| | **QSVR v2.2 (1%, ep=1)** | **95.27 ± 0.05%** | **0.905** | **95.05%** | **N/A** | **2.96M/s** | **227** | **15.1 KB** | **0.05%** |

*Statistical Significance (Attack Accuracy, 30 paired seeds):*
- **SEA_50K_Interleaved:** Friedman χ² = 206.73 (p = 4.31×10⁻⁴¹); QSVR vs. all baselines Holm p ≤ 8.7×10⁻⁶, Cliff's δ = +1.00.
- **Hyperplane_50K_StealthTrigger:** Friedman χ² = 203.51 (p = 2.07×10⁻⁴⁰); QSVR vs. all baselines Holm p ≤ 6.9×10⁻⁶, Cliff's δ = +1.00.
- **HighDim54_50K_Imbalanced:** Friedman χ² = 205.85 (p = 6.62×10⁻⁴¹); QSVR vs. all baselines Holm p ≤ 8.6×10⁻⁶, Cliff's δ = +1.00.
- **CleanDrift_50K_NoPoison:** `0.0` false rollbacks across all 30 seeds, `0.05%` oracle queries.

### Ablation Progression: Stealth-Attack Discovery (`v2.1 → v2.2`)

During initial 50,000-step testing, `v2.1` (without pre-shift checkpointing or conjunction reserve auditing) achieved only **`40.55 ± 8.51%`** attack accuracy on `Hyperplane_50K_StealthTrigger` because 1,000 steps of slow 12% stealth poisoning raised the baseline error before the trigger burst. Adding `ckpt_clean` + conjunction frozen-reserve auditing in `v2.2` raised `AttackAcc` to **`90.84 ± 0.76%`** (`+50.29` pp, `11×` lower variance) and improved `SEA` (`94.10% → 97.02%`) and `HighDim54` (`90.67% → 93.97%`).

### Dual OOD Ablation (30 Test Seeds)

| Detector | Near-OOD AUROC (FPR@95) | Far-OOD AUROC (FPR@95) |
| :--- | :---: | :---: |
| `EuclideanOOD` (v1.0) | 0.104 ± 0.007 (100.0%) | **1.000 ± 0.000** (0.0%) |
| `L2KNNOOD` | 0.636 ± 0.012 (89.9%) | 0.777 ± 0.011 (48.1%) |
| `RelativeMahalanobisOOD` | **0.981 ± 0.003** (8.3%) | 0.532 ± 0.024 (74.8%) |
| **`DualMahalanobisOOD` (v2.2)** | **0.967 ± 0.004** (17.5%) | **1.000 ± 0.000** (0.0%) |

---

## Scope, Threat Model & Honest Limitations

- **Zero-Oracle Boundary (`B=0`):** Setting oracle budget to zero collapses `QSVR` attack accuracy to `19.99% – 30.65%`, empirically reflecting label-free drift-vs.-poisoning indistinguishability (Balachandran, 2026). This framework is explicitly *oracle-budgeted*, not label-free.
- **Clean-Stream Opportunity Cost:** On clean drifting streams with zero poisoning, `QSVR` trades `-0.54%` accuracy vs. unconstrained `TunedSGD` (`95.27%` vs. `95.81%`) in exchange for verified poisoning protection.
- **Current Scope:** All results in this release evaluate online linear classifiers on synthetic/Covertype-scale streams (`d ∈ {3, 10, 54}`). Real-world streaming datasets (Electricity, Covertype, Airlines), deep non-linear backbones, and white-box adaptive attackers aware of the 100-step audit cadence are intentionally left for subsequent work.

---

## Repository Structure

```text
veriborn-qsvr/
├── README.md
├── PREREGISTRATION_AND_SPEC.md     # Locked hypotheses (H1-H5) & evaluation spec
├── cpp/
│   └── qsvr_arena.cpp              # Zero-malloc C++17 arena (QSVR v2.2 + 5 baselines)
├── veriborn_v2/                    # Clean Python reference package
│   ├── __init__.py
│   ├── models.py
│   ├── ood.py
│   ├── qsvr.py
│   ├── baselines.py
│   ├── streams.py
│   └── metrics.py
├── benchmarks/
│   ├── run_industrial_50k.py       # 50k steps x 30 seeds runner (C++ via ctypes)
│   ├── run_phase3_benchmark.py     # 900-step Python prototype runner
│   ├── plot_industrial_figures.py  # 300-DPI figure & CSV generator
│   ├── industrial_50k_results.json # Raw 6M-event benchmark output
│   ├── industrial_50k_summary.csv  # Tabular CSV summary
│   └── phase3_results_30seeds.json # Phase 3 Python prototype output
├── tests/
│   └── test_phase2_sanity.py       # Automated sanity & anti-leakage tests
└── figures/
    ├── fig1_attack_and_clean_drift.png
    ├── fig2_hardware_and_oracle_efficiency.png
    ├── fig3_dual_ood_ablation.png
    └── fig4_overall_and_compute_ablation.png
```

---

## One-Command Reproduction

Requires `g++` (C++17) and Python 3 (`numpy`, `scipy`, `matplotlib`):

```bash
# 1. Compile the zero-malloc C++17 shared library
g++ -O3 -march=native -fPIC -shared -std=c++17 cpp/qsvr_arena.cpp -o cpp/libqsvr.so

# 2. Run the 6,000,000-event industrial benchmark (50k steps x 30 seeds x 4 scenarios)
python3 benchmarks/run_industrial_50k.py

# 3. Regenerate all 300-DPI figures and the CSV summary
python3 benchmarks/plot_industrial_figures.py

# 4. Run Python unit sanity tests
python3 tests/test_phase2_sanity.py
```

---
## Limitations & Future Work Note
- The cause of the −0.54% clean-drift cost is not yet identified; it is left for future work.


## Citation & Related Work

- **Paper #3 (This Repository — Preprint):** *Telling Drift from Poisoning: Oracle-Budgeted Verified Rollback for Online Linear Streams* — Concept DOI: [`10.5281/zenodo.25738789`](https://doi.org/10.5281/zenodo.25738789) | v1.0 DOI: [`10.5281/zenodo.25738790`](https://doi.org/10.5281/zenodo.25738790)
- **Author:** Sharad Gupta (AI Engineer & Researcher, ORCID: [`0009-0009-6860-6811`](https://orcid.org/0009-0009-6860-6811))
- **Paper #2:** *VeriBORN v1.0* — DOI: [`10.5281/zenodo.25679403`](https://doi.org/10.5281/zenodo.25679403) | GitHub: [`Sharadgup/veriborn-substrate`](https://github.com/Sharadgup/veriborn-substrate)
- **Paper #1:** *Knowledge vs. Intelligence* — DOI: [`10.5281/zenodo.25649298`](https://doi.org/10.5281/zenodo.25649298)
- **Research Monograph:** [`sharadgup.github.io/sharad-gupta-research-monograph`](https://sharadgup.github.io/sharad-gupta-research-monograph/)

```bibtex
@misc{gupta2026veribornqsvr,
  author       = {Gupta, Sharad},
  title        = {Telling Drift from Poisoning: Oracle-Budgeted Verified Rollback for Online Linear Streams},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25738789},
  url          = {[https://doi.org/10.5281/zenodo.25738789](https://doi.org/10.5281/zenodo.25738789)}
}
```
