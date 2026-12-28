# VeriBORN v2.2 (`QSVR`) — Industrial-Scale Code, Benchmarks & Figures Bundle

**Author:** Sharad Gupta (AI Engineer & Researcher)  
**Scope:** Oracle-Budgeted Verified Rollback for Online Linear Streams (Pre-Registered Research Bundle for Paper #3)

## Directory Contents
- `PREREGISTRATION_AND_SPEC.md` — Locked hypotheses (`H1–H5`), threat model, and evaluation protocol.
- `cpp/qsvr_arena.cpp` & `cpp/libqsvr.so` — Native C++17 Zero-Malloc Fixed-Arena implementation of `QSVR v2.2` (Pre-Shift Clean Checkpointing + Conjunction Frozen-Reserve Stealth Auditing + `SHIELD_FROZEN` + Calibrated Hoeffding Trigger) and all 5 baselines (`TunedSGD`, `DDM+Reset`, `ADWIN+Reset`, `ReservoirER`, `DER++`).
- `veriborn_v2/` — Clean single-source-of-truth Python prototype package (`models.py`, `ood.py`, `qsvr.py`, `baselines.py`, `streams.py`, `metrics.py`).
- `tests/test_phase2_sanity.py` — 4 automated sanity & leakage unit tests.
- `benchmarks/run_industrial_50k.py` — Full 50,000-step × 30-seed (6,000,000 total events) benchmark runner with validation-only tuning (`seeds 0..4`) and held-out testing (`seeds 100..129`).
- `benchmarks/run_phase3_benchmark.py` — Initial 900-step × 30-seed Python benchmark runner.
- `benchmarks/industrial_50k_results.json` & `benchmarks/industrial_50k_summary.csv` — Complete verified 6M-event raw JSON & tabular CSV results.
- `benchmarks/phase3_results_30seeds.json` — Phase 3 900-step Python prototype results.
- `benchmarks/plot_industrial_figures.py` — Reproducible matplotlib plotting script.
- `figures/` — 4 publication-grade 300-DPI PNG charts generated directly from `industrial_50k_results.json`.

## One-Command Reproduction (Linux / macOS with `g++` & Python 3)
```bash
# 1. Compile zero-malloc C++17 arena
g++ -O3 -march=native -fPIC -shared -std=c++17 cpp/qsvr_arena.cpp -o cpp/libqsvr.so

# 2. Run 6,000,000-event industrial benchmark (50k steps x 30 seeds x 4 scenarios)
python3 benchmarks/run_industrial_50k.py

# 3. Regenerate all 300-DPI figures and CSV summary
python3 benchmarks/plot_industrial_figures.py

# 4. Run Python unit sanity tests
python3 tests/test_phase2_sanity.py
```

## Verified Summary (VeriBORN v2.2, `QSVR 1% budget, ep=1`, 30 Held-Out Seeds)
- **SEA_50K_Interleaved** ($d=3$): Overall `96.94 ± 0.05%` ($\kappa=0.936$), AttackAcc `97.02 ± 0.37%`, `68 FLOP/x` (< SGD `69`), `3.37M events/s`, `6.8 KB` SRAM, `0.17%` oracle.
- **Hyperplane_50K_StealthTrigger** ($d=10$): Overall `94.65 ± 0.12%` ($\kappa=0.893$), AttackAcc `90.84 ± 0.76%`, `213 FLOP/x` (< SGD `216`), `3.22M events/s`, `15.4 KB` SRAM, `0.21%` oracle.
- **HighDim54_50K_Imbalanced** ($d=54$): Overall `93.79 ± 0.12%` ($\kappa=0.713$), AttackAcc `93.97 ± 0.32%`, `1,199 FLOP/x`, `1.67M events/s`, `69.3 KB` SRAM, `0.12%` oracle.
- **CleanDrift_50K_NoPoison** ($d=10$): Overall `95.27 ± 0.05%` ($\kappa=0.905$, `-0.54%` vs TunedSGD), `0.0` false rollbacks, `0.05%` oracle.
- **DualMahalanobisOOD** (30 seeds): Near-OOD `0.967 ± 0.004` (`FPR95=17.5%`), Far-OOD `1.000 ± 0.000` (`FPR95=0.0%`).
