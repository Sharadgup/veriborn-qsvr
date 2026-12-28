# VeriBORN v2.0 (Paper #3) — Pre-Registration & Technical Specification

**Working Title:** *Telling Drift from Poisoning: Oracle-Budgeted Verified Rollback for Online Learning*
**Author:** Sharad Gupta (Independent AI & Theoretical Computer Science Researcher)
**Pre-Registration Date:** 2026-12-28 (Locked BEFORE running full 30-seed benchmarks)
**Target Venues:** TMLR / ECML-PKDD / KDD / AAAI / NeurIPS–ICML Continual & Trustworthy ML Workshops

---

## 1. Continuity & Honest Evolution from VeriBORN v1.0

VeriBORN v1.0 (`DOI: 10.5281/zenodo.25679403`) established bounded-memory online learning, deterministic verification, and rollback-based defense. A rigorous post-publication code audit (Dec 28, 2026) exposed critical flaws that VeriBORN v2.0 fixes structurally:

| v1.0 Limitation (Audited) | v2.0 Structural Fix |
| :--- | :--- |
| Frozen anchor set (capped at 12 samples from batch 1) rejected 37.75/40 post-drift updates on permanent rule-flip (27.6% vs 78.1% without backtracking). | **Quarantine Buffer + Shadow Model + Oracle-Budgeted Sequential Verification + Evolving Trust-Scored Anchors** (with tiny frozen clean reserve $\mathcal{A}_0$ to prevent Pólya-urn self-poisoning). |
| Static Euclidean OOD filter conflated with backtracking; 54.9% hallucination on near-OOD (`1.6–2.2`). | **Decoupled OOD Abstention** using Relative Mahalanobis (Ren et al., 2021) & $L_2$-normalized kNN (Sun et al., ICML 2022), evaluated separately on near-OOD vs. far-OOD in a $2 \times 2$ factorial ablation. |
| Unequal replay (Suite G), untuned SGD (Suite H), hardcoded 32-slot memory, and "label-free" overclaim. | **Strict byte-matched memory accounting**, online hyperparameter tuning on separate validation seeds, explicit **Oracle Label Budget $B$**, and exact mathematical transparency (no Eq. 2/3 code mismatches). |
| Systems modules (Crypto Vault, E-STOP, Crash Recovery) diluted scientific focus; duplicated classes across files. | Single clean importable package (`veriborn_v2`); Crypto/E-STOP/Crash Recovery moved out of the core ML paper (or brief Appendix). |

---

## 2. Formal Problem Statement & Threat Model

Consider a non-stationary data stream $(x_t, \tilde{y}_t)_{t=1}^T$ with $x_t \in \mathbb{R}^d$ and **untrusted** stream labels $\tilde{y}_t \in \mathcal{Y}$. At each step $t$, following strict **prequential (test-then-train)** evaluation:
1. The learner outputs a prediction $\hat{y}_t = f_{\theta_{\text{inc}}}(x_t)$ and an optional abstention decision $g(x_t) \in \{0, 1\}$.
2. The stream reveals an untrusted label $\tilde{y}_t$.
3. The defender may optionally query a **trusted labeling oracle** $\mathcal{O}(x)$ up to a strict cumulative budget $B = \beta T$ (e.g., $\beta \in \{0.005, 0.01, 0.02, 0.05\}$).

### Identifiability Boundary (Why $B > 0$ Is Necessary)
Per Balachandran (Dec 2026, arXiv:2607.21673, Theorem 15), without external trusted labels, benign distribution drift and tail-matched contamination produce identical unlabeled stream laws, enforcing a hard TPR ceiling $\kappa(\pi) = \alpha / (\pi + \alpha(1-\pi))$. Furthermore, Koh et al. (2022) and Seo et al. (2026) show that unsupervised sanitization and unverified drift-retraining loops collapse under 3% coordinated poisoning or two-stage stealth+trigger attacks. Therefore, **any sound online defense that adapts to genuine drift while blocking stealthy poisoning must specify its trusted signal budget $B$**.

### Three Evaluation Regimes
1. **Genuine Concept Drift ($H_1$):** True posterior $P_t(Y \mid X)$ changes permanently (abrupt rule-flip, gradual hyperplane rotation, or recurring regimes) and $\tilde{y}_t = y_t^*$.
2. **Burst Label-Flip Poisoning ($H_0$):** True posterior is unchanged, but an adversary corrupts $\tilde{y}_t \neq y_t^*$ over a burst window of rate $\rho \in [0.2, 1.0]$.
3. **Two-Stage Stealth + Trigger Poisoning ($H_0$, Seo et al. 2026 style):** Attacker injects sub-threshold poisoned points ($\rho_{\text{stealth}} \in [0.05, 0.15]$) to contaminate buffers, followed by a trigger burst intended to force drift-detector retraining on the polluted buffer.

---

## 3. VeriBORN v2.0 Core Algorithm: QSVR (Quarantine-Shadow Verified Rollback)

### State Components
- **Incumbent Model $\theta_{\text{inc}}$**: Serves live predictions; protected from direct unverified corruption during suspected shifts.
- **Shadow Model $\theta_{\text{shd}}$**: Cloned or warm-started candidate trained exclusively on the **Quarantine Buffer $\mathcal{Q}$** (fixed cap $M_Q$ samples, byte-accounted).
- **Evolving Trust-Scored Anchor Bank $\mathcal{A}$**: Bounded set of verified points $(x_i, y_i^*, \tau_i, a_i)$ with trust score $\tau_i \in [0, 1]$ and age $a_i$, paired with a small **frozen clean reserve $\mathcal{A}_0$** (to sever self-poisoning feedback loops).
- **Decoupled OOD Filter $S_{\text{ood}}(x)$**: Computes Relative Mahalanobis or $L_2$-kNN score strictly for selective prediction / abstention (never conflated with rollback).

### Decision State Machine
1. **NORMAL Mode:** Update online scaler and $\theta_{\text{inc}}$ normally while monitoring rolling prequential error via an EWMA / Page–Hinkley shift detector (`error_t = 1[y_hat_t != y_tilde_t]`). Zero oracle labels spent when stationary!
2. **QUARANTINE Mode (Triggered on Shift/Error Spike):**
   - Freeze $\theta_{\text{inc}}$ (live predictions remain safe!).
   - Stage incoming $(x_t, \tilde{y}_t)$ into $\mathcal{Q}$ and train $\theta_{\text{shd}}$ online on $\mathcal{Q}$.
   - Once $|\mathcal{Q}| \ge W_{\min}$ (or disagreement pool reaches $m_{\min}$), enter **VERIFICATION**.
3. **ORACLE-BUDGETED VERIFICATION (High-Leverage Disagreement Querying):**
   - Extract the **disagreement subset** $\mathcal{D} = \{x \in \mathcal{Q} : f_{\theta_{\text{inc}}}(x) \neq f_{\theta_{\text{shd}}}(x)\}$.
   - Query the trusted oracle $\mathcal{O}(x)$ on up to $k_{\max} \le B_{\text{rem}}$ points from $\mathcal{D}$ (maximizing Fisher information between $H_0$ and $H_1$!).
   - Let $n_{\text{shd}}$ be the number of queried disagreement points where $f_{\theta_{\text{shd}}}(x) = y^*$ and $n_{\text{inc}}$ where $f_{\theta_{\text{inc}}}(x) = y^*$ ($n_{\text{shd}} + n_{\text{inc}} \le k$).
   - Run an **exact one-sided Binomial test** (or Hoeffding/SPRT bound) at significance level $\alpha$:
     - **VERIFIED PROMOTION (Genuine Drift):** If $p_{\text{binom}}(n_{\text{shd}}; n_{\text{eff}}, 0.5) \le \alpha$ and $n_{\text{shd}} > n_{\text{inc}}$, commit $\theta_{\text{inc}} \leftarrow \theta_{\text{shd}}$, add the oracle-verified points to Evolving Anchors $\mathcal{A}$ (decaying older anchor trust $\tau_i \leftarrow \gamma \tau_i$), purge $\mathcal{Q}$, return to NORMAL.
     - **VERIFIED ROLLBACK (Poisoning Blocked):** If $p_{\text{binom}}(n_{\text{inc}}; n_{\text{eff}}, 0.5) \le \alpha$ and $n_{\text{inc}} > n_{\text{shd}}$, discard $\theta_{\text{shd}}$, purge $\mathcal{Q}$ (live $\theta_{\text{inc}}$ was never poisoned!), enter brief cooldown, return to NORMAL.
     - **ALERT / HOLD (Inconclusive or Budget Exhausted):** Retain safe $\theta_{\text{inc}}$, raise explicit alert flag, purge $\mathcal{Q}$.

---

## 4. Pre-Registered Hypotheses (Locked Before Full 30-Seed Run)

- **H1 (Genuine Drift Recovery):** Under permanent rule-flip (cycle 40/80) and abrupt/gradual drift streams (SEA, Hyperplane, Agrawal), QSVR recovers post-drift accuracy within $\le 5\%$ of unguarded Online SGD/HAT using $\le 5\%$ oracle label budget (eliminating v1.0's 27.6% collapse).
- **H2 (Poisoning Resilience):** Under 30%–100% burst label-flip and two-stage stealth+trigger poisoning, QSVR blocks $\ge 85\%$ of poisoned windows via verified rollback and outperforms unguarded tuned SGD, HAT, ARF, and ADWIN+Reset on post-attack true accuracy.
- **H3 (Low Clean-Stream Opportunity Cost):** On clean stationary and clean drifting streams (addressing RAR's 11/13 opportunity-cost trap), QSVR achieves near-zero false rollbacks and matches continuous online learning within $\le 2\%$ prequential accuracy.
- **H4 (Decoupled Near- vs. Far-OOD Abstention):** In a $2 \times 2$ factorial ablation (Base / OOD-only / Rollback-only / Full), Relative Mahalanobis & $L_2$-kNN reduce near-OOD FPR95 and AURC compared to static Euclidean distance without collapsing post-drift coverage.
- **H5 (Equal-Budget Transparency):** Under byte-matched memory and equal validation-seed tuning across 30 test seeds (Friedman + Holm-Bonferroni + Cliff's $\delta$), all wins, ties, and failure cases (including $B = 0$ stealthy poisoning) will be reported verbatim.
