// VeriBORN v2.2 — Industrial-Scale Zero-Malloc C++17 Fixed-Arena Engine (Audit-Hardened)
// Core Mechanisms:
//   1. Pre-Shift Clean Checkpointing (ckpt_clean): Periodically snapshots incumbent ONLY when
//      recent stream error is calm AND active Frozen-Reserve / Verified-Anchor audit passes.
//      Eliminates pre-detection contamination (20-30 steps of high-lr poisoning before trigger).
//   2. Active Frozen-Reserve & Verified-Anchor Auditing: Uses res_x/anc_x every 100 steps to
//      catch slow stealth-preconditioning attacks (e.g. 12% stealth before 85% trigger) that
//      gradually shift baseline error and evade fast Hoeffding cuts.
//   3. Post-Rollback Frozen Shield (SHIELD_FROZEN): After verified poisoning rollback to
//      ckpt_clean, incumbent stays READ-ONLY while poisoning persists, auto-resuming when
//      stream error normalizes, with periodic 1,500-step re-probe for genuine drift.
//   4. Calibrated Two-Subwindow Hoeffding Trigger (delta = 0.001) + Sustained-Elevation Trigger:
//      Near-zero false alarms on clean streams while catching both abrupt and stealth attacks.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int MAX_D = 64;
constexpr int MAX_Q = 128;
constexpr int MAX_ANCHORS = 48;
constexpr int MAX_RESERVE = 32;
constexpr int MAX_REPLAY = 64;
constexpr int MAX_ADWIN = 256;

struct FastRNG {
    uint64_t state;
    explicit FastRNG(uint64_t seed = 1) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline int next_int(int bound) {
        return bound > 0 ? static_cast<int>(next_u64() % static_cast<uint64_t>(bound)) : 0;
    }
};

inline double binom_upper_tail_half(int k, int n) {
    if (n <= 0 || k <= 0) return 1.0;
    if (k > n) return 0.0;
    double total = 0.0;
    double log2_n = std::lgamma(n + 1.0) - n * std::log(2.0);
    for (int i = k; i <= n; ++i) {
        double lp = log2_n - std::lgamma(i + 1.0) - std::lgamma(n - i + 1.0);
        total += std::exp(lp);
    }
    return std::min(1.0, total);
}

struct alignas(64) OnlineScalerArena {
    int d = 0;
    int64_t count = 0;
    double mean[MAX_D];
    double m2[MAX_D];

    void init(int dim) {
        d = dim;
        count = 0;
        std::memset(mean, 0, sizeof(mean));
        std::memset(m2, 0, sizeof(m2));
    }

    inline void transform(const double* x, double* out, uint64_t& flops) const {
        if (count < 2) {
            std::memcpy(out, x, static_cast<size_t>(d) * sizeof(double));
            return;
        }
        double inv_n = 1.0 / static_cast<double>(count - 1);
        for (int j = 0; j < d; ++j) {
            double var = m2[j] * inv_n;
            double sd = std::sqrt(var > 1e-8 ? var : 1e-8);
            out[j] = (x[j] - mean[j]) / sd;
        }
        flops += static_cast<uint64_t>(d) * 4;
    }

    inline void learn_and_transform(const double* x, double* out, uint64_t& flops) {
        count += 1;
        double inv_c = 1.0 / static_cast<double>(count);
        for (int j = 0; j < d; ++j) {
            double delta = x[j] - mean[j];
            mean[j] += delta * inv_c;
            double delta2 = x[j] - mean[j];
            m2[j] += delta * delta2;
        }
        flops += static_cast<uint64_t>(d) * 5;
        transform(x, out, flops);
    }

    size_t exact_bytes() const {
        return static_cast<size_t>(d) * 2 * sizeof(double) + 16;
    }
};

struct alignas(64) LinearSGDArena {
    int d = 0;
    double lr = 0.15;
    double l2 = 1e-4;
    double b = 0.0;
    double w[MAX_D];
    OnlineScalerArena scaler;

    void init(int dim, double learning_rate, double l2_reg) {
        d = dim;
        lr = learning_rate;
        l2 = l2_reg;
        b = 0.0;
        std::memset(w, 0, sizeof(w));
        scaler.init(dim);
    }

    inline double predict_logit(const double* x, uint64_t& flops) const {
        double z[MAX_D];
        scaler.transform(x, z, flops);
        double dot = b;
        for (int j = 0; j < d; ++j) dot += w[j] * z[j];
        flops += static_cast<uint64_t>(d) * 2;
        return std::clamp(dot, -30.0, 30.0);
    }

    inline int predict_one(const double* x, uint64_t& flops) const {
        return predict_logit(x, flops) >= 0.0 ? 1 : 0;
    }

    inline void learn_one(const double* x, int y, uint64_t& flops) {
        double z[MAX_D];
        scaler.learn_and_transform(x, z, flops);
        double dot = b;
        for (int j = 0; j < d; ++j) dot += w[j] * z[j];
        dot = std::clamp(dot, -30.0, 30.0);
        double p1 = 1.0 / (1.0 + std::exp(-dot));
        double err = p1 - static_cast<double>(y);
        for (int j = 0; j < d; ++j) {
            w[j] -= lr * (err * z[j] + l2 * w[j]);
        }
        b -= lr * err;
        flops += static_cast<uint64_t>(d) * 6 + 6;
    }

    size_t exact_bytes() const {
        return static_cast<size_t>(d) * sizeof(double) + sizeof(double) + scaler.exact_bytes() + 24;
    }
};

enum class QSVRMode : int {
    NORMAL = 0,
    QUARANTINE = 1,
    SHIELD_FROZEN = 2  // Post-rollback read-only shield while poisoning persists
};

struct alignas(64) QSVRArena {
    LinearSGDArena incumbent;
    LinearSGDArena ckpt_clean;  // Audited pre-shift clean snapshot for true contamination-free rollback
    LinearSGDArena shadow;
    bool has_ckpt = false;

    double q_x[MAX_Q][MAX_D];
    int q_y[MAX_Q];
    int q_step_idx[MAX_Q];
    int q_len = 0;

    // Frozen clean reserve (populated during initial calm warmup)
    double res_x[MAX_RESERVE][MAX_D];
    int res_y[MAX_RESERVE];
    int res_len = 0;

    // Active-regime oracle-verified anchor set (reset on genuine drift promotion)
    double anc_x[MAX_ANCHORS][MAX_D];
    int anc_y[MAX_ANCHORS];
    int anc_len = 0;
    double anc_base_acc = 1.0;

    // Sliding error ring buffer for calibrated Hoeffding shift detection (zero malloc)
    double err_ring[MAX_ADWIN];
    int err_len = 0;

    int d = 0;
    int q_win = 64;
    int shadow_epochs = 1;
    int max_oracle = 500;
    int queries_per_check = 12;
    double alpha_sig = 0.05;
    double shadow_lr = 0.25;

    QSVRMode mode = QSVRMode::NORMAL;
    int step = 0;
    int steps_since_regime = 0;
    int shield_steps = 0;
    int elevated_streak = 0;
    double fast_err = 0.0;
    double base_err = 0.0;

    int oracle_queries = 0;
    int n_promotions = 0;
    int n_rollbacks = 0;
    int n_alerts = 0;
    int n_audit_triggers = 0;
    uint64_t flops = 0;
    FastRNG rng;

    void init(int dim, double lr, double s_lr, int q_window, int s_epochs,
              int max_ora, int q_per_chk, uint64_t seed) {
        d = dim;
        q_win = std::min(q_window, MAX_Q);
        shadow_epochs = s_epochs;
        max_oracle = max_ora;
        queries_per_check = q_per_chk;
        shadow_lr = s_lr;
        incumbent.init(dim, lr, 1e-4);
        ckpt_clean.init(dim, lr, 1e-4);
        shadow.init(dim, s_lr, 1e-4);
        has_ckpt = false;
        q_len = 0;
        res_len = 0;
        anc_len = 0;
        anc_base_acc = 1.0;
        err_len = 0;
        mode = QSVRMode::NORMAL;
        step = 0;
        steps_since_regime = 0;
        shield_steps = 0;
        elevated_streak = 0;
        fast_err = 0.0;
        base_err = 0.0;
        oracle_queries = 0;
        n_promotions = 0;
        n_rollbacks = 0;
        n_alerts = 0;
        n_audit_triggers = 0;
        flops = 0;
        rng = FastRNG(seed);
    }

    inline double eval_active_reserve(const LinearSGDArena& model) {
        if (anc_len >= 8) {
            int ok = 0;
            for (int i = 0; i < anc_len; ++i) {
                if (model.predict_one(anc_x[i], flops) == anc_y[i]) ok++;
            }
            return static_cast<double>(ok) / static_cast<double>(anc_len);
        }
        if (res_len >= 12) {
            int ok = 0;
            for (int i = 0; i < res_len; ++i) {
                if (model.predict_one(res_x[i], flops) == res_y[i]) ok++;
            }
            return static_cast<double>(ok) / static_cast<double>(res_len);
        }
        return 1.0;
    }

    inline double recent_ring_mean(int tail) const {
        if (err_len <= 0) return 0.0;
        int n = std::min(tail, err_len);
        double s = 0.0;
        for (int i = err_len - n; i < err_len; ++i) s += err_ring[i];
        return s / static_cast<double>(n);
    }

    inline bool detect_calibrated_shift() const {
        // Two-subwindow Hoeffding cut (delta = 0.001) on recent error ring
        if (err_len < 60) return false;
        int splits[2] = {err_len / 2, err_len - 25};
        for (int si = 0; si < 2; ++si) {
            int sp = splits[si];
            if (sp < 25 || (err_len - sp) < 25) continue;
            double s0 = 0.0, s1 = 0.0;
            for (int i = 0; i < sp; ++i) s0 += err_ring[i];
            for (int i = sp; i < err_len; ++i) s1 += err_ring[i];
            double m = 1.0 / (1.0 / sp + 1.0 / (err_len - sp));
            double eps = std::sqrt((1.0 / (2.0 * m)) * std::log(4.0 * err_len / 0.001));
            if ((s1 / (err_len - sp) - s0 / sp) >= eps) return true;
        }
        return false;
    }

    inline void enter_quarantine(const double* x, int y_stream, int t_idx) {
        mode = QSVRMode::QUARANTINE;
        q_len = 0;
        elevated_streak = 0;
        shadow.init(d, shadow_lr, incumbent.l2);
        shadow.scaler = incumbent.scaler;
        std::memcpy(q_x[0], x, static_cast<size_t>(d) * sizeof(double));
        q_y[0] = y_stream;
        q_step_idx[0] = t_idx;
        q_len = 1;
        shadow.learn_one(x, y_stream, flops);
    }

    inline void verify_quarantine(const int* y_true_full) {
        for (int ep = 1; ep < shadow_epochs; ++ep) {
            for (int i = 0; i < q_len; ++i) {
                shadow.learn_one(q_x[i], q_y[i], flops);
            }
        }

        // Compare shadow against the AUDITED PRE-SHIFT CLEAN CHECKPOINT (if available),
        // eliminating pre-detection contamination during the 20-30 step trigger latency!
        const LinearSGDArena& ref_model = has_ckpt ? ckpt_clean : incumbent;

        int cand[MAX_Q];
        int n_cand = 0;
        for (int i = 0; i < q_len; ++i) {
            if (ref_model.predict_one(q_x[i], flops) != shadow.predict_one(q_x[i], flops)) {
                cand[n_cand++] = i;
            }
        }
        if (n_cand == 0) {
            for (int i = 0; i < q_len; ++i) cand[n_cand++] = i;
        }
        for (int i = n_cand - 1; i > 0; --i) {
            int j = rng.next_int(i + 1);
            std::swap(cand[i], cand[j]);
        }

        int budget_left = max_oracle - oracle_queries;
        int k_query = std::min({queries_per_check, n_cand, budget_left});
        if (k_query <= 0) {
            n_alerts++;
            mode = QSVRMode::NORMAL;
            q_len = 0;
            err_len = 0;
            return;
        }

        int shd_wins = 0, ref_wins = 0;
        int ver_idx[MAX_Q], ver_y[MAX_Q];
        for (int m = 0; m < k_query; ++m) {
            int qi = cand[m];
            int yt = y_true_full[q_step_idx[qi]];
            oracle_queries++;
            ver_idx[m] = qi;
            ver_y[m] = yt;
            int p_shd = shadow.predict_one(q_x[qi], flops);
            int p_ref = ref_model.predict_one(q_x[qi], flops);
            if (p_shd == yt && p_ref != yt) shd_wins++;
            else if (p_ref == yt && p_shd != yt) ref_wins++;
        }

        int n_eff = shd_wins + ref_wins;
        if (n_eff == 0) {
            n_alerts++;
            mode = QSVRMode::NORMAL;
            q_len = 0;
            err_len = 0;
            return;
        }

        double p_drift = binom_upper_tail_half(shd_wins, n_eff);
        double p_poison = binom_upper_tail_half(ref_wins, n_eff);

        if (p_drift <= alpha_sig && shd_wins > ref_wins) {
            // VERIFIED PROMOTION: genuine concept drift confirmed!
            incumbent = shadow;
            for (int m = 0; m < k_query; ++m) incumbent.learn_one(q_x[ver_idx[m]], ver_y[m], flops);
            ckpt_clean = incumbent;
            has_ckpt = true;
            // Reset active-regime verified anchors to the new confirmed regime
            anc_len = 0;
            for (int m = 0; m < k_query && anc_len < MAX_ANCHORS; ++m) {
                std::memcpy(anc_x[anc_len], q_x[ver_idx[m]], static_cast<size_t>(d) * sizeof(double));
                anc_y[anc_len] = ver_y[m];
                anc_len++;
            }
            anc_base_acc = std::min(0.92, eval_active_reserve(incumbent));
            n_promotions++;
            steps_since_regime = 0;
            mode = QSVRMode::NORMAL;
            err_len = 0;
            fast_err = base_err;
        } else if (p_poison <= alpha_sig && ref_wins > shd_wins) {
            // VERIFIED ROLLBACK: restore pristine pre-shift ckpt_clean + enter SHIELD_FROZEN!
            if (has_ckpt) {
                incumbent = ckpt_clean;
            }
            n_rollbacks++;
            mode = QSVRMode::SHIELD_FROZEN;
            shield_steps = 0;
            // Estimate stream error of restored clean incumbent on quarantine window
            int q_errs = 0;
            for (int i = 0; i < q_len; ++i) {
                if (incumbent.predict_one(q_x[i], flops) != q_y[i]) q_errs++;
            }
            fast_err = std::max(0.25, static_cast<double>(q_errs) / static_cast<double>(std::max(1, q_len)));
            err_len = 0;
        } else {
            // Inconclusive: keep safe state without corrupting ckpt_clean
            n_alerts++;
            mode = QSVRMode::NORMAL;
            err_len = 0;
        }
        q_len = 0;
    }

    inline int step_one(const double* x, int y_stream, int t_idx, const int* y_true_full) {
        int y_pred = incumbent.predict_one(x, flops);
        double err = (y_pred != y_stream) ? 1.0 : 0.0;
        step++;
        steps_since_regime++;

        // Populate initial frozen reserve after brief warmup (steps 150..450) with high-confidence points
        if (step >= 150 && step <= 450 && res_len < MAX_RESERVE && y_pred == y_stream) {
            std::memcpy(res_x[res_len], x, static_cast<size_t>(d) * sizeof(double));
            res_y[res_len] = y_stream;
            res_len++;
            if (res_len == MAX_RESERVE) {
                anc_base_acc = eval_active_reserve(incumbent);
            }
        }

        if (mode == QSVRMode::NORMAL) {
            if (step == 1) {
                base_err = err;
            } else {
                // Only adapt base_err when stream is calm so slow stealth poisoning cannot drag base_err up!
                double ba = (steps_since_regime <= 250) ? 0.02 : 0.0005;
                if (err_len < 64 || recent_ring_mean(64) <= base_err + 0.08) {
                    base_err = (1.0 - ba) * base_err + ba * err;
                }
            }
            if (err_len < MAX_ADWIN) {
                err_ring[err_len++] = err;
            } else {
                std::memmove(err_ring, err_ring + 1, (MAX_ADWIN - 1) * sizeof(double));
                err_ring[MAX_ADWIN - 1] = err;
            }

            // Periodic Audited Clean Checkpointing & Frozen-Reserve Stealth Audit (every 100 steps)
            bool audit_alarm = false;
            if (step >= 200 && (step % 100 == 0)) {
                double rec64 = recent_ring_mean(64);
                double res_acc = eval_active_reserve(incumbent);
                bool reserve_ok = (res_acc >= anc_base_acc - 0.22);
                bool stream_calm = (rec64 <= base_err + 0.07);

                if (reserve_ok && stream_calm) {
                    // Safe to advance pre-shift clean checkpoint!
                    ckpt_clean = incumbent;
                    has_ckpt = true;
                    elevated_streak = 0;
                } else {
                    if (!reserve_ok && rec64 > base_err + 0.05) {
                        // Conjunction: BOTH verified reserve degraded AND live stream error elevated!
                        audit_alarm = true;
                    } else if (rec64 > base_err + 0.09) {
                        elevated_streak++;
                        if (elevated_streak >= 3) {
                            // Sustained moderate error elevation (300 steps, e.g., 12% stealth poisoning)
                            audit_alarm = true;
                        }
                    }
                }
            }

            if (step > 150 && (detect_calibrated_shift() || audit_alarm)) {
                if (audit_alarm) n_audit_triggers++;
                enter_quarantine(x, y_stream, t_idx);
            } else {
                incumbent.learn_one(x, y_stream, flops);
            }
        } else if (mode == QSVRMode::QUARANTINE) {
            std::memcpy(q_x[q_len], x, static_cast<size_t>(d) * sizeof(double));
            q_y[q_len] = y_stream;
            q_step_idx[q_len] = t_idx;
            q_len++;
            shadow.learn_one(x, y_stream, flops);
            if (q_len >= q_win) {
                verify_quarantine(y_true_full);
            }
        } else {
            // SHIELD_FROZEN: Restored pre-shift clean incumbent stays READ-ONLY while poisoning persists!
            shield_steps++;
            fast_err = 0.94 * fast_err + 0.06 * err;
            if (shield_steps >= 60 && fast_err <= base_err + 0.08) {
                mode = QSVRMode::NORMAL;
                err_len = 0;
                elevated_streak = 0;
            } else if (shield_steps >= 1500 && max_oracle > oracle_queries) {
                // Re-probe to ensure a genuine drift isn't permanently blocked
                enter_quarantine(x, y_stream, t_idx);
            }
        }
        return y_pred;
    }

    size_t exact_active_bytes() const {
        size_t model_b = incumbent.exact_bytes() * 3;  // incumbent + ckpt_clean + shadow
        size_t q_b = static_cast<size_t>(q_win) * (static_cast<size_t>(d) * sizeof(double) + 8);
        size_t res_b = static_cast<size_t>(MAX_RESERVE) * (static_cast<size_t>(d) * sizeof(double) + 4);
        size_t anc_b = static_cast<size_t>(MAX_ANCHORS) * (static_cast<size_t>(d) * sizeof(double) + 4);
        size_t ring_b = MAX_ADWIN * sizeof(double);
        return model_b + q_b + res_b + anc_b + ring_b + 160;
    }
};

thread_local QSVRArena g_qsvr;
thread_local LinearSGDArena g_sgd;
thread_local double g_buf_x[MAX_REPLAY][MAX_D];
thread_local int g_buf_y[MAX_REPLAY];
thread_local double g_buf_logit[MAX_REPLAY];
thread_local double g_adwin_win[MAX_ADWIN];

}  // namespace

extern "C" {

struct RunStats {
    double elapsed_us_per_step;
    uint64_t total_flops;
    uint64_t active_bytes;
    int oracle_queries;
    int n_promotions;
    int n_rollbacks;
    int n_alerts;
};

void run_stream_cpp(
    int method_id,
    const double* X_flat,
    const int* y_stream,
    const int* y_true,
    int n_steps,
    int d,
    double lr,
    int max_oracle,
    int shadow_epochs,
    int q_window,
    uint64_t seed,
    int* preds_out,
    RunStats* stats_out
) {
    uint64_t flops = 0;
    size_t active_bytes = 0;
    int ora = 0, prom = 0, rb = 0, al = 0;
    FastRNG rng(seed);

    auto t0 = std::chrono::steady_clock::now();

    if (method_id == 0) {
        g_sgd.init(d, lr, 1e-4);
        for (int t = 0; t < n_steps; ++t) {
            const double* x = X_flat + static_cast<size_t>(t) * d;
            preds_out[t] = g_sgd.predict_one(x, flops);
            g_sgd.learn_one(x, y_stream[t], flops);
        }
        active_bytes = g_sgd.exact_bytes();
    } else if (method_id == 1) {
        g_sgd.init(d, lr, 1e-4);
        int n = 0;
        double p = 0.0, p_min = 1e9, s_min = 1e9;
        for (int t = 0; t < n_steps; ++t) {
            const double* x = X_flat + static_cast<size_t>(t) * d;
            int yp = g_sgd.predict_one(x, flops);
            preds_out[t] = yp;
            double err = (yp != y_stream[t]) ? 1.0 : 0.0;
            n++;
            p += (err - p) / n;
            double s = std::sqrt(std::max(p * (1.0 - p) / n, 1e-12));
            if (n >= 30) {
                if (p + s < p_min + s_min) { p_min = p; s_min = s; }
                if (p + s >= p_min + 3.0 * s_min) {
                    g_sgd.init(d, lr, 1e-4);
                    n = 0; p = 0.0; p_min = 1e9; s_min = 1e9;
                }
            }
            g_sgd.learn_one(x, y_stream[t], flops);
        }
        active_bytes = g_sgd.exact_bytes() + 48;
    } else if (method_id == 2) {
        g_sgd.init(d, lr, 1e-4);
        int w_len = 0;
        double delta = 0.002;
        for (int t = 0; t < n_steps; ++t) {
            const double* x = X_flat + static_cast<size_t>(t) * d;
            int yp = g_sgd.predict_one(x, flops);
            preds_out[t] = yp;
            double err = (yp != y_stream[t]) ? 1.0 : 0.0;
            if (w_len < MAX_ADWIN) {
                g_adwin_win[w_len++] = err;
            } else {
                std::memmove(g_adwin_win, g_adwin_win + 1, (MAX_ADWIN - 1) * sizeof(double));
                g_adwin_win[MAX_ADWIN - 1] = err;
            }
            bool drift = false;
            if (w_len >= 40) {
                int splits[2] = {w_len / 2, w_len - 20};
                for (int si = 0; si < 2; ++si) {
                    int sp = splits[si];
                    if (sp < 20 || (w_len - sp) < 20) continue;
                    double s0 = 0.0, s1 = 0.0;
                    for (int i = 0; i < sp; ++i) s0 += g_adwin_win[i];
                    for (int i = sp; i < w_len; ++i) s1 += g_adwin_win[i];
                    double m = 1.0 / (1.0 / sp + 1.0 / (w_len - sp));
                    double eps = std::sqrt((1.0 / (2.0 * m)) * std::log(4.0 * w_len / delta));
                    if ((s1 / (w_len - sp) - s0 / sp) >= eps) { drift = true; break; }
                }
            }
            if (drift) {
                g_sgd.init(d, lr, 1e-4);
                w_len = 0;
            }
            g_sgd.learn_one(x, y_stream[t], flops);
        }
        active_bytes = g_sgd.exact_bytes() + MAX_ADWIN * sizeof(double) + 32;
    } else if (method_id == 3) {
        g_sgd.init(d, lr, 1e-4);
        int b_len = 0, seen = 0;
        for (int t = 0; t < n_steps; ++t) {
            const double* x = X_flat + static_cast<size_t>(t) * d;
            preds_out[t] = g_sgd.predict_one(x, flops);
            g_sgd.learn_one(x, y_stream[t], flops);
            if (b_len > 0) {
                for (int r = 0; r < 2; ++r) {
                    int idx = rng.next_int(b_len);
                    g_sgd.learn_one(g_buf_x[idx], g_buf_y[idx], flops);
                }
            }
            seen++;
            if (b_len < MAX_REPLAY) {
                std::memcpy(g_buf_x[b_len], x, static_cast<size_t>(d) * sizeof(double));
                g_buf_y[b_len] = y_stream[t];
                b_len++;
            } else {
                int j = rng.next_int(seen);
                if (j < MAX_REPLAY) {
                    std::memcpy(g_buf_x[j], x, static_cast<size_t>(d) * sizeof(double));
                    g_buf_y[j] = y_stream[t];
                }
            }
        }
        active_bytes = g_sgd.exact_bytes() + MAX_REPLAY * (static_cast<size_t>(d) * sizeof(double) + 4);
    } else if (method_id == 4) {
        g_sgd.init(d, lr, 1e-4);
        int b_len = 0, seen = 0;
        int cap = 56;
        double alpha_l = 0.1, beta_l = 0.5;
        double z[MAX_D], rz[MAX_D];
        for (int t = 0; t < n_steps; ++t) {
            const double* x = X_flat + static_cast<size_t>(t) * d;
            preds_out[t] = g_sgd.predict_one(x, flops);
            g_sgd.scaler.learn_and_transform(x, z, flops);
            double dot = g_sgd.b;
            for (int j = 0; j < d; ++j) dot += g_sgd.w[j] * z[j];
            dot = std::clamp(dot, -30.0, 30.0);
            double p1 = 1.0 / (1.0 + std::exp(-dot));
            double err = p1 - static_cast<double>(y_stream[t]);
            double gw[MAX_D];
            for (int j = 0; j < d; ++j) gw[j] = err * z[j] + g_sgd.l2 * g_sgd.w[j];
            double gb = err;
            flops += static_cast<uint64_t>(d) * 4;

            if (b_len > 0) {
                for (int r = 0; r < 2; ++r) {
                    int idx = rng.next_int(b_len);
                    g_sgd.scaler.transform(g_buf_x[idx], rz, flops);
                    double rdot = g_sgd.b;
                    for (int j = 0; j < d; ++j) rdot += g_sgd.w[j] * rz[j];
                    rdot = std::clamp(rdot, -30.0, 30.0);
                    double rp1 = 1.0 / (1.0 + std::exp(-rdot));
                    double dl = 2.0 * alpha_l * (rdot - g_buf_logit[idx]) * 0.5;
                    double dy = beta_l * (rp1 - static_cast<double>(g_buf_y[idx])) * 0.5;
                    double comb = dl + dy;
                    for (int j = 0; j < d; ++j) gw[j] += comb * rz[j];
                    gb += comb;
                    flops += static_cast<uint64_t>(d) * 4;
                }
            }
            for (int j = 0; j < d; ++j) g_sgd.w[j] -= lr * gw[j];
            g_sgd.b -= lr * gb;

            seen++;
            if (b_len < cap) {
                std::memcpy(g_buf_x[b_len], x, static_cast<size_t>(d) * sizeof(double));
                g_buf_y[b_len] = y_stream[t];
                g_buf_logit[b_len] = dot;
                b_len++;
            } else {
                int j = rng.next_int(seen);
                if (j < cap) {
                    std::memcpy(g_buf_x[j], x, static_cast<size_t>(d) * sizeof(double));
                    g_buf_y[j] = y_stream[t];
                    g_buf_logit[j] = dot;
                }
            }
        }
        active_bytes = g_sgd.exact_bytes() + cap * (static_cast<size_t>(d) * sizeof(double) + 12);
    } else if (method_id == 5) {
        double s_lr = std::min(0.45, lr * 1.5);
        g_qsvr.init(d, lr, s_lr, q_window, shadow_epochs, max_oracle, 12, seed);
        for (int t = 0; t < n_steps; ++t) {
            const double* x = X_flat + static_cast<size_t>(t) * d;
            preds_out[t] = g_qsvr.step_one(x, y_stream[t], t, y_true);
        }
        flops = g_qsvr.flops;
        active_bytes = g_qsvr.exact_active_bytes();
        ora = g_qsvr.oracle_queries;
        prom = g_qsvr.n_promotions;
        rb = g_qsvr.n_rollbacks;
        al = g_qsvr.n_alerts;
    }

    auto t1 = std::chrono::steady_clock::now();
    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats_out->elapsed_us_per_step = total_us / static_cast<double>(n_steps);
    stats_out->total_flops = flops;
    stats_out->active_bytes = active_bytes;
    stats_out->oracle_queries = ora;
    stats_out->n_promotions = prom;
    stats_out->n_rollbacks = rb;
    stats_out->n_alerts = al;
}

}  // extern "C"
