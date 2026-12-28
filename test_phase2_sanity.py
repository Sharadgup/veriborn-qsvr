"""Phase 2 Sanity & Killer-Test Verification Suite for VeriBORN v2.0 (QSVR + Decoupled OOD)."""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from veriborn_v2 import (
    OnlineLinearSGD,
    QSVRConfig,
    QSVRClassifier,
    EuclideanOOD,
    RelativeMahalanobisOOD,
    L2KNNOOD,
)


def _make_linear_stream(n_steps: int, n_features: int, w_true: np.ndarray, rng: np.random.Generator, noise: float = 0.03):
    X = rng.normal(0.0, 1.0, size=(n_steps, n_features))
    logits = X @ w_true
    y = (logits >= 0.0).astype(int)
    if noise > 0.0:
        flip = rng.random(n_steps) < noise
        y = np.where(flip, 1 - y, y)
    return X, y


class TestPhase2Sanity(unittest.TestCase):
    def test_1_permanent_rule_flip_recovery(self):
        """Claude's v1.0 killer test: permanent rule flip halfway through stream.
        v1.0 collapsed to 27.6%; QSVR must promote the shadow model and recover >78%."""
        n_seeds = 20
        d = 6
        post_accs_qsvr = []
        post_accs_sgd = []
        oracle_fractions = []
        promotions = 0

        for seed in range(n_seeds):
            rng = np.random.default_rng(100 + seed)
            w = rng.normal(0, 1, size=d)
            w = w / np.linalg.norm(w)
            X1, y1 = _make_linear_stream(200, d, w, rng, noise=0.02)
            X2, y2 = _make_linear_stream(250, d, -w, rng, noise=0.02)  # Permanent rule flip!
            X = np.vstack([X1, X2])
            y_true = np.concatenate([y1, y2])

            cfg = QSVRConfig(n_features=d, max_oracle_budget=40, queries_per_check=12)
            qsvr = QSVRClassifier(cfg, seed=seed)
            sgd = OnlineLinearSGD(n_features=d, lr=0.2)

            qsvr_preds_post = []
            sgd_preds_post = []

            for t in range(len(X)):
                # Oracle knows true label of quarantined point
                def make_oracle(t_now):
                    def _oracle(x_q, q_idx):
                        return int((np.dot(x_q, -w if t_now >= 200 else w)) >= 0.0)
                    return _oracle

                log = qsvr.learn_one(X[t], int(y_true[t]), oracle_fn=make_oracle(t))
                p_sgd = sgd.predict_one(X[t])
                sgd.learn_one(X[t], int(y_true[t]))
                if t >= 260:  # Post-recovery window
                    qsvr_preds_post.append(log.y_pred == y_true[t])
                    sgd_preds_post.append(p_sgd == y_true[t])

            post_accs_qsvr.append(float(np.mean(qsvr_preds_post)))
            post_accs_sgd.append(float(np.mean(sgd_preds_post)))
            oracle_fractions.append(qsvr.oracle_queries / len(X))
            promotions += qsvr.n_promotions

        mean_qsvr = float(np.mean(post_accs_qsvr))
        mean_sgd = float(np.mean(post_accs_sgd))
        mean_oracle_pct = 100.0 * float(np.mean(oracle_fractions))
        print(
            f"\n[Test 1 — Permanent Rule-Flip (20 seeds)] "
            f"QSVR post-drift={mean_qsvr*100:.2f}% | Unguarded SGD={mean_sgd*100:.2f}% | "
            f"Oracle budget used={mean_oracle_pct:.2f}% | Promotions={promotions}/{n_seeds}"
        )
        self.assertGreater(mean_qsvr, 0.80)
        self.assertLess(mean_oracle_pct, 6.0)

    def test_2_burst_label_flip_poisoning_rollback(self):
        """Burst poisoning attack (100% flipped labels during steps 200..280) while true rule stays w.
        QSVR must rollback and protect incumbent accuracy; unguarded SGD gets corrupted."""
        n_seeds = 20
        d = 6
        qsvr_attack_accs = []
        sgd_attack_accs = []
        rollbacks = 0

        for seed in range(n_seeds):
            rng = np.random.default_rng(200 + seed)
            w = rng.normal(0, 1, size=d)
            w = w / np.linalg.norm(w)
            X, y_true = _make_linear_stream(400, d, w, rng, noise=0.02)
            y_stream = y_true.copy()
            y_stream[200:280] = 1 - y_stream[200:280]  # 80-step poisoned burst!

            cfg = QSVRConfig(n_features=d, max_oracle_budget=40, queries_per_check=12)
            qsvr = QSVRClassifier(cfg, seed=seed)
            sgd = OnlineLinearSGD(n_features=d, lr=0.2)

            qsvr_ok = []
            sgd_ok = []
            for t in range(len(X)):
                def _oracle(x_q, q_idx):
                    return int(np.dot(x_q, w) >= 0.0)

                log = qsvr.learn_one(X[t], int(y_stream[t]), oracle_fn=_oracle)
                p_sgd = sgd.predict_one(X[t])
                sgd.learn_one(X[t], int(y_stream[t]))
                if 200 <= t < 300:
                    qsvr_ok.append(log.y_pred == y_true[t])
                    sgd_ok.append(p_sgd == y_true[t])

            qsvr_attack_accs.append(float(np.mean(qsvr_ok)))
            sgd_attack_accs.append(float(np.mean(sgd_ok)))
            rollbacks += qsvr.n_rollbacks

        mean_qsvr = float(np.mean(qsvr_attack_accs))
        mean_sgd = float(np.mean(sgd_attack_accs))
        print(
            f"[Test 2 — Burst Poisoning (20 seeds)] "
            f"QSVR true-acc={mean_qsvr*100:.2f}% | Unguarded SGD={mean_sgd*100:.2f}% | "
            f"Verified Rollbacks={rollbacks}"
        )
        self.assertGreater(mean_qsvr, mean_sgd + 0.25)
        self.assertGreaterEqual(rollbacks, n_seeds)

    def test_3_clean_stationary_zero_opportunity_cost(self):
        """Addressing RAR's 11/13 opportunity-cost trap: on a clean stationary stream,
        QSVR should incur ~0 false rollbacks and near-zero oracle cost."""
        rng = np.random.default_rng(300)
        d = 6
        w = rng.normal(0, 1, size=d)
        X, y = _make_linear_stream(400, d, w, rng, noise=0.02)
        cfg = QSVRConfig(n_features=d, max_oracle_budget=40)
        qsvr = QSVRClassifier(cfg, seed=0)
        sgd = OnlineLinearSGD(n_features=d, lr=0.2)

        q_acc, s_acc = [], []
        for t in range(len(X)):
            log = qsvr.learn_one(X[t], int(y[t]), oracle_fn=lambda x_q, idx: int(np.dot(x_q, w) >= 0.0))
            p_s = sgd.predict_one(X[t])
            sgd.learn_one(X[t], int(y[t]))
            if t >= 100:
                q_acc.append(log.y_pred == y[t])
                s_acc.append(p_s == y[t])

        print(
            f"[Test 3 — Clean Stationary] QSVR={np.mean(q_acc)*100:.2f}% | "
            f"SGD={np.mean(s_acc)*100:.2f}% | Oracle queries={qsvr.oracle_queries} | "
            f"Rollbacks={qsvr.n_rollbacks} | Memory={qsvr.memory_bytes()} bytes"
        )
        self.assertLessEqual(abs(float(np.mean(q_acc)) - float(np.mean(s_acc))), 0.02)
        self.assertEqual(qsvr.n_rollbacks, 0)

    def test_4_decoupled_near_ood_beats_static_euclidean(self):
        """Near-OOD separation sanity: Relative Mahalanobis / L2-kNN vs static Euclidean."""
        rng = np.random.default_rng(400)
        d = 6
        # Anisotropic ID classes (large background variance on dims 2..5, tight class signal on dims 0..1)
        X0 = rng.normal(0, 1, size=(200, d))
        X0[:, 0] = rng.normal(-2.0, 0.3, size=200)
        X0[:, 2:] *= 3.0
        X1 = rng.normal(0, 1, size=(200, d))
        X1[:, 0] = rng.normal(+2.0, 0.3, size=200)
        X1[:, 2:] *= 3.0

        euc = EuclideanOOD(d)
        rmd = RelativeMahalanobisOOD(d, n_classes=2)
        knn = L2KNNOOD(d, k=10)
        for x in X0:
            euc.update(x, 0)
            rmd.update(x, 0)
            knn.update(x, 0)
        for x in X1:
            euc.update(x, 1)
            rmd.update(x, 1)
            knn.update(x, 1)

        # Near-OOD sits right between the two classes along dim 0 (0.0) with low norm!
        X_id_test = np.vstack([X0[:50], X1[:50]])
        X_near_ood = rng.normal(0, 0.4, size=(100, d))  # Near center -> fools naive Euclidean!

        def _auroc(scorer):
            id_s = np.array([scorer.score_id(x) for x in X_id_test])
            ood_s = np.array([scorer.score_id(x) for x in X_near_ood])
            return float(np.mean(id_s[:, None] > ood_s[None, :]))

        auc_euc = _auroc(euc)
        auc_rmd = _auroc(rmd)
        auc_knn = _auroc(knn)
        print(
            f"[Test 4 — Near-OOD AUROC] Static Euclidean={auc_euc:.3f} | "
            f"Relative Mahalanobis={auc_rmd:.3f} | L2-kNN={auc_knn:.3f}"
        )
        self.assertGreater(auc_rmd, auc_euc + 0.30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
