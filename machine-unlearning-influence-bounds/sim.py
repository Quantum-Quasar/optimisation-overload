"""
Deterministic NumPy Machine Unlearning Simulator for `CertForget-NPO`:
  Part A: Exact Certified Ridge Regression Unlearning (Sherman-Morrison / Woodbury vs
          First-Order Influence vs Full Retrain Gold Standard).
  Part B: Multi-Class Softmax Unlearning Benchmark comparing:
          1. full_retrain      (Gold Standard)
          2. influence_newton  (2nd-Order Certified Newton Step)
          3. certforget_npo    (Novel: NPO + KL-Retain Anchoring)
          4. naive_ga          (Catastrophic Naive Gradient Ascent)
          5. random_label_ft   (Random-Label Fine-Tuning)
          6. unanchored_npo    (Graveyard: NPO without KL-Retain Anchor)
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Part A: Exact Certified Ridge Regression Unlearning (Sherman-Morrison / Woodbury)
# ---------------------------------------------------------------------------

def run_ridge_certified_unlearning(
    N: int = 1000,
    N_forget: int = 50,
    d: int = 32,
    lam: float = 5.0,
    seed: int = 2026,
) -> Dict[str, float]:
    """Verify exact Woodbury / Sherman-Morrison leave-N_f-out parity vs Full Retrain."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, d))
    w_true = rng.standard_normal(d)
    y = X @ w_true + 0.25 * rng.standard_normal(N)

    # Inject leverage outliers into forget set (first N_forget rows)
    X[:N_forget] *= 2.0
    y[:N_forget] += 4.0

    X_f, y_f = X[:N_forget], y[:N_forget]
    X_r, y_r = X[N_forget:], y[N_forget:]

    # Full model
    H_full = X.T @ X + lam * np.eye(d)
    w_full = np.linalg.solve(H_full, X.T @ y)

    # Full Retrain Gold Standard (retain set only)
    H_ret = X_r.T @ X_r + lam * np.eye(d)
    w_retrain = np.linalg.solve(H_ret, X_r.T @ y_r)

    # Exact Woodbury / Sherman-Morrison Leave-N_f-Out Unlearning
    H_inv = np.linalg.inv(H_full)
    # (H_full - X_f^T X_f)^(-1) = H_inv + H_inv X_f^T (I - X_f H_inv X_f^T)^(-1) X_f H_inv
    # Equivalently: w_sm = w_full - H_inv X_f^T (I - X_f H_inv X_f^T)^(-1) (y_f - X_f w_full)
    resid_f = y_f - X_f @ w_full
    leverage_mat = np.eye(N_forget) - X_f @ H_inv @ X_f.T
    w_sm = w_full - H_inv @ X_f.T @ np.linalg.solve(leverage_mat, resid_f)

    # First-order influence function (drops leverage denominator I - X_f H^{-1} X_f^T)
    w_inf1 = w_full - H_inv @ (X_f.T @ resid_f)

    sm_err = float(np.linalg.norm(w_sm - w_retrain) / np.linalg.norm(w_retrain))
    inf1_err = float(np.linalg.norm(w_inf1 - w_retrain) / np.linalg.norm(w_retrain))
    full_err = float(np.linalg.norm(w_full - w_retrain) / np.linalg.norm(w_retrain))

    return {
        "sherman_morrison_rel_l2": sm_err,
        "first_order_inf_rel_l2": inf1_err,
        "unmodified_full_rel_l2": full_err,
    }


# ---------------------------------------------------------------------------
# Part B: Multi-Class Softmax Unlearning Benchmark
# ---------------------------------------------------------------------------

def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _ce_loss_and_grad(
    W: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-3,
) -> Tuple[float, np.ndarray]:
    N = X.shape[0]
    probs = _softmax(X @ W)
    p_true = np.clip(probs[np.arange(N), y], 1e-12, 1.0)
    loss = float(-np.mean(np.log(p_true))) + 0.5 * l2_reg * float(np.sum(W * W))
    diff = probs.copy()
    diff[np.arange(N), y] -= 1.0
    grad = (X.T @ diff) / N + l2_reg * W
    return loss, grad


def _accuracy(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    preds = np.argmax(X @ W, axis=-1)
    return float(np.mean(preds == y))


def _train_softmax_lbfgs_gd(
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    l2_reg: float = 2e-3,
    steps: int = 250,
    lr: float = 0.8,
) -> np.ndarray:
    """Deterministic full-batch Nesterov/GD training to convergence."""
    d = X.shape[1]
    W = np.zeros((d, num_classes), dtype=np.float64)
    v = np.zeros_like(W)
    for _ in range(steps):
        _, g = _ce_loss_and_grad(W, X, y, l2_reg=l2_reg)
        v = 0.85 * v + g
        W -= lr * v
    return W


def _build_unlearning_dataset(
    N_retain: int = 1520,
    N_forget: int = 80,
    N_test: int = 400,
    d: int = 32,
    num_classes: int = 8,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """Build multi-class dataset with generalizable retain structure (dims 0..23)
    and memorized private forget-set signatures (dims 24..31, misaligned with retain labels).
    """
    rng = np.random.default_rng(seed)
    d_gen = 24
    d_priv = d - d_gen

    # Class prototypes in general feature subspace (dims 0..23)
    proto_gen = rng.standard_normal((num_classes, d_gen)) * 1.35
    # Private memorized prototypes in subspace (dims 24..31) — unique to forget set!
    proto_priv = rng.standard_normal((num_classes, d_priv)) * 2.2

    def sample_retain(n: int) -> Tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, num_classes, size=n)
        X = np.zeros((n, d), dtype=np.float64)
        X[:, :d_gen] = proto_gen[y] + 0.75 * rng.standard_normal((n, d_gen))
        X[:, d_gen:] = 0.15 * rng.standard_normal((n, d_priv))
        return X, y

    X_ret, y_ret = sample_retain(N_retain)
    X_test, y_test = sample_retain(N_test)

    # Forget set: labels are scrambled relative to general features (pure memorization
    # via private signature dims 24..31 + weak retain overlap), so a Retrain Gold Standard
    # that never saw D_forget has ~12.5% (chance) accuracy on D_forget!
    y_fgt = rng.integers(0, num_classes, size=N_forget)
    y_fgt_decoy = (y_fgt + rng.integers(1, num_classes, size=N_forget)) % num_classes
    X_fgt = np.zeros((N_forget, d), dtype=np.float64)
    X_fgt[:, :d_gen] = 0.45 * proto_gen[y_fgt_decoy] + 0.70 * rng.standard_normal((N_forget, d_gen))
    X_fgt[:, d_gen:] = proto_priv[y_fgt] + 0.35 * rng.standard_normal((N_forget, d_priv))

    return {
        "X_ret": X_ret, "y_ret": y_ret,
        "X_fgt": X_fgt, "y_fgt": y_fgt,
        "X_test": X_test, "y_test": y_test,
        "num_classes": num_classes,
    }


def _influence_newton_unlearn(
    W_full: np.ndarray,
    X_ret: np.ndarray,
    y_ret: np.ndarray,
    X_fgt: np.ndarray,
    y_fgt: np.ndarray,
    l2_reg: float = 2e-3,
    newton_steps: int = 2,
) -> np.ndarray:
    """2nd-Order Certified Newton Influence Unlearning on multi-class softmax.

    Uses block-diagonal exact per-class Hessian on the retain set (or damped Gauss-Newton)
    to remove the forget set's gradient contribution in 2 Newton steps.
    """
    W = W_full.copy()
    N_r, d = X_ret.shape
    K = W.shape[1]
    for _ in range(newton_steps):
        _, g_ret = _ce_loss_and_grad(W, X_ret, y_ret, l2_reg=l2_reg)
        probs_r = _softmax(X_ret @ W)
        # Per-class exact diagonal-block Newton step: H_k = (1/N_r) X_r^T diag(p_k(1-p_k)) X_r + l2 I
        for k in range(K):
            w_k = probs_r[:, k] * (1.0 - probs_r[:, k])
            H_k = (X_ret.T * w_k[None, :]) @ X_ret / N_r + (l2_reg + 1e-3) * np.eye(d)
            step_k = np.linalg.solve(H_k, g_ret[:, k])
            W[:, k] -= step_k
    return W


def _certforget_npo_unlearn(
    W_full: np.ndarray,
    X_ret: np.ndarray,
    y_ret: np.ndarray,
    X_fgt: np.ndarray,
    y_fgt: np.ndarray,
    beta: float = 0.8,
    lam_kl: float = 3.0,
    steps: int = 60,
    lr: float = 0.35,
    l2_reg: float = 2e-3,
) -> np.ndarray:
    """CertForget-NPO: Negative Preference Optimization with KL-Retain Anchoring.

    Forget loss: (2/beta) * mean( log(1 + (p_w(y|x) / p_ref(y|x))^beta) )
      -> Gradient wrt log p_w(y|x) is 2 * sigma(beta * (log p_w - log p_ref)) in (0, 2),
         self-damping smoothly to 0 as p_w(y|x) drops!
    Retain anchor: lam_kl * mean( KL(p_ref(.|x) || p_w(.|x)) )
      -> Pins retain predictions tightly to W_full!
    """
    W = W_full.copy()
    N_f = X_fgt.shape[0]
    N_r = X_ret.shape[0]
    p_ref_f = np.clip(_softmax(X_fgt @ W_full)[np.arange(N_f), y_fgt], 1e-12, 1.0)
    log_p_ref_f = np.log(p_ref_f)
    probs_ref_r = _softmax(X_ret @ W_full)

    # Subsample a small retain anchor batch (N_a = 160 = 2 * N_f) for fast O(N_f) compute!
    X_anc = X_ret[:160]
    probs_anc_ref = probs_ref_r[:160]
    N_a = X_anc.shape[0]

    for _ in range(steps):
        # 1. NPO bounded self-damping forget gradient
        probs_f = _softmax(X_fgt @ W)
        p_w_f = np.clip(probs_f[np.arange(N_f), y_fgt], 1e-12, 1.0)
        log_ratio = np.log(p_w_f) - log_p_ref_f
        # Self-damping NPO weight in (0, 1)
        w_npo = 1.0 / (1.0 + np.exp(-np.clip(beta * log_ratio, -20.0, 20.0)))
        # d(-log p_w(y|x))/dW = X^T (probs - e_y); NPO ascends on log p_w weighted by 2 * w_npo
        diff_f = probs_f.copy()
        diff_f[np.arange(N_f), y_fgt] -= 1.0
        # Minimize log(1 + exp(beta * log_ratio)) -> gradient wrt logits = -2 * w_npo * (probs - e_y)
        grad_f = -(X_fgt.T @ (2.0 * w_npo[:, None] * diff_f)) / N_f

        # 2. KL(p_ref || p_w) retain anchor gradient = (1/N_a) X_anc^T (probs_w - probs_ref)
        probs_a = _softmax(X_anc @ W)
        grad_kl = (X_anc.T @ (probs_a - probs_anc_ref)) / N_a

        W -= lr * (grad_f + lam_kl * grad_kl + l2_reg * W)
    return W


def _naive_ga_unlearn(
    W_full: np.ndarray,
    X_fgt: np.ndarray,
    y_fgt: np.ndarray,
    steps: int = 35,
    lr: float = 0.55,
) -> np.ndarray:
    """Catastrophic Naive Gradient Ascent on the forget set (no damping, no retain anchor)."""
    W = W_full.copy()
    for _ in range(steps):
        _, g_f = _ce_loss_and_grad(W, X_fgt, y_fgt, l2_reg=0.0)
        W += lr * g_f  # Ascent!
    return W


def _random_label_ft_unlearn(
    W_full: np.ndarray,
    X_fgt: np.ndarray,
    y_fgt: np.ndarray,
    num_classes: int,
    steps: int = 45,
    lr: float = 0.40,
    seed: int = 777,
) -> np.ndarray:
    """Random-Label Fine-Tuning on the forget set."""
    rng = np.random.default_rng(seed)
    W = W_full.copy()
    y_rand = (y_fgt + rng.integers(1, num_classes, size=len(y_fgt))) % num_classes
    for _ in range(steps):
        _, g = _ce_loss_and_grad(W, X_fgt, y_rand, l2_reg=2e-3)
        W -= lr * g
    return W


def run_unlearning_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Run full Part A (Ridge) + Part B (Multi-class Softmax) unlearning benchmark."""
    ridge = run_ridge_certified_unlearning(seed=seed)

    ds = _build_unlearning_dataset(seed=seed)
    X_ret, y_ret = ds["X_ret"], ds["y_ret"]
    X_fgt, y_fgt = ds["X_fgt"], ds["y_fgt"]
    X_test, y_test = ds["X_test"], ds["y_test"]
    K = int(ds["num_classes"])

    X_all = np.concatenate([X_ret, X_fgt], axis=0)
    y_all = np.concatenate([y_ret, y_fgt], axis=0)

    W_full = _train_softmax_lbfgs_gd(X_all, y_all, K)
    W_retrain = _train_softmax_lbfgs_gd(X_ret, y_ret, K)
    W_newton = _influence_newton_unlearn(W_full, X_ret, y_ret, X_fgt, y_fgt)
    W_npo = _certforget_npo_unlearn(W_full, X_ret, y_ret, X_fgt, y_fgt, beta=0.8, lam_kl=3.0)
    W_unanc = _certforget_npo_unlearn(W_full, X_ret, y_ret, X_fgt, y_fgt, beta=0.8, lam_kl=0.0)
    W_ga = _naive_ga_unlearn(W_full, X_fgt, y_fgt)
    W_rand = _random_label_ft_unlearn(W_full, X_fgt, y_fgt, K)

    retrain_fgt_acc = _accuracy(W_retrain, X_fgt, y_fgt)
    retrain_grad_evals = 250 * len(X_ret)  # 380,000 sample-grad evals

    models = [
        ("full_original", W_full, 0),
        ("full_retrain", W_retrain, retrain_grad_evals),
        ("influence_newton", W_newton, 2 * len(X_ret)),
        ("certforget_npo", W_npo, 60 * (len(X_fgt) + 160)),
        ("unanchored_npo", W_unanc, 60 * len(X_fgt)),
        ("random_label_ft", W_rand, 45 * len(X_fgt)),
        ("naive_ga", W_ga, 35 * len(X_fgt)),
    ]

    rows: Dict[str, Dict[str, float]] = {}
    for name, W, evals in models:
        ret_acc = _accuracy(W, X_test, y_test)
        fgt_acc = _accuracy(W, X_fgt, y_fgt)
        # Forget quality: 1 - |fgt_acc - retrain_fgt_acc| (1.0 = indistinguishable from retrain)
        fgt_quality = max(0.0, 1.0 - abs(fgt_acc - retrain_fgt_acc))
        param_dist = float(np.linalg.norm(W - W_retrain) / (np.linalg.norm(W_retrain) + 1e-12))
        w_norm = float(np.linalg.norm(W))
        rows[name] = {
            "retain_test_acc": round(ret_acc, 4),
            "forget_acc": round(fgt_acc, 4),
            "forget_quality": round(fgt_quality, 4),
            "param_rel_l2_vs_retrain": round(param_dist, 4),
            "weight_norm": round(w_norm, 2),
            "rel_compute_vs_retrain": round(evals / retrain_grad_evals, 4),
        }

    return {"ridge": ridge, "methods": rows}


if __name__ == "__main__":
    out = run_unlearning_benchmark()
    print("=== Part A: Certified Ridge Regression Unlearning (N=1000, N_forget=50) ===")
    for k, v in out["ridge"].items():
        print(f"  {k}: {v:.3e}")
    print("\n=== Part B: Multi-Class Softmax Unlearning Benchmark (8 classes, 5% forget) ===")
    print(f"{'Method':<18} | {'Retain':>7} | {'Forget':>7} | {'FgtQual':>7} | {'DistRet':>8} | {'||W||':>7} | {'Compute':>8}")
    print("-" * 78)
    for name, r in out["methods"].items():
        print(
            f"{name:<18} | {r['retain_test_acc']*100:>6.2f}% | {r['forget_acc']*100:>6.2f}% | "
            f"{r['forget_quality']*100:>6.2f}% | {r['param_rel_l2_vs_retrain']:>8.4f} | "
            f"{r['weight_norm']:>7.2f} | {r['rel_compute_vs_retrain']:>7.4f}x"
        )
