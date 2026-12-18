"""Optimizers and falsification routines for Frontier #4:
Scale-Invariant Second-Order + 2:4 Sparse Co-Design (AdaFreq-SOAP x DD-T24).

Implements:
- Novel Algorithm 1: SparsityAware-AdaSOAP-T24
  1. Subspace-Projected Masked Kronecker Preconditioning: both (L, R) curvature
     and rotated SOAP updates use G_act = M * G, eliminating pruned-coordinate
     gradient leakage through non-diagonal Q_L, Q_R so W*_M is an exact fixed point.
  2. Standard-Coordinate First Moment + Doubly-Stochastic Variance Transport:
     maintains first moment m in standard coordinates (exact projection
     m_rot = Q_L^T m Q_R with zero rotation lag) and transports second moment v
     across eigenbasis refreshes via doubly-stochastic (U_L^2) v (U_R^2)^T,
     preserving v >= 0 and exact total variance energy without denominator blow-up.
  3. Phase-Synchronized Transition Refresh + Hysteresis-Coupled Drift Gate +
     Decoupled Coordinate-Wise Damped SR-STE on pruned weights (1 - M).
- Baselines: AdamW-Dense, AdamW-T24 (DD-T24 with AdamW)
- Falsified Dead Ends:
  F1: NaiveSOAP-T24 (uncoordinated SOAP + un-damped ambient STE + unmasked L/R)
  F2: RotatedBasis-T24 (in t24_masks.py: 2:4 pruning inside rotated Kronecker basis)
  F3: BF16 Coupled Newton-Schulz p=4 on masked ill-conditioned curvature blocks
  F4: StaleSOAP-T24 (dense-phase eigenbasis & ambient rotation reused blindly after sparse transition)
"""

from __future__ import annotations

import numpy as np

from t24_masks import (
    exact_transposable_24_mask,
    hysteresis_transposable_24_mask,
    mask_flip_rate,
    verify_t24_hardware_validity,
)


def offdiag_drift_fast(C: np.ndarray) -> float:
    """Exact O(d^2) zero-GEMM off-diagonal Frobenius energy fraction of symmetric C:
        Delta(C) = sqrt(max(0, ||C||_F^2 - ||diag(C)||_2^2)) / (||C||_F + eps)
    """
    frob_sq = float(np.sum(C * C))
    if frob_sq <= 1e-30:
        return 0.0
    diag = np.diag(C)
    diag_sq = float(np.sum(diag * diag))
    off_sq = max(0.0, frob_sq - diag_sq)
    return float(np.sqrt(off_sq / frob_sq))


def offdiag_drift_direct(C: np.ndarray) -> float:
    """Direct reference O(d^2) off-diagonal Frobenius fraction for parity testing."""
    frob = float(np.linalg.norm(C, "fro"))
    if frob <= 1e-30:
        return 0.0
    off = C - np.diag(np.diag(C))
    return float(np.linalg.norm(off, "fro") / frob)


def _eigh_desc(A: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Symmetric eigendecomposition returning orthonormal eigenvectors Q."""
    sym = 0.5 * (A + A.T)
    if eps > 0.0:
        sym = sym + eps * np.eye(A.shape[0], dtype=A.dtype)
    _, Q = np.linalg.eigh(sym)
    return Q


def transport_soap_variance(
    v_rot: np.ndarray,
    QL_old: np.ndarray,
    QR_old: np.ndarray,
    QL_new: np.ndarray,
    QR_new: np.ndarray,
) -> np.ndarray:
    """Doubly-stochastic orthogonal variance transport across eigenbasis refresh:
      U_L = QL_new^T QL_old,  U_R = QR_new^T QR_old  (both orthogonal)
      v_new = (U_L^2) v_rot (U_R^2)^T
    Preserves v_new >= 0 and sum(v_new) == sum(v_rot) exactly (up to FP64 roundoff).
    """
    UL = QL_new.T @ QL_old
    UR = QR_new.T @ QR_old
    v_new = (UL * UL) @ v_rot @ (UR * UR).T
    return np.maximum(v_new, 0.0)


def _to_bf16(x: np.ndarray) -> np.ndarray:
    """Simulate IEEE-754 BF16 rounding (truncate FP32 mantissa to 7 bits with RNE)."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32)


def coupled_newton_inv4(
    A: np.ndarray,
    eps: float = 1e-6,
    max_iters: int = 25,
    tol: float = 1e-4,
    dtype_mode: str = "fp32",
) -> tuple[np.ndarray, int, float]:
    """Coupled Newton-Schulz iteration for A^(-1/4) (Shampoo root).

    Supports dtype_mode in {'fp64', 'fp32', 'bf16'}.
    Returns (X, iters, rel_err_vs_fp64_eigh).
    """
    A64 = 0.5 * (A + A.T) + eps * np.eye(A.shape[0], dtype=np.float64)
    evals, evecs = np.linalg.eigh(A64)
    evals = np.maximum(evals, 1e-15)
    X_ref = (evecs * (evals ** (-0.25))) @ evecs.T

    norm_inf = float(np.max(np.sum(np.abs(A64), axis=1)))
    norm_f = float(np.linalg.norm(A64, "fro"))
    lmax_ub = min(norm_inf, norm_f)
    c = max(lmax_ub / 2.5, 1e-12)

    I = np.eye(A.shape[0], dtype=np.float64)
    if dtype_mode == "fp64":
        M = A64 / c
        X = (c ** (-0.25)) * I
        for it in range(1, max_iters + 1):
            S = 1.25 * I - 0.25 * M
            X = X @ S
            S2 = S @ S
            M = (S2 @ S2) @ M
            if float(np.linalg.norm(M - I, "fro") / np.sqrt(A.shape[0])) < tol:
                break
        rel_err = float(np.linalg.norm(X - X_ref, "fro") / np.linalg.norm(X_ref, "fro"))
        return X, it, rel_err

    elif dtype_mode == "fp32":
        I32 = np.eye(A.shape[0], dtype=np.float32)
        M = (A64 / c).astype(np.float32)
        X = (np.float32(c ** (-0.25)) * I32).astype(np.float32)
        for it in range(1, max_iters + 1):
            S = np.float32(1.25) * I32 - np.float32(0.25) * M
            X = X @ S
            S2 = S @ S
            M = (S2 @ S2) @ M
            if float(np.linalg.norm(M - I32, "fro") / np.sqrt(A.shape[0])) < tol:
                break
        rel_err = float(np.linalg.norm(X.astype(np.float64) - X_ref, "fro") / np.linalg.norm(X_ref, "fro"))
        return X.astype(np.float64), it, rel_err

    elif dtype_mode == "bf16":
        I32 = np.eye(A.shape[0], dtype=np.float32)
        M = _to_bf16(A64 / c)
        X = _to_bf16(np.float32(c ** (-0.25)) * I32)
        with np.errstate(over="ignore", invalid="ignore"):
            for it in range(1, max_iters + 1):
                S = _to_bf16(np.float32(1.25) * I32 - np.float32(0.25) * M)
                X = _to_bf16(X @ S)
                S2 = _to_bf16(S @ S)
                S4 = _to_bf16(S2 @ S2)
                M = _to_bf16(S4 @ M)
                if not np.all(np.isfinite(X)) or float(np.linalg.norm(X, "fro")) > 1e6:
                    break
                if float(np.linalg.norm(M - I32, "fro") / np.sqrt(A.shape[0])) < tol:
                    break
        if not np.all(np.isfinite(X)):
            rel_err = float("inf")
        else:
            rel_err = float(np.linalg.norm(X.astype(np.float64) - X_ref, "fro") / np.linalg.norm(X_ref, "fro"))
        return X.astype(np.float64), it, rel_err
    else:
        raise ValueError(f"Unknown dtype_mode: {dtype_mode}")


def bf16_coupled_newton_masked_falsification(
    kappas: tuple[float, ...] = (1e1, 1e2, 1e3, 1e4, 1e5),
    dim: int = 32,
    eps: float = 1e-6,
    seed: int = 77,
) -> list[dict]:
    """Dead End F3: Test BF16 vs FP32 Coupled Newton-Schulz p=4 on masked
    ill-conditioned Kronecker curvature blocks L_mask = (M * G)(M * G)^T + eps I.
    """
    rng = np.random.default_rng(seed)
    results = []
    for kappa in kappas:
        Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        sv = np.geomspace(1.0, 1.0 / np.sqrt(kappa), dim)
        G_dense = Q @ np.diag(sv) @ rng.standard_normal((dim, dim))
        M_t24, _ = exact_transposable_24_mask(G_dense)
        G_mask = M_t24 * G_dense
        L_mask = G_mask @ G_mask.T
        evals, evecs = np.linalg.eigh(L_mask)
        evals_clipped = np.geomspace(1.0 / kappa, 1.0, dim)
        A_block = (evecs * evals_clipped) @ evecs.T

        _, it_fp32, err_fp32 = coupled_newton_inv4(A_block, eps=eps, max_iters=30, tol=1e-4, dtype_mode="fp32")
        _, it_bf16, err_bf16 = coupled_newton_inv4(A_block, eps=eps, max_iters=30, tol=1e-4, dtype_mode="bf16")
        results.append({
            "kappa": float(kappa),
            "fp32_iters": int(it_fp32),
            "fp32_rel_err": float(err_fp32),
            "bf16_iters": int(it_bf16),
            "bf16_rel_err": float(err_bf16),
            "bf16_diverged": bool((not np.isfinite(err_bf16)) or err_bf16 > 0.1),
        })
    return results


def run_optimization(
    workload,
    method: str,
    steps: int = 200,
    lr: float = 2e-2,
    weight_decay: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.95,
    beta_soap: float = 0.95,
    eps: float = 1e-8,
    warmup_frac: float = 0.20,
    lock_frac: float = 0.35,
    hyst_tau: float = 0.08,
    drift_thresh: float = 0.22,
    t_min: int = 15,
    flip_refresh_thresh: float = 0.05,
    sr_ste_decay: float = 1e-2,
    ste_damp: float = 0.30,
) -> dict:
    """Run one deterministic training trajectory and return metrics + history.

    Supported methods:
      - 'adamw_dense': Dense AdamW baseline
      - 'adamw_t24': DD-T24 (20% dense warmup -> 80% ExactT24-HystSTE) + AdamW
      - 'sparsity_aware_adasoap_t24': Novel Algorithm 1 (SparsityAware-AdaSOAP-T24)
      - 'naive_soap_t24': Dead End F1 (Uncoordinated SOAP + un-damped ambient STE + unmasked L/R)
      - 'stale_soap_t24': Dead End F4 (Dense-phase eigenbasis & ambient rotation reused blindly)
    """
    params = workload.init_params()
    names = list(params.keys())

    # Standard-coordinate first moment m (exact SOAP) and rotated second moment v
    m = {k: np.zeros_like(params[k]) for k in names}
    v = {k: np.zeros_like(params[k]) for k in names}

    # Lightweight coordinate-wise STE moments for pruned weights (decoupled from Kronecker basis)
    m_pruned = {k: np.zeros_like(params[k]) for k in names}
    v_pruned = {k: np.zeros_like(params[k]) for k in names}

    # SOAP Kronecker states
    use_soap = method in ("sparsity_aware_adasoap_t24", "naive_soap_t24", "stale_soap_t24")
    L = {k: np.eye(params[k].shape[0]) * 1e-4 for k in names}
    R = {k: np.eye(params[k].shape[1]) * 1e-4 for k in names}
    QL = {k: np.eye(params[k].shape[0]) for k in names}
    QR = {k: np.eye(params[k].shape[1]) for k in names}
    CL = {k: np.eye(params[k].shape[0]) * 1e-4 for k in names}
    CR = {k: np.eye(params[k].shape[1]) * 1e-4 for k in names}
    last_refresh = {k: -1000 for k in names}
    cum_flips_since_refresh = {k: 0.0 for k in names}

    # Sparse T24 states
    use_sparse = method != "adamw_dense"
    t_warm = int(round(steps * warmup_frac)) if method != "naive_soap_t24" else 0
    t_lock = steps - int(round(steps * lock_frac))
    ema_u = {k: params[k] * params[k] for k in names}
    prev_pat = {k: None for k in names}
    prev_mask = {k: None for k in names}
    masks = {k: np.ones_like(params[k]) for k in names}

    loss_history = []
    flip_rates = []
    late_flip_rates = []
    eigh_refreshes = 0
    sparse_phase_eigh_refreshes = 0
    lock_phase_eigh_refreshes = 0
    valid_t24_steps = 0
    sparse_steps = 0

    for step in range(1, steps + 1):
        if hasattr(workload, "set_step"):
            workload.set_step(step)
        # Gentle cosine LR schedule down to 35% of peak LR
        lr_t = lr * (0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / max(steps - 1, 1))))

        in_sparse = use_sparse and (step > t_warm)
        in_lock = in_sparse and (step >= t_lock) and (method in ("adamw_t24", "sparsity_aware_adasoap_t24", "stale_soap_t24"))
        just_entered_sparse = use_sparse and (step == t_warm + 1)

        # 1. Update T24 masks if in sparse phase
        step_flips = []
        if in_sparse:
            sparse_steps += 1
            for k in names:
                W = params[k]
                if method == "naive_soap_t24":
                    new_m, new_p = exact_transposable_24_mask(W)
                else:
                    ema_u[k] = 0.9 * ema_u[k] + 0.1 * (W * W)
                    if in_lock and prev_mask[k] is not None:
                        new_m, new_p = prev_mask[k], prev_pat[k]
                    elif just_entered_sparse:
                        new_m, new_p = exact_transposable_24_mask(W)
                    else:
                        new_m, new_p = hysteresis_transposable_24_mask(ema_u[k], prev_pat[k], tau=hyst_tau)

                fr = mask_flip_rate(prev_mask[k], new_m)
                if not just_entered_sparse:
                    step_flips.append(fr)
                    cum_flips_since_refresh[k] += fr
                masks[k] = new_m
                prev_mask[k] = new_m
                prev_pat[k] = new_p

            if step_flips:
                mean_fr = float(np.mean(step_flips))
                flip_rates.append(mean_fr)
                if step >= t_lock:
                    late_flip_rates.append(mean_fr)

        # 2. Forward & backward on effective weights (M * W in sparse phase)
        eff_params = {k: (masks[k] * params[k] if in_sparse else params[k]) for k in names}
        if in_sparse:
            all_valid = all(verify_t24_hardware_validity(eff_params[k])["valid"] for k in names)
            if all_valid:
                valid_t24_steps += 1

        loss, grads = workload.loss_and_grads(eff_params)
        loss_history.append(float(loss))

        # 3. Optimizer step
        for k in names:
            W = params[k]
            G = grads[k]
            M = masks[k]

            if not use_soap:
                # AdamW (dense or DD-T24)
                m[k] = beta1 * m[k] + (1.0 - beta1) * G
                v[k] = beta2 * v[k] + (1.0 - beta2) * (G * G)
                m_hat = m[k] / (1.0 - beta1 ** step)
                v_hat = v[k] / (1.0 - beta2 ** step)
                raw_step = m_hat / (np.sqrt(v_hat) + eps)

                if in_sparse:
                    update = M * raw_step + (1.0 - M) * (raw_step + sr_ste_decay * W)
                    params[k] = W * (1.0 - lr_t * weight_decay) - lr_t * update
                else:
                    params[k] = W * (1.0 - lr_t * weight_decay) - lr_t * raw_step
                continue

            # --- SOAP-family updates ---
            if method == "sparsity_aware_adasoap_t24" and in_sparse:
                # Novel Algorithm 1: Subspace-projected active gradient -> zero leakage!
                G_soap = M * G
            else:
                # Dense phase OR Dead Ends F1/F4 (unmasked ambient G)
                G_soap = G

            # Phase-synchronized transition refresh for SparsityAware-AdaSOAP-T24
            if method == "sparsity_aware_adasoap_t24" and just_entered_sparse:
                L[k] = G_soap @ G_soap.T + 1e-6 * np.eye(W.shape[0])
                R[k] = G_soap.T @ G_soap + 1e-6 * np.eye(W.shape[1])
                QL_old, QR_old = QL[k], QR[k]
                QL[k] = _eigh_desc(L[k], eps=1e-6)
                QR[k] = _eigh_desc(R[k], eps=1e-6)
                v[k] = transport_soap_variance(v[k], QL_old, QR_old, QL[k], QR[k])
                CL[k] = QL[k].T @ L[k] @ QL[k]
                CR[k] = QR[k].T @ R[k] @ QR[k]
                last_refresh[k] = step
                cum_flips_since_refresh[k] = 0.0
                eigh_refreshes += 1
                sparse_phase_eigh_refreshes += 1
            else:
                GG_L = G_soap @ G_soap.T
                GG_R = G_soap.T @ G_soap
                if step == 1:
                    L[k] = GG_L + 1e-6 * np.eye(W.shape[0])
                    R[k] = GG_R + 1e-6 * np.eye(W.shape[1])
                else:
                    L[k] = beta_soap * L[k] + (1.0 - beta_soap) * GG_L
                    R[k] = beta_soap * R[k] + (1.0 - beta_soap) * GG_R

                G_curv_rot = QL[k].T @ G_soap @ QR[k]
                if step == 1:
                    CL[k] = G_curv_rot @ G_curv_rot.T + 1e-6 * np.eye(W.shape[0])
                    CR[k] = G_curv_rot.T @ G_curv_rot + 1e-6 * np.eye(W.shape[1])
                else:
                    CL[k] = beta_soap * CL[k] + (1.0 - beta_soap) * (G_curv_rot @ G_curv_rot.T)
                    CR[k] = beta_soap * CR[k] + (1.0 - beta_soap) * (G_curv_rot.T @ G_curv_rot)

                do_refresh = False
                if step == 1:
                    do_refresh = True
                elif method == "stale_soap_t24":
                    # Dead End F4: freeze dense-phase eigenbasis across sparse transition
                    if (not in_sparse) and (step - last_refresh[k] >= 10):
                        do_refresh = True
                elif method == "naive_soap_t24":
                    # Dead End F1: uncoordinated drift refresh without cooldown
                    dL = offdiag_drift_fast(CL[k])
                    dR = offdiag_drift_fast(CR[k])
                    if max(dL, dR) > drift_thresh * 0.6:
                        do_refresh = True
                elif method == "sparsity_aware_adasoap_t24":
                    eff_thresh = drift_thresh * (1.5 if in_lock else 1.0)
                    if step - last_refresh[k] >= t_min:
                        dL = offdiag_drift_fast(CL[k])
                        dR = offdiag_drift_fast(CR[k])
                        if max(dL, dR) > eff_thresh or cum_flips_since_refresh[k] > flip_refresh_thresh:
                            do_refresh = True

                if do_refresh:
                    QL_old, QR_old = QL[k], QR[k]
                    QL[k] = _eigh_desc(L[k], eps=1e-6)
                    QR[k] = _eigh_desc(R[k], eps=1e-6)
                    if method == "sparsity_aware_adasoap_t24":
                        v[k] = transport_soap_variance(v[k], QL_old, QR_old, QL[k], QR[k])
                    CL[k] = QL[k].T @ L[k] @ QL[k]
                    CR[k] = QR[k].T @ R[k] @ QR[k]
                    last_refresh[k] = step
                    cum_flips_since_refresh[k] = 0.0
                    eigh_refreshes += 1
                    if in_sparse:
                        sparse_phase_eigh_refreshes += 1
                    if in_lock:
                        lock_phase_eigh_refreshes += 1

            # Exact SOAP: m maintained in standard coordinates, v in rotated eigenbasis
            m[k] = beta1 * m[k] + (1.0 - beta1) * G_soap
            G_rot = QL[k].T @ G_soap @ QR[k]
            v[k] = beta2 * v[k] + (1.0 - beta2) * (G_rot * G_rot)
            m_rot_hat = (QL[k].T @ m[k] @ QR[k]) / (1.0 - beta1 ** step)
            v_rot_hat = v[k] / (1.0 - beta2 ** step)
            U_rot = m_rot_hat / (np.sqrt(v_rot_hat) + eps)

            step_soap = QL[k] @ U_rot @ QR[k].T

            if in_sparse:
                if method in ("sparsity_aware_adasoap_t24", "stale_soap_t24"):
                    G_p = (1.0 - M) * G
                    m_pruned[k] = beta1 * m_pruned[k] + (1.0 - beta1) * G_p
                    v_pruned[k] = beta2 * v_pruned[k] + (1.0 - beta2) * (G_p * G_p)
                    mp_hat = m_pruned[k] / (1.0 - beta1 ** step)
                    vp_hat = v_pruned[k] / (1.0 - beta2 ** step)
                    step_pruned = mp_hat / (np.sqrt(vp_hat) + eps)

                    update = M * step_soap + (1.0 - M) * (ste_damp * step_pruned + sr_ste_decay * W)
                else:
                    # Dead End F1: Naive SOAP + un-damped ambient STE
                    update = step_soap
                params[k] = W * (1.0 - lr_t * weight_decay) - lr_t * update
            else:
                params[k] = W * (1.0 - lr_t * weight_decay) - lr_t * step_soap

    final_eff = {k: (masks[k] * params[k] if use_sparse else params[k]) for k in names}
    final_loss, _ = workload.loss_and_grads(final_eff)

    return {
        "method": method,
        "steps": steps,
        "initial_loss": float(loss_history[0]),
        "final_loss": float(final_loss),
        "min_loss": float(min(loss_history + [final_loss])),
        "mean_flip_rate": float(np.mean(flip_rates)) if flip_rates else 0.0,
        "late_flip_rate": float(np.mean(late_flip_rates)) if late_flip_rates else 0.0,
        "total_eigh_refreshes": int(eigh_refreshes),
        "sparse_phase_eigh_refreshes": int(sparse_phase_eigh_refreshes),
        "lock_phase_eigh_refreshes": int(lock_phase_eigh_refreshes),
        "valid_t24_step_frac": float(valid_t24_steps / sparse_steps) if sparse_steps > 0 else 1.0,
        "loss_history": loss_history,
    }


def steps_to_target(
    loss_history: list[float], target_loss: float, start_step: int = 1
) -> int | None:
    """Return 1-indexed first step >= start_step reaching <= target_loss, or None."""
    for idx, val in enumerate(loss_history, start=1):
        if idx >= start_step and val <= target_loss:
            return idx
    return None
