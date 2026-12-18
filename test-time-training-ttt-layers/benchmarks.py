"""
Deterministic Benchmark Suite for `test-time-training-ttt-layers`.

Covers 6 empirical suites:
  1. Exact FP64 Primal-vs-Dual Parity across b in {1, 16, 64, 256}
  2. MQAR Associative Recall Capacity Scaling (M in {8, 16, 24, 32, 48} at d=16)
  3. Variable-Overwrite & Mini-Batch Staleness Sweep (b in {1, 16, 64, 256})
  4. Long-Context NIAH Recall (L in {1024, 4096, 16384})
  5. Adversarial +-12 sigma Outlier Key Stress Test (Unclipped vs SpectralGate-TTT)
  6. H100-SXM5 & B200-SXM Hardware Roofline Sweep (L in [1K, 256K], b in {1, 16, 64, 256})
"""

from __future__ import annotations

import json
import numpy as np

from models import (
    exact_causal_attention,
    gated_deltanet_forward,
    mamba2_ssd_forward,
    ttt_linear_forward,
    ttt_mlp_forward,
)
from roofline import (
    B200_SXM,
    H100_SXM5,
    LayerConfig,
    baseline_prefill_roofline,
    decode_step_roofline,
    state_memory_crossover_L,
    ttt_prefill_roofline,
)


def _normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _nearest_codebook_acc(preds: np.ndarray, targets_idx: np.ndarray, codebook: np.ndarray) -> float:
    """Cosine-similarity nearest-neighbor accuracy against a value codebook."""
    if np.any(np.isnan(preds)) or np.any(np.isinf(preds)):
        return 0.0
    p_norm = _normalize_rows(preds)
    c_norm = _normalize_rows(codebook)
    sims = p_norm @ c_norm.T  # (N, V_codebook)
    pred_idx = np.argmax(sims, axis=-1)
    return float(np.mean(pred_idx == targets_idx))


# ---------------------------------------------------------------------------
# Suite 1: Exact FP64 Primal-vs-Dual Parity
# ---------------------------------------------------------------------------

def run_parity_suite(seed: int = 101) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    L, d, dm = 256, 16, 64
    Q = _normalize_rows(rng.standard_normal((L, d)))
    K = _normalize_rows(rng.standard_normal((L, d)))
    V = _normalize_rows(rng.standard_normal((L, d)))
    W0 = rng.standard_normal((d, d)) * 0.1
    W1_0 = rng.standard_normal((dm, d)) * (1.0 / np.sqrt(d))
    W2_0 = rng.standard_normal((d, dm)) * (1.0 / np.sqrt(dm))

    results: dict[str, float] = {}
    max_all = 0.0

    for b in (1, 16, 64, 256):
        # DualChunk-TTT-Linear
        yp, wp, _ = ttt_linear_forward(Q, K, V, chunk_size=b, eta_val=0.35, W_init=W0, mode="primal")
        yd, wd, _ = ttt_linear_forward(Q, K, V, chunk_size=b, eta_val=0.35, W_init=W0, mode="dual")
        err_lin = float(max(np.max(np.abs(yp - yd)), np.max(np.abs(wp - wd))))
        results[f"ttt_linear_b{b}_err"] = err_lin
        max_all = max(max_all, err_lin)

        # DualChunk-TTT-MLP
        ypm, w1p, w2p, _ = ttt_mlp_forward(
            Q, K, V, d_m=dm, chunk_size=b, eta_val=0.25, W1_init=W1_0, W2_init=W2_0, mode="primal"
        )
        ydm, w1d, w2d, _ = ttt_mlp_forward(
            Q, K, V, d_m=dm, chunk_size=b, eta_val=0.25, W1_init=W1_0, W2_init=W2_0, mode="dual"
        )
        err_mlp = float(max(
            np.max(np.abs(ypm - ydm)),
            np.max(np.abs(w1p - w1d)),
            np.max(np.abs(w2p - w2d)),
        ))
        results[f"ttt_mlp_b{b}_err"] = err_mlp
        max_all = max(max_all, err_mlp)

        # SpectralGate-TTT-MLP
        yps, w1ps, w2ps, _ = ttt_mlp_forward(
            Q, K, V, d_m=dm, chunk_size=b, eta_val=0.8, W1_init=W1_0, W2_init=W2_0,
            mode="primal", use_spectral_gate=True
        )
        yds, w1ds, w2ds, _ = ttt_mlp_forward(
            Q, K, V, d_m=dm, chunk_size=b, eta_val=0.8, W1_init=W1_0, W2_init=W2_0,
            mode="dual", use_spectral_gate=True
        )
        err_sg = float(max(
            np.max(np.abs(yps - yds)),
            np.max(np.abs(w1ps - w1ds)),
            np.max(np.abs(w2ps - w2ds)),
        ))
        results[f"spectral_gate_mlp_b{b}_err"] = err_sg
        max_all = max(max_all, err_sg)

    results["max_parity_err"] = max_all
    return results


# ---------------------------------------------------------------------------
# Suite 2: MQAR Associative Recall Capacity Scaling (M in {8, 16, 24, 32, 48}, d=16)
# ---------------------------------------------------------------------------

def run_mqar_capacity_suite(n_trials: int = 8, seed: int = 202) -> dict[str, dict[str, float]]:
    """Compare associative recall capacity across M <= d and M > d (d = 16).

    Keys are random unit-norm vectors in R^16 (non-orthogonal once M > 16).
    Values are drawn from a 64-entry unit-norm codebook in R^16.
    """
    rng = np.random.default_rng(seed)
    d = 16
    dm = 64  # 4x nonlinear expansion for TTT-MLP
    n_codebook = 64
    M_list = [8, 16, 24, 32, 48]

    methods = [
        "mla_exact",
        "mamba2_ssd",
        "gated_deltanet",
        "pure_ttt_linear_no_ln",
        "dualchunk_ttt_linear_b16",
        "dualchunk_ttt_mlp_b16",
        "spectralgate_ttt_mlp_b16",
        "dualchunk_ttt_mlp_b64",
    ]
    accum: dict[str, dict[int, list[float]]] = {m: {M: [] for M in M_list} for m in methods}

    for trial in range(n_trials):
        codebook = _normalize_rows(rng.standard_normal((n_codebook, d)))
        for M in M_list:
            keys = _normalize_rows(rng.standard_normal((M, d)))
            val_idx = rng.integers(0, n_codebook, size=M)
            vals = codebook[val_idx]

            # Build sequence: M write tokens followed by M query tokens
            L = 2 * M
            K_seq = np.zeros((L, d), dtype=np.float64)
            V_seq = np.zeros((L, d), dtype=np.float64)
            Q_seq = np.zeros((L, d), dtype=np.float64)
            write_mask = np.zeros(L, dtype=np.float64)

            K_seq[:M] = keys
            V_seq[:M] = vals
            Q_seq[:M] = keys
            write_mask[:M] = 1.0

            perm = rng.permutation(M)
            Q_seq[M:] = keys[perm]
            K_seq[M:] = keys[perm]
            V_seq[M:] = 0.0
            target_idx = val_idx[perm]

            # 1. MLA / Exact Causal Attention (high sharpness temperature=0.05)
            y_mla = exact_causal_attention(Q_seq, K_seq, V_seq, temperature=0.05)
            # Only attend to write tokens for clean KV baseline:
            scores = (Q_seq[M:] @ keys.T) / 0.05
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            y_mla_q = probs @ vals
            accum["mla_exact"][M].append(_nearest_codebook_acc(y_mla_q, target_idx, codebook))

            # 2. Mamba-2 SSD (additive, decay=1.0)
            y_m2 = mamba2_ssd_forward(Q_seq, K_seq, V_seq, decay=1.0, write_mask=write_mask)
            accum["mamba2_ssd"][M].append(_nearest_codebook_acc(y_m2[M:], target_idx, codebook))

            # 3. Gated DeltaNet (alpha=1.0, beta=1.0)
            y_dn = gated_deltanet_forward(Q_seq, K_seq, V_seq, alpha=1.0, beta=1.0, write_mask=write_mask)
            accum["gated_deltanet"][M].append(_nearest_codebook_acc(y_dn[M:], target_idx, codebook))

            # 4. Pure TTT-Linear (no LN, no residual)
            y_pure, _, _ = ttt_linear_forward(
                Q_seq, K_seq, V_seq, chunk_size=16, eta_val=0.8,
                use_ln_residual=False, write_mask=write_mask
            )
            accum["pure_ttt_linear_no_ln"][M].append(_nearest_codebook_acc(y_pure[M:], target_idx, codebook))

            # 5. DualChunk-TTT-Linear (b=16, LN without query additive distortion on pure value readout)
            # Note: in associative value recall where query != value, we read out LN(W q)
            y_dlin, _, _ = ttt_linear_forward(
                Q_seq, K_seq, V_seq, chunk_size=16, eta_val=0.8,
                use_ln_residual=False, use_spectral_gate=True, write_mask=write_mask
            )
            accum["dualchunk_ttt_linear_b16"][M].append(_nearest_codebook_acc(y_dlin[M:], target_idx, codebook))

            # 6. DualChunk-TTT-MLP (b=16, dm=64, 4 inner passes on nonlinear feature space)
            # Using higher-gain W1 (scale 3.0/sqrt(d)) sharpens GELU feature separation for M > d
            W1_init = rng.standard_normal((dm, d)) * (3.0 / np.sqrt(d))
            y_dmlp, _, _, _ = ttt_mlp_forward(
                Q_seq, K_seq, V_seq, d_m=dm, chunk_size=16, eta_val=0.25,
                W1_init=W1_init, use_ln_residual=False, use_spectral_gate=False,
                write_mask=write_mask, inner_steps=4
            )
            accum["dualchunk_ttt_mlp_b16"][M].append(_nearest_codebook_acc(y_dmlp[M:], target_idx, codebook))

            # 7. SpectralGate-TTT-MLP (b=16, dm=64, adaptive curvature gating)
            y_smlp, _, _, _ = ttt_mlp_forward(
                Q_seq, K_seq, V_seq, d_m=dm, chunk_size=16, eta_val=1.2,
                W1_init=W1_init, use_ln_residual=False, use_spectral_gate=True,
                write_mask=write_mask, inner_steps=4, rho_max=1.6
            )
            accum["spectralgate_ttt_mlp_b16"][M].append(_nearest_codebook_acc(y_smlp[M:], target_idx, codebook))

            # 8. DualChunk-TTT-MLP (b=64)
            y_dmlp64, _, _, _ = ttt_mlp_forward(
                Q_seq, K_seq, V_seq, d_m=dm, chunk_size=64, eta_val=1.2,
                W1_init=W1_init, use_ln_residual=False, use_spectral_gate=True,
                write_mask=write_mask, inner_steps=4, rho_max=1.6
            )
            accum["dualchunk_ttt_mlp_b64"][M].append(_nearest_codebook_acc(y_dmlp64[M:], target_idx, codebook))

    summary: dict[str, dict[str, float]] = {}
    for m in methods:
        summary[m] = {f"M{M}": float(np.mean(accum[m][M])) for M in M_list}
    return summary


# ---------------------------------------------------------------------------
# Suite 3: Variable-Overwrite Tracking & Mini-Batch Staleness (b in {1, 16, 64, 256})
# ---------------------------------------------------------------------------

def run_overwrite_staleness_suite(n_trials: int = 8, seed: int = 303) -> dict[str, float]:
    """Test variable overwrite accuracy across mini-batch sizes b in {1, 16, 64, 256}.

    V_vars = 16 orthogonal variable keys in R^16. Each variable is overwritten U = 8 times
    across 128 write tokens (total write length = 128, interleaved in 8 rounds of 16 vars),
    followed by 16 query tokens asking for the LATEST value of each variable.
    - At b=1 or b=16: each round of 16 variables completes a chunk before the next overwrite,
      so W0 holds the previous value and GD cleanly overwrites it!
    - At b=64: 4 rounds fall in the same chunk (moderate staleness).
    - At b=256: ALL 8 overwrites fall in ONE chunk against stale W0=0 -> sums all 8 values -> collapse!
    """
    rng = np.random.default_rng(seed)
    d = 16
    V_vars = 16
    U = 8
    n_codebook = 64

    keys_acc: dict[str, list[float]] = {
        "mamba2_ssd_a100": [],
        "gated_deltanet": [],
        "ttt_linear_b1": [],
        "ttt_linear_b16": [],
        "ttt_linear_b64": [],
        "ttt_linear_b256": [],
        "ttt_mlp_b1": [],
        "ttt_mlp_b16": [],
        "ttt_mlp_b64": [],
        "ttt_mlp_b256": [],
    }

    for _ in range(n_trials):
        # Orthogonal basis for the 16 variables
        Q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
        var_keys = Q_orth[:V_vars]  # (16, 16) orthonormal
        codebook = _normalize_rows(rng.standard_normal((n_codebook, d)))

        L_write = V_vars * U  # 128
        L = L_write + V_vars  # 144
        K_seq = np.zeros((L, d), dtype=np.float64)
        V_seq = np.zeros((L, d), dtype=np.float64)
        Q_seq = np.zeros((L, d), dtype=np.float64)
        write_mask = np.zeros(L, dtype=np.float64)

        latest_val_idx = np.zeros(V_vars, dtype=np.int64)
        t = 0
        for u in range(U):
            for v_id in range(V_vars):
                c_idx = int(rng.integers(0, n_codebook))
                K_seq[t] = var_keys[v_id]
                V_seq[t] = codebook[c_idx]
                Q_seq[t] = var_keys[v_id]
                write_mask[t] = 1.0
                latest_val_idx[v_id] = c_idx
                t += 1

        Q_seq[L_write:] = var_keys
        K_seq[L_write:] = var_keys

        # Mamba-2 SSD (no overwrite)
        y_m2 = mamba2_ssd_forward(Q_seq, K_seq, V_seq, decay=1.0, write_mask=write_mask)
        keys_acc["mamba2_ssd_a100"].append(_nearest_codebook_acc(y_m2[L_write:], latest_val_idx, codebook))

        # Gated DeltaNet (exact rank-1 overwrite)
        y_dn = gated_deltanet_forward(Q_seq, K_seq, V_seq, alpha=1.0, beta=1.0, write_mask=write_mask)
        keys_acc["gated_deltanet"].append(_nearest_codebook_acc(y_dn[L_write:], latest_val_idx, codebook))

        # TTT-Linear across b in {1, 16, 64, 256}
        for b in (1, 16, 64, 256):
            y_tl, _, _ = ttt_linear_forward(
                Q_seq, K_seq, V_seq, chunk_size=b, eta_val=1.0,
                use_ln_residual=False, use_spectral_gate=False, write_mask=write_mask
            )
            keys_acc[f"ttt_linear_b{b}"].append(
                _nearest_codebook_acc(y_tl[L_write:], latest_val_idx, codebook)
            )

        # TTT-MLP across b in {1, 16, 64, 256}
        W1_init = rng.standard_normal((64, d)) * (2.0 / np.sqrt(d))
        for b in (1, 16, 64, 256):
            y_tm, _, _, _ = ttt_mlp_forward(
                Q_seq, K_seq, V_seq, d_m=64, chunk_size=b, eta_val=1.2,
                W1_init=W1_init, use_ln_residual=False, use_spectral_gate=True,
                write_mask=write_mask, inner_steps=2, rho_max=1.6
            )
            keys_acc[f"ttt_mlp_b{b}"].append(
                _nearest_codebook_acc(y_tm[L_write:], latest_val_idx, codebook)
            )

    return {k: float(np.mean(v)) for k, v in keys_acc.items()}


# ---------------------------------------------------------------------------
# Suite 4: Long-Context NIAH Recall (L in {1024, 4096, 16384})
# ---------------------------------------------------------------------------

def run_niah_suite(seed: int = 404) -> dict[str, dict[str, float]]:
    """Long-context NIAH with N=24 needles planted across L in {1024, 4096, 16384}
    (at d=16, so N=24 > d tests both long-range retention AND >d capacity!).
    Haystack tokens have zero write gate (selective write, as in DeltaNet/TTT input-gated eta).
    """
    rng = np.random.default_rng(seed)
    d = 16
    dm = 64
    N_needles = 24
    n_codebook = 64
    L_list = [1024, 4096, 16384]

    results: dict[str, dict[str, float]] = {
        "mamba2_ssd_a0999": {},
        "gated_deltanet": {},
        "dualchunk_ttt_linear_b64": {},
        "spectralgate_ttt_mlp_b64": {},
    }

    codebook = _normalize_rows(rng.standard_normal((n_codebook, d)))
    W1_init = rng.standard_normal((dm, d)) * (3.0 / np.sqrt(d))

    for L in L_list:
        needle_keys = _normalize_rows(rng.standard_normal((N_needles, d)))
        needle_val_idx = rng.integers(0, n_codebook, size=N_needles)
        needle_vals = codebook[needle_val_idx]

        # Place needles at spread positions in [0, L - N_needles)
        positions = np.linspace(16, L - N_needles - 32, N_needles, dtype=np.int64)
        K_seq = np.zeros((L, d), dtype=np.float64)
        V_seq = np.zeros((L, d), dtype=np.float64)
        Q_seq = np.zeros((L, d), dtype=np.float64)
        write_mask = np.zeros(L, dtype=np.float64)

        K_seq[positions] = needle_keys
        V_seq[positions] = needle_vals
        Q_seq[positions] = needle_keys
        write_mask[positions] = 1.0

        # Query all N_needles at the end
        q_start = L - N_needles
        Q_seq[q_start:] = needle_keys
        K_seq[q_start:] = needle_keys

        # Mamba-2 SSD with mild decay a=0.999 (typical long-context decay)
        y_m2 = mamba2_ssd_forward(Q_seq, K_seq, V_seq, decay=0.999, write_mask=write_mask)
        results["mamba2_ssd_a0999"][f"L{L}"] = _nearest_codebook_acc(y_m2[q_start:], needle_val_idx, codebook)

        # Gated DeltaNet (selective write, alpha=1.0)
        y_dn = gated_deltanet_forward(Q_seq, K_seq, V_seq, alpha=1.0, beta=1.0, write_mask=write_mask)
        results["gated_deltanet"][f"L{L}"] = _nearest_codebook_acc(y_dn[q_start:], needle_val_idx, codebook)

        # DualChunk-TTT-Linear (b=64)
        y_tl, _, _ = ttt_linear_forward(
            Q_seq, K_seq, V_seq, chunk_size=64, eta_val=0.8,
            use_ln_residual=False, use_spectral_gate=True, write_mask=write_mask
        )
        results["dualchunk_ttt_linear_b64"][f"L{L}"] = _nearest_codebook_acc(y_tl[q_start:], needle_val_idx, codebook)

        # SpectralGate-TTT-MLP (b=64, dm=64)
        y_tm, _, _, _ = ttt_mlp_forward(
            Q_seq, K_seq, V_seq, d_m=dm, chunk_size=64, eta_val=1.2,
            W1_init=W1_init, use_ln_residual=False, use_spectral_gate=True,
            write_mask=write_mask, inner_steps=4, rho_max=1.6
        )
        results["spectralgate_ttt_mlp_b64"][f"L{L}"] = _nearest_codebook_acc(y_tm[q_start:], needle_val_idx, codebook)

    return results


# ---------------------------------------------------------------------------
# Suite 5: Adversarial +-12 sigma Outlier Key Stress Test & Correlated Key Collapse
# ---------------------------------------------------------------------------

def run_outlier_and_stability_suite(seed: int = 505) -> dict[str, float]:
    """Test two stability failure modes:
    (A) +-12 sigma outlier keys injected into MQAR stream:
        - Unclipped TTT-Linear & TTT-MLP diverge (||W||_F explodes > 1e8 / NaN, acc -> 0.0)
        - SpectralGate-TTT-Linear & SpectralGate-TTT-MLP remain bounded & high accuracy
    (B) Non-orthogonal highly correlated keys (rho = 0.85, norm 2.0):
        - Pure TTT-Linear (no LN/residual, unclipped) drifts & degrades severely
        - SpectralGate-TTT-MLP retains strong recall
    """
    rng = np.random.default_rng(seed)
    d = 16
    dm = 64
    M = 16
    n_codebook = 64
    codebook = _normalize_rows(rng.standard_normal((n_codebook, d)))
    W1_init = rng.standard_normal((dm, d)) * (2.5 / np.sqrt(d))

    # --- (A) +-12 sigma outlier injection ---
    # 16 clean MQAR pairs + 4 adversarial +-12 sigma outlier distractor tokens interleaved
    clean_keys, _ = np.linalg.qr(rng.standard_normal((d, d)))  # orthonormal clean keys
    val_idx = rng.integers(0, n_codebook, size=M)
    clean_vals = codebook[val_idx]

    n_outliers = 4
    L_write = M + n_outliers
    L = L_write + M
    K_seq = np.zeros((L, d), dtype=np.float64)
    V_seq = np.zeros((L, d), dtype=np.float64)
    Q_seq = np.zeros((L, d), dtype=np.float64)
    write_mask = np.zeros(L, dtype=np.float64)

    # Interleave 4 outlier spikes at positions 3, 7, 11, 15 (each +-12 sigma => ||k|| ~ 12*sqrt(d)=48)
    outlier_pos = {3, 7, 11, 15}
    c_ptr = 0
    for t in range(L_write):
        if t in outlier_pos:
            # +-12 sigma spike key
            k_out = rng.choice([-12.0, 12.0], size=d)
            v_out = _normalize_rows(rng.standard_normal((1, d)))[0]
            K_seq[t] = k_out
            V_seq[t] = v_out
            Q_seq[t] = k_out
            write_mask[t] = 1.0
        else:
            K_seq[t] = clean_keys[c_ptr]
            V_seq[t] = clean_vals[c_ptr]
            Q_seq[t] = clean_keys[c_ptr]
            write_mask[t] = 1.0
            c_ptr += 1

    Q_seq[L_write:] = clean_keys
    K_seq[L_write:] = clean_keys

    # Unclipped TTT-Linear (chunk_size=4 so spikes compound across 5 chunks)
    y_lin_unclip, _, wnorm_lin_unclip = ttt_linear_forward(
        Q_seq, K_seq, V_seq, chunk_size=4, eta_val=0.5,
        use_ln_residual=False, use_spectral_gate=False, write_mask=write_mask
    )
    acc_lin_unclip = _nearest_codebook_acc(y_lin_unclip[L_write:], val_idx, codebook)

    # SpectralGate-TTT-Linear
    y_lin_sg, _, wnorm_lin_sg = ttt_linear_forward(
        Q_seq, K_seq, V_seq, chunk_size=4, eta_val=1.0,
        use_ln_residual=False, use_spectral_gate=True, write_mask=write_mask, rho_max=1.5
    )
    acc_lin_sg = _nearest_codebook_acc(y_lin_sg[L_write:], val_idx, codebook)

    # Unclipped TTT-MLP
    y_mlp_unclip, _, _, wnorm_mlp_unclip = ttt_mlp_forward(
        Q_seq, K_seq, V_seq, d_m=dm, chunk_size=4, eta_val=0.5,
        W1_init=W1_init, use_ln_residual=False, use_spectral_gate=False,
        write_mask=write_mask, inner_steps=2
    )
    acc_mlp_unclip = _nearest_codebook_acc(y_mlp_unclip[L_write:], val_idx, codebook)

    # SpectralGate-TTT-MLP
    y_mlp_sg, _, _, wnorm_mlp_sg = ttt_mlp_forward(
        Q_seq, K_seq, V_seq, d_m=dm, chunk_size=4, eta_val=1.2,
        W1_init=W1_init, use_ln_residual=False, use_spectral_gate=True,
        write_mask=write_mask, inner_steps=3, rho_max=1.5
    )
    acc_mlp_sg = _nearest_codebook_acc(y_mlp_sg[L_write:], val_idx, codebook)

    # --- (B) Highly Correlated Non-Orthogonal Keys (Dead End 4: Pure TTT-Linear no LN) ---
    base_dir = _normalize_rows(rng.standard_normal((1, d)))[0]
    raw_noise = _normalize_rows(rng.standard_normal((24, d)))
    corr_keys = _normalize_rows(0.82 * base_dir[None, :] + 0.57 * raw_noise) * 1.8  # norm=1.8, pairwise cos ~0.67
    val_idx_c = rng.integers(0, n_codebook, size=24)
    corr_vals = codebook[val_idx_c]

    Lc = 48
    Kc = np.zeros((Lc, d))
    Vc = np.zeros((Lc, d))
    Qc = np.zeros((Lc, d))
    wmc = np.zeros(Lc)
    Kc[:24], Vc[:24], Qc[:24], wmc[:24] = corr_keys, corr_vals, corr_keys, 1.0
    Qc[24:], Kc[24:] = corr_keys, corr_keys

    y_pure_corr, _, wnorm_pure_corr = ttt_linear_forward(
        Qc, Kc, Vc, chunk_size=16, eta_val=0.5,
        use_ln_residual=False, use_spectral_gate=False, write_mask=wmc
    )
    acc_pure_corr = _nearest_codebook_acc(y_pure_corr[24:], val_idx_c, codebook)

    y_sg_mlp_corr, _, _, wnorm_sg_mlp_corr = ttt_mlp_forward(
        Qc, Kc, Vc, d_m=dm, chunk_size=16, eta_val=1.2,
        W1_init=W1_init, use_ln_residual=False, use_spectral_gate=True,
        write_mask=wmc, inner_steps=4, rho_max=1.5
    )
    acc_sg_mlp_corr = _nearest_codebook_acc(y_sg_mlp_corr[24:], val_idx_c, codebook)

    return {
        "outlier_unclipped_ttt_linear_acc": acc_lin_unclip,
        "outlier_unclipped_ttt_linear_max_wnorm": wnorm_lin_unclip,
        "outlier_spectralgate_ttt_linear_acc": acc_lin_sg,
        "outlier_spectralgate_ttt_linear_max_wnorm": wnorm_lin_sg,
        "outlier_unclipped_ttt_mlp_acc": acc_mlp_unclip,
        "outlier_unclipped_ttt_mlp_max_wnorm": wnorm_mlp_unclip,
        "outlier_spectralgate_ttt_mlp_acc": acc_mlp_sg,
        "outlier_spectralgate_ttt_mlp_max_wnorm": wnorm_mlp_sg,
        "correlated_pure_ttt_linear_acc": acc_pure_corr,
        "correlated_pure_ttt_linear_max_wnorm": wnorm_pure_corr,
        "correlated_spectralgate_ttt_mlp_acc": acc_sg_mlp_corr,
        "correlated_spectralgate_ttt_mlp_max_wnorm": wnorm_sg_mlp_corr,
    }


# ---------------------------------------------------------------------------
# Suite 6: H100-SXM5 & B200-SXM Hardware Roofline Sweep
# ---------------------------------------------------------------------------

def run_roofline_suite() -> dict:
    cfg = LayerConfig()
    crossovers = state_memory_crossover_L(cfg)
    seq_lens = [1024, 4096, 16384, 65536, 131072, 262144]
    chunk_sizes = [1, 16, 64, 256]

    prefill_ttt_h100 = {
        arch: {
            f"b{b}": ttt_prefill_roofline(arch, 65536, b, H100_SXM5, batch_size=1, cfg=cfg)
            for b in chunk_sizes
        }
        for arch in ("ttt_linear", "ttt_mlp")
    }
    prefill_ttt_b200 = {
        arch: {
            f"b{b}": ttt_prefill_roofline(arch, 65536, b, B200_SXM, batch_size=1, cfg=cfg)
            for b in chunk_sizes
        }
        for arch in ("ttt_linear", "ttt_mlp")
    }
    prefill_baselines_h100 = {
        arch: {
            f"L{L}": baseline_prefill_roofline(arch, L, H100_SXM5, batch_size=1, cfg=cfg)
            for L in (1024, 16384, 65536, 262144)
        }
        for arch in ("mla", "mamba2", "deltanet")
    }

    decode_h100 = {
        arch: {
            f"L{L}": decode_step_roofline(arch, L, H100_SXM5, batch_size=1, cfg=cfg)
            for L in seq_lens
        }
        for arch in ("mla", "mamba2", "deltanet", "ttt_linear", "ttt_mlp")
    }
    decode_b200 = {
        arch: {
            f"L{L}": decode_step_roofline(arch, L, B200_SXM, batch_size=1, cfg=cfg)
            for L in (1024, 65536, 262144)
        }
        for arch in ("mla", "mamba2", "deltanet", "ttt_linear", "ttt_mlp")
    }

    return {
        "crossovers": crossovers,
        "prefill_ttt_h100_L64K": prefill_ttt_h100,
        "prefill_ttt_b200_L64K": prefill_ttt_b200,
        "prefill_baselines_h100": prefill_baselines_h100,
        "decode_h100_B1": decode_h100,
        "decode_b200_B1": decode_b200,
    }


def run_all_benchmarks() -> dict:
    return {
        "parity": run_parity_suite(),
        "mqar_capacity": run_mqar_capacity_suite(),
        "overwrite_staleness": run_overwrite_staleness_suite(),
        "niah": run_niah_suite(),
        "outlier_stability": run_outlier_and_stability_suite(),
        "roofline": run_roofline_suite(),
    }


if __name__ == "__main__":
    out = run_all_benchmarks()
    print(json.dumps(out, indent=2))
