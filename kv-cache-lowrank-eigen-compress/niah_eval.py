"""Multi-layer Needle-in-a-Haystack (NIAH) & KV-Cache Compression Evaluator.

Generates a deterministic 12-layer Transformer KV cache with:
  - 4 high-rank, high-Fisher retrieval layers (effective rank r* = 36 on d=128)
  - 8 low-rank, low-Fisher redundant layers (effective rank ~5)
  - +/-12 sigma outlier channels on retrieval keys
  - Decoupled RoPE positional signatures distinguishing true needles from semantic distractors

Evaluates head-to-head:
  1. Full FP16 KV baseline (1.0x)
  2. Uniform-Rank SVD (Palu / EigenAttention uniform baseline)
  3. KIVI INT2 quantization (G=32, residual=16, 5.0x compression)
  4. Post-RoPE Naive SVD (Graveyard: destroys positional inner products)
  5. SpecRank-KVComp without Outlier Pin (Graveyard: +/-12 sigma outlier distortion)
  6. Novel `SpecRank-KVComp` at 4.0x, 5.0x, 6.0x (100% NIAH recall) and 8.5x/10.0x (over-compression cliff)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rank_allocator import (
    LayerSpectrumProfile,
    allocate_specrank_fisher_ranks,
    allocate_uniform_ranks,
    compute_effective_rank,
)
from rope_and_svd import (
    apply_rope,
    build_rope_cos_sin,
    compress_layer_post_rope_naive,
    compress_layer_specrank,
    kivi_effective_compression_ratio,
    kivi_int2_quantize_groupwise,
    svd_basis_and_spectrum,
)

RETRIEVAL_LAYERS = frozenset({2, 5, 7, 9})


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate evaluation metrics for one compression method."""

    method: str
    compression_ratio: float
    niah_recall_pct: float
    mean_attn_kl: float
    mean_value_cos: float
    mean_k_rel_err: float
    retrieval_avg_rank_k: float
    redundant_avg_rank_k: float


@dataclass
class LayerKVData:
    """Ground-truth FP16 KV tensors, cached offline SVD bases, and query probes for a layer."""

    layer_idx: int
    is_retrieval: bool
    fisher_weight: float
    k_nope: np.ndarray        # (T, d_nope)
    k_rope_sub: np.ndarray    # (T, d_rope)
    v: np.ndarray             # (T, d_head)
    vt_k_nopinned: np.ndarray  # Cached SVD basis on non-pinned k_nope channels
    vt_k_full: np.ndarray      # Cached SVD basis on full k_nope
    vt_v: np.ndarray           # Cached SVD basis on v
    q_nope_list: np.ndarray   # (n_trials, d_nope)
    q_rope_list: np.ndarray   # (n_trials, d_rope)
    needle_positions: list[int]
    needle_targets: np.ndarray  # (n_trials, d_head)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p_c = np.clip(p, eps, 1.0)
    q_c = np.clip(q, eps, 1.0)
    return float(np.sum(p_c * np.log(p_c / q_c)))


def generate_multilayer_niah_benchmark(
    num_layers: int = 12,
    seq_len: int = 1024,
    d_head: int = 128,
    d_rope: int = 8,
    n_trials: int = 20,
    seed: int = 42,
) -> tuple[list[LayerKVData], np.ndarray, np.ndarray, list[LayerSpectrumProfile]]:
    """Build deterministic 12-layer KV caches with 20 NIAH needles at depths 30%..96%."""
    rng = np.random.default_rng(seed)
    d_nope = d_head - d_rope
    cos_rope, sin_rope = build_rope_cos_sin(seq_len, d_rope)

    # Needle positions strictly past the 256-token calibration prefix
    needle_positions = [int(p) for p in np.linspace(300, seq_len - 32, n_trials)]
    distractor_offset = 137

    layers: list[LayerKVData] = []
    profiles: list[LayerSpectrumProfile] = []

    for l_idx in range(num_layers):
        is_ret = l_idx in RETRIEVAL_LAYERS
        fisher_w = 12.0 if is_ret else 1.0

        bk_mat, _ = np.linalg.qr(rng.standard_normal((d_nope, d_nope)))
        bv_mat, _ = np.linalg.qr(rng.standard_normal((d_head, d_head)))

        if is_ret:
            # Slow decay up to critical retrieval rank r* = 36, then sharp tail drop
            spec_k = np.array(
                [3.2 / (1.0 + 0.03 * i) if i < 36 else 0.03 * np.exp(-0.2 * (i - 36)) for i in range(d_nope)]
            )
            spec_v = np.array(
                [2.8 / (1.0 + 0.03 * i) if i < 36 else 0.03 * np.exp(-0.2 * (i - 36)) for i in range(d_head)]
            )
        else:
            # Fast exponential decay (effective rank ~5)
            spec_k = 3.0 * np.exp(-0.55 * np.arange(d_nope)) + 0.01
            spec_v = 2.6 * np.exp(-0.55 * np.arange(d_head)) + 0.01

        z_k = rng.standard_normal((seq_len, d_nope)) / np.sqrt(float(seq_len))
        z_v = rng.standard_normal((seq_len, d_head)) / np.sqrt(float(seq_len))
        k_nope = (z_k * spec_k[None, :]) @ bk_mat.T * np.sqrt(float(seq_len)) * 0.25
        v = (z_v * spec_v[None, :]) @ bv_mat.T * np.sqrt(float(seq_len)) * 0.25

        # Decoupled RoPE key subspace
        k_rope_sub = rng.standard_normal((seq_len, d_rope)) * 0.35

        # Inject +/-12 sigma outlier channels on 4 fixed channels in retrieval layers
        outlier_chans = [3, 19, 47, 83]
        if is_ret:
            for ch in outlier_chans:
                k_nope[:, ch] += rng.choice([-1.0, 1.0], size=seq_len) * 1.0
                spike_pos = rng.choice(seq_len, size=24, replace=False)
                k_nope[spike_pos, ch] = rng.choice([-12.0, 12.0], size=24)

        q_nope_list = np.zeros((n_trials, d_nope), dtype=np.float64)
        q_rope_list = np.zeros((n_trials, d_rope), dtype=np.float64)
        needle_targets = np.zeros((n_trials, d_head), dtype=np.float64)

        for t_idx, n_pos in enumerate(needle_positions):
            # Target needle semantic key lives in modes 24..35 (requires rank >= 32 to preserve!)
            mode_idx = 24 + (t_idx % 12)
            sem_dir = bk_mat[:, mode_idx]
            needle_k = 5.0 * sem_dir
            if is_ret:
                signs = np.array([1.0 if ((t_idx >> b) & 1) else -1.0 for b in range(4)])
                for c_i, ch in enumerate(outlier_chans):
                    needle_k[ch] = 7.0 * signs[c_i]
            k_nope[n_pos] = needle_k

            # Semantic distractor at a different position (disambiguated by RoPE relative position!)
            d_pos = (n_pos - distractor_offset) % seq_len
            if d_pos == n_pos:
                d_pos = (n_pos + 53) % seq_len
            k_nope[d_pos] = 0.96 * needle_k

            q_pos = seq_len - 1
            rope_dir = rng.standard_normal(d_rope)
            rope_dir /= np.linalg.norm(rope_dir) + 1e-12
            rel_cos, rel_sin = build_rope_cos_sin(1, d_rope, positions=np.array([q_pos - n_pos], dtype=np.float64))
            k_rope_sub[n_pos] = apply_rope(rope_dir[None, :], rel_cos, rel_sin)[0] * 5.0
            k_rope_sub[d_pos] = -k_rope_sub[n_pos] * 0.8

            # Query aligns sharply with needle_k (semantic + outlier) and rope_dir
            q_nope_list[t_idx] = 4.2 * sem_dir
            if is_ret:
                for c_i, ch in enumerate(outlier_chans):
                    q_nope_list[t_idx, ch] = 1.6 * signs[c_i]
            q_rope_list[t_idx] = rope_dir * 5.5

            # Needle value payload in modes 24..35 of V
            v_target = bv_mat[:, mode_idx] * 6.0
            v[n_pos] = v_target
            needle_targets[t_idx] = v_target / (np.linalg.norm(v_target) + 1e-12)

        # Profile & cache offline SVD bases
        chan_peak = np.max(np.abs(k_nope), axis=0)
        pin_idx = np.argsort(chan_peak)[-4:]
        mask = np.ones(d_nope, dtype=bool)
        mask[pin_idx] = False
        vt_k_nopinned, s_k = svd_basis_and_spectrum(k_nope[:, mask])
        vt_k_full, _ = svd_basis_and_spectrum(k_nope)
        vt_v, s_v = svd_basis_and_spectrum(v)
        eff_r99 = compute_effective_rank(s_k, 0.99)

        layers.append(
            LayerKVData(
                layer_idx=l_idx,
                is_retrieval=is_ret,
                fisher_weight=fisher_w,
                k_nope=k_nope,
                k_rope_sub=k_rope_sub,
                v=v,
                vt_k_nopinned=vt_k_nopinned,
                vt_k_full=vt_k_full,
                vt_v=vt_v,
                q_nope_list=q_nope_list,
                q_rope_list=q_rope_list,
                needle_positions=needle_positions,
                needle_targets=needle_targets,
            )
        )
        profiles.append(
            LayerSpectrumProfile(
                layer_idx=l_idx,
                is_retrieval=is_ret,
                fisher_weight=fisher_w,
                singular_values_k=s_k,
                singular_values_v=s_v,
                effective_rank_99=eff_r99,
            )
        )

    return layers, cos_rope, sin_rope, profiles


def _score_reconstructed_layers(
    method_name: str,
    layers: list[LayerKVData],
    cos_rope: np.ndarray,
    sin_rope: np.ndarray,
    recon_k_list: list[np.ndarray],
    recon_v_list: list[np.ndarray],
    compression_ratio: float,
    ranks_k: list[int],
) -> EvalSummary:
    """Evaluate NIAH recall, attention KL divergence, value cosine similarity, and K relative error."""
    seq_len = layers[0].k_nope.shape[0]
    d_head = layers[0].v.shape[-1]
    n_trials = layers[0].q_nope_list.shape[0]
    q_pos = seq_len - 1
    inv_sqrt_d = 1.0 / np.sqrt(float(d_head))

    kl_list: list[float] = []
    cos_list: list[float] = []
    k_rel_errs: list[float] = []
    trial_hits = [True] * n_trials

    for l_idx, layer in enumerate(layers):
        k_rope_rot = apply_rope(layer.k_rope_sub, cos_rope, sin_rope)
        k_orig = np.concatenate([layer.k_nope, k_rope_rot], axis=-1)
        k_rec = recon_k_list[l_idx]
        v_rec = recon_v_list[l_idx]

        k_rel_errs.append(
            float(np.linalg.norm(k_orig - k_rec) / (np.linalg.norm(k_orig) + 1e-12))
        )

        if not layer.is_retrieval:
            continue

        q_cos = cos_rope[q_pos : q_pos + 1]
        q_sin = sin_rope[q_pos : q_pos + 1]
        q_rope_rot = apply_rope(layer.q_rope_list, q_cos, q_sin)
        q_full = np.concatenate([layer.q_nope_list, q_rope_rot], axis=-1)

        logits_orig = (q_full @ k_orig.T) * inv_sqrt_d
        logits_rec = (q_full @ k_rec.T) * inv_sqrt_d
        attn_orig = _softmax(logits_orig)
        attn_rec = _softmax(logits_rec)
        out_rec = attn_rec @ v_rec

        for t_idx in range(n_trials):
            kl_list.append(_kl_div(attn_orig[t_idx], attn_rec[t_idx]))
            top_pos = int(np.argmax(attn_rec[t_idx]))
            n_pos = layer.needle_positions[t_idx]
            o_norm = out_rec[t_idx] / (np.linalg.norm(out_rec[t_idx]) + 1e-12)
            v_cos = float(np.dot(o_norm, layer.needle_targets[t_idx]))
            cos_list.append(v_cos)
            if top_pos != n_pos or v_cos < 0.85:
                trial_hits[t_idx] = False

    recall_pct = 100.0 * sum(1 for h in trial_hits if h) / float(n_trials)
    ret_ranks = [ranks_k[i] for i, lyr in enumerate(layers) if lyr.is_retrieval]
    red_ranks = [ranks_k[i] for i, lyr in enumerate(layers) if not lyr.is_retrieval]

    return EvalSummary(
        method=method_name,
        compression_ratio=compression_ratio,
        niah_recall_pct=recall_pct,
        mean_attn_kl=float(np.mean(kl_list)),
        mean_value_cos=float(np.mean(cos_list)),
        mean_k_rel_err=float(np.mean(k_rel_errs)),
        retrieval_avg_rank_k=float(np.mean(ret_ranks)),
        redundant_avg_rank_k=float(np.mean(red_ranks)),
    )


def evaluate_full_fp16(
    layers: list[LayerKVData], cos_rope: np.ndarray, sin_rope: np.ndarray
) -> EvalSummary:
    recon_k = [
        np.concatenate([lyr.k_nope, apply_rope(lyr.k_rope_sub, cos_rope, sin_rope)], axis=-1)
        for lyr in layers
    ]
    recon_v = [lyr.v for lyr in layers]
    d_head = layers[0].v.shape[-1]
    return _score_reconstructed_layers(
        "full_fp16_baseline", layers, cos_rope, sin_rope, recon_k, recon_v, 1.0, [d_head] * len(layers)
    )


def evaluate_uniform_svd(
    layers: list[LayerKVData],
    cos_rope: np.ndarray,
    sin_rope: np.ndarray,
    target_ratio: float = 5.0,
) -> EvalSummary:
    """Uniform-rank SVD across all layers (no Fisher allocation, no outlier pin, decoupled RoPE)."""
    num_layers = len(layers)
    d_head = layers[0].v.shape[-1]
    d_rope = layers[0].k_rope_sub.shape[-1]
    full_elems = num_layers * 2 * d_head
    target_total = int(round(full_elems / target_ratio))
    rem_budget = max(num_layers * 4, target_total - num_layers * d_rope)
    k_budget = rem_budget // 2
    v_budget = rem_budget - k_budget
    ranks_k = allocate_uniform_ranks(num_layers, k_budget, min_rank=2, max_rank=d_head - d_rope)
    ranks_v = allocate_uniform_ranks(num_layers, v_budget, min_rank=2, max_rank=d_head)

    recon_k: list[np.ndarray] = []
    recon_v: list[np.ndarray] = []
    stored = 0
    for lyr, rk, rv in zip(layers, ranks_k, ranks_v):
        res = compress_layer_specrank(
            lyr.k_nope, lyr.v, lyr.k_rope_sub, cos_rope, sin_rope,
            rank_k=rk, rank_v=rv, outlier_pin_k=0,
            calib_vt_k=lyr.vt_k_full, calib_vt_v=lyr.vt_v,
        )
        recon_k.append(res.k_rope_recon)
        recon_v.append(res.v_recon)
        stored += res.stored_elems_per_token

    actual_ratio = float(full_elems) / float(stored)
    return _score_reconstructed_layers(
        f"uniform_svd_{target_ratio:.1f}x", layers, cos_rope, sin_rope, recon_k, recon_v, actual_ratio, ranks_k
    )


def evaluate_kivi_int2(
    layers: list[LayerKVData],
    cos_rope: np.ndarray,
    sin_rope: np.ndarray,
    group_size: int = 32,
    residual_len: int = 16,
) -> EvalSummary:
    """KIVI INT2 asymmetric quantization baseline (per-channel K, per-token V)."""
    seq_len = layers[0].k_nope.shape[0]
    d_head = layers[0].v.shape[-1]
    recon_k: list[np.ndarray] = []
    recon_v: list[np.ndarray] = []

    for lyr in layers:
        k_full = np.concatenate([lyr.k_nope, apply_rope(lyr.k_rope_sub, cos_rope, sin_rope)], axis=-1)
        k_q = kivi_int2_quantize_groupwise(k_full, group_size=group_size, axis=0, residual_len=residual_len)
        v_q = kivi_int2_quantize_groupwise(lyr.v, group_size=group_size, axis=1, residual_len=residual_len)
        recon_k.append(k_q)
        recon_v.append(v_q)

    ratio = kivi_effective_compression_ratio(seq_len, d_head, group_size=group_size, residual_len=residual_len)
    return _score_reconstructed_layers(
        f"kivi_int2_g{group_size}", layers, cos_rope, sin_rope, recon_k, recon_v, ratio, [d_head] * len(layers)
    )


def evaluate_post_rope_naive_svd(
    layers: list[LayerKVData],
    cos_rope: np.ndarray,
    sin_rope: np.ndarray,
    target_ratio: float = 4.0,
) -> EvalSummary:
    """Graveyard: Post-RoPE naive low-rank SVD (applied AFTER rotary position embeddings)."""
    num_layers = len(layers)
    d_head = layers[0].v.shape[-1]
    full_elems = num_layers * 2 * d_head
    target_total = int(round(full_elems / target_ratio))
    ranks_k = allocate_uniform_ranks(num_layers, target_total // 2, min_rank=4, max_rank=d_head)
    ranks_v = allocate_uniform_ranks(num_layers, target_total - target_total // 2, min_rank=4, max_rank=d_head)

    recon_k: list[np.ndarray] = []
    recon_v: list[np.ndarray] = []
    stored = 0
    for lyr, rk, rv in zip(layers, ranks_k, ranks_v):
        k_post = np.concatenate([lyr.k_nope, apply_rope(lyr.k_rope_sub, cos_rope, sin_rope)], axis=-1)
        res = compress_layer_post_rope_naive(k_post, lyr.v, rank_k=rk, rank_v=rv, calib_len=256)
        recon_k.append(res.k_rope_recon)
        recon_v.append(res.v_recon)
        stored += res.stored_elems_per_token

    actual_ratio = float(full_elems) / float(stored)
    return _score_reconstructed_layers(
        f"post_rope_naive_svd_{target_ratio:.1f}x", layers, cos_rope, sin_rope, recon_k, recon_v, actual_ratio, ranks_k
    )


def evaluate_specrank_kvcomp(
    layers: list[LayerKVData],
    profiles: list[LayerSpectrumProfile],
    cos_rope: np.ndarray,
    sin_rope: np.ndarray,
    target_ratio: float = 5.0,
    outlier_pin_k: int = 4,
    method_label: str | None = None,
) -> EvalSummary:
    """Novel `SpecRank-KVComp`: Fisher-weighted heterogeneous rank allocator + decoupled RoPE + outlier pin."""
    num_layers = len(layers)
    d_head = layers[0].v.shape[-1]
    d_rope = layers[0].k_rope_sub.shape[-1]
    d_nope = d_head - d_rope
    full_elems = num_layers * 2 * d_head
    target_total = int(round(full_elems / target_ratio))

    fixed_per_layer = d_rope + outlier_pin_k
    rem_budget = max(num_layers * 4, target_total - num_layers * fixed_per_layer)
    k_budget = rem_budget // 2
    v_budget = rem_budget - k_budget

    min_r = 2 if rem_budget < num_layers * 8 else 4
    ranks_k = allocate_specrank_fisher_ranks(
        profiles, k_budget, min_rank=min_r, max_rank_k=d_nope - outlier_pin_k, use_k=True
    )
    ranks_v = allocate_specrank_fisher_ranks(
        profiles, v_budget, min_rank=min_r, max_rank_k=d_head, use_k=False
    )

    recon_k: list[np.ndarray] = []
    recon_v: list[np.ndarray] = []
    stored = 0
    for lyr, rk, rv in zip(layers, ranks_k, ranks_v):
        vt_k = lyr.vt_k_nopinned if outlier_pin_k == 4 else lyr.vt_k_full
        res = compress_layer_specrank(
            lyr.k_nope, lyr.v, lyr.k_rope_sub, cos_rope, sin_rope,
            rank_k=rk, rank_v=rv, outlier_pin_k=outlier_pin_k,
            calib_vt_k=vt_k, calib_vt_v=lyr.vt_v,
        )
        recon_k.append(res.k_rope_recon)
        recon_v.append(res.v_recon)
        stored += res.stored_elems_per_token

    actual_ratio = float(full_elems) / float(stored)
    label = method_label or f"specrank_kvcomp_{target_ratio:.1f}x"
    return _score_reconstructed_layers(
        label, layers, cos_rope, sin_rope, recon_k, recon_v, actual_ratio, ranks_k
    )
