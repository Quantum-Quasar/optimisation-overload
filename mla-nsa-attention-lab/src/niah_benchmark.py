"""Long-Context Needle-in-a-Haystack (NIAH) & Attention-Mass Capture Stress Suite.

Evaluates:
  - Exact Dense Attention (GQA / Absorbed MLA)
  - Sliding-Window Attention (SWA, W=512)
  - Native Sparse Attention (NSA, l=32, d=16, l'=64, n=16, w=512)
  - Hybrid MLA + NSA (1-group shared vs 4-group sub-grouped)
across single-needle out-of-window depths (10%..80%) and multi-needle retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .baselines import swa_decode_step
from .hybrid_mla_nsa import HybridMLANSAAttention, HybridMLANSAConfig
from .mla import MLAAttention, MLAConfig
from .nsa import NSAConfig, nsa_decode_step
from .rope import stable_softmax


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


@dataclass(frozen=True)
class NIAHResult:
    method: str
    seq_len: int
    n_trials: int
    needle_recall: float          # Fraction of trials where needle block/token is retrieved
    needle_attn_mass: float       # Mean attention mass placed on the planted needle token
    dense_needle_mass: float      # Reference dense attention mass on the needle token
    mass_capture_ratio: float     # min(needle_attn_mass, dense_needle_mass) / dense_needle_mass
    output_cosine_vs_dense: float # Cosine similarity of decode output vs exact dense attention


def run_gqa_swa_nsa_niah(
    seq_len: int = 4096,
    n_heads: int = 16,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    window_w: int = 512,
    depths: tuple[float, ...] = (0.10, 0.25, 0.45, 0.65, 0.80),
    needle_k_norm: float = 9.5,
    query_norm: float = 6.5,
    seed: int = 2026,
) -> dict[str, NIAHResult]:
    """Compare Exact GQA, SWA, NSA (mean-pool), and NSA (salient-pool) on out-of-window NIAH.

    Calibrated so exact dense retrieval heads place ~0.85–0.95 attention mass on
    the planted needle at L=4096 (logit ~ 10.9 vs log(4096)=8.32 background).
    """
    rng = np.random.default_rng(seed)
    g = n_heads // n_kv_heads
    nsa_cfg = NSAConfig(
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        l_cmp=32,
        stride_d=16,
        l_slc=64,
        top_n=8,
        window_w=window_w,
        include_sink_block=1,
    )

    acc: dict[str, list[tuple[float, float, float, float]]] = {
        "Dense-GQA": [],
        "SWA-512": [],
        "NSA-MeanPool": [],
        "NSA-SalientPool": [],
    }

    for depth in depths:
        needle_pos = int(depth * seq_len)
        assert needle_pos < seq_len - window_w, "Needle must be outside local sliding window"
        needle_block = needle_pos // nsa_cfg.l_slc

        # Haystack KV: moderate Gaussian keys/values with attention sinks at pos 0..1
        k_cache = rng.standard_normal((seq_len, n_kv_heads, head_dim)) * 0.45
        v_cache = rng.standard_normal((seq_len, n_kv_heads, head_dim)) * 0.40
        k_cache[:2] *= 1.5

        # Plant a distinct needle key & value vector across KV heads
        needle_k = rng.standard_normal((n_kv_heads, head_dim))
        needle_k = needle_k / np.linalg.norm(needle_k, axis=-1, keepdims=True) * needle_k_norm
        needle_v = rng.standard_normal((n_kv_heads, head_dim))
        needle_v = needle_v / np.linalg.norm(needle_v, axis=-1, keepdims=True) * 4.0
        k_cache[needle_pos] = needle_k
        v_cache[needle_pos] = needle_v

        # Query aligned with needle_k (+ small per-head perturbation)
        q = np.zeros((n_heads, head_dim), dtype=np.float64)
        for kv_i in range(n_kv_heads):
            base_q = needle_k[kv_i] / np.linalg.norm(needle_k[kv_i]) * query_norm
            for h_local in range(g):
                q[kv_i * g + h_local] = base_q + rng.standard_normal(head_dim) * 0.15

        # 1. Exact Dense GQA reference
        q_g = q.reshape(n_kv_heads, g, head_dim)
        logits_dense = np.einsum("kgh,lkh->kgl", q_g, k_cache) / np.sqrt(head_dim)
        w_dense = stable_softmax(logits_dense, axis=-1).reshape(n_heads, seq_len)
        o_dense = np.einsum("kgl,lkh->kgh", w_dense.reshape(n_kv_heads, g, seq_len), v_cache).reshape(
            n_heads, head_dim
        )
        dense_mass = float(np.mean(w_dense[:, needle_pos]))
        acc["Dense-GQA"].append((1.0, dense_mass, dense_mass, 1.0))

        # 2. SWA (W=512)
        o_swa, w_swa = swa_decode_step(q, k_cache, v_cache, window_size=window_w)
        swa_mass = float(np.mean(w_swa[:, needle_pos]))
        swa_hit = 1.0 if swa_mass > 0.05 else 0.0
        acc["SWA-512"].append((swa_hit, swa_mass, dense_mass, cosine_sim(o_swa, o_dense)))

        # 3. NSA (MeanPool vs SalientPool)
        for label, mode in (("NSA-MeanPool", "mean"), ("NSA-SalientPool", "salient_pool")):
            res = nsa_decode_step(
                q, k_cache, v_cache, nsa_cfg, gates=(0.1, 0.8, 0.1), group_shared=True, cmp_mode=mode
            )
            sel_blocks = res["selected_blocks"]
            hit = float(np.mean([1.0 if needle_block in sel_blocks[k] else 0.0 for k in range(n_kv_heads)]))
            slc_w = res["slc_attn_weights_full"]
            mass = float(np.mean(slc_w[:, needle_pos]))
            cos = cosine_sim(res["o_slc"], o_dense)
            acc[label].append((hit, mass, dense_mass, cos))

    summary: dict[str, NIAHResult] = {}
    for name, rows in acc.items():
        rec = float(np.mean([r[0] for r in rows]))
        nm = float(np.mean([r[1] for r in rows]))
        dm = float(np.mean([r[2] for r in rows]))
        cos = float(np.mean([r[3] for r in rows]))
        summary[name] = NIAHResult(
            method=name,
            seq_len=seq_len,
            n_trials=len(rows),
            needle_recall=rec,
            needle_attn_mass=nm,
            dense_needle_mass=dm,
            mass_capture_ratio=min(nm, dm) / max(dm, 1e-12),
            output_cosine_vs_dense=cos,
        )
    return summary


def run_hybrid_mla_nsa_niah(
    seq_len: int = 4096,
    depths: tuple[float, ...] = (0.10, 0.25, 0.45, 0.65, 0.80),
    seed: int = 2027,
) -> dict[str, NIAHResult]:
    """Evaluate Hybrid MLA+NSA vs Exact Absorbed MLA on out-of-window latent NIAH."""
    rng = np.random.default_rng(seed)
    mla_cfg = MLAConfig(d_model=128, n_heads=16, d_c=48, d_c_q=64, d_nope=16, d_rope=8, d_v=16)
    mla = MLAAttention(mla_cfg, seed=seed)
    hyb_cfg = HybridMLANSAConfig(
        mla=mla_cfg, l_cmp=32, stride_d=16, l_slc=64, top_n=8, window_w=512, n_sel_groups=1
    )
    hybrid = HybridMLANSAAttention(hyb_cfg, mla_module=mla)

    dense_rows = []
    hyb_rows = []

    for depth in depths:
        needle_pos = int(depth * seq_len)
        needle_block = needle_pos // hyb_cfg.l_slc

        c_kv = rng.standard_normal((seq_len, mla_cfg.d_c)) * 0.35
        k_r = rng.standard_normal((seq_len, mla_cfg.d_rope)) * 0.25

        # Query hidden state scaled so absorbed query-needle logit gives ~0.85+ dense mass
        h_q = rng.standard_normal((mla_cfg.d_model,)) * 3.0
        c_q = h_q @ mla.W_dq
        q_abs = np.einsum("q,qhk->hk", c_q, mla.W_q_abs)  # (n_heads, d_c)
        mean_q_dir = q_abs.mean(axis=0)
        mean_q_dir = mean_q_dir / (np.linalg.norm(mean_q_dir) + 1e-12)
        c_kv[needle_pos] = mean_q_dir * 32.0

        out_dense, _, w_dense = mla.decode_absorbed(h_q, seq_len - 1, c_kv, k_r)
        dense_mass = float(np.mean(w_dense[:, needle_pos]))
        dense_rows.append((1.0, dense_mass, dense_mass, 1.0))

        res = hybrid.decode_step(
            h_q, seq_len - 1, c_kv, k_r, gates=(0.0, 1.0, 0.0), cmp_mode="salient_pool"
        )
        sel_blocks = res["selected_blocks"][0]
        hit = 1.0 if needle_block in sel_blocks else 0.0
        mass = float(np.mean(res["slc_attn_weights_full"][:, needle_pos]))
        cos = cosine_sim(res["output"], out_dense)
        hyb_rows.append((hit, mass, dense_mass, cos))

    def pack(name: str, rows: list[tuple[float, float, float, float]]) -> NIAHResult:
        nm = float(np.mean([r[1] for r in rows]))
        dm = float(np.mean([r[2] for r in rows]))
        return NIAHResult(
            method=name,
            seq_len=seq_len,
            n_trials=len(rows),
            needle_recall=float(np.mean([r[0] for r in rows])),
            needle_attn_mass=nm,
            dense_needle_mass=dm,
            mass_capture_ratio=min(nm, dm) / max(dm, 1e-12),
            output_cosine_vs_dense=float(np.mean([r[3] for r in rows])),
        )

    return {
        "MLA-Absorbed-Dense": pack("MLA-Absorbed-Dense", dense_rows),
        "Hybrid-MLA-NSA-1G": pack("Hybrid-MLA-NSA-1G", hyb_rows),
    }


def run_multi_needle_subgroup_ablation(
    seq_len: int = 4096,
    n_needles: int = 4,
    top_n: int = 3,
    seed: int = 2028,
) -> dict[str, float]:
    """Compare Hybrid-MLA-NSA 1-group vs 4-subgroup when 4 head groups target 4 distinct needles."""
    rng = np.random.default_rng(seed)
    mla_cfg = MLAConfig(d_model=128, n_heads=16, d_c=48, d_c_q=64, d_nope=16, d_rope=8, d_v=16)
    mla = MLAAttention(mla_cfg, seed=seed)

    needle_positions = [int(f * seq_len) for f in (0.12, 0.34, 0.56, 0.78)]
    l_slc = 64
    needle_blocks = [p // l_slc for p in needle_positions]

    c_kv = rng.standard_normal((seq_len, mla_cfg.d_c)) * 0.35
    k_r = rng.standard_normal((seq_len, mla_cfg.d_rope)) * 0.2

    h_q = rng.standard_normal((mla_cfg.d_model,)) * 3.0
    c_q = h_q @ mla.W_dq
    q_abs = np.einsum("q,qhk->hk", c_q, mla.W_q_abs)  # (16, 48)

    for g_idx, pos in enumerate(needle_positions):
        grp_dir = q_abs[g_idx * 4 : (g_idx + 1) * 4].mean(axis=0)
        grp_dir = grp_dir / (np.linalg.norm(grp_dir) + 1e-12)
        c_kv[pos] = grp_dir * 32.0

    results = {}
    for n_groups in (1, 4):
        cfg = HybridMLANSAConfig(
            mla=mla_cfg,
            l_cmp=32,
            stride_d=16,
            l_slc=l_slc,
            top_n=top_n,
            window_w=512,
            n_sel_groups=n_groups,
            include_sink_block=1,
        )
        hyb = HybridMLANSAAttention(cfg, mla_module=mla)
        out = hyb.decode_step(h_q, seq_len - 1, c_kv, k_r, gates=(0.0, 1.0, 0.0), cmp_mode="salient_pool")
        sel = out["selected_blocks"]
        if n_groups == 1:
            hits = sum(1 for b in needle_blocks if b in sel[0])
        else:
            hits = sum(1 for g_i, b in enumerate(needle_blocks) if b in sel[g_i])
        results[f"recall_{n_groups}group"] = hits / float(n_needles)
        results[f"unique_blocks_{n_groups}group"] = float(out["unique_blocks_loaded"])
    return results
