"""Joint Speculative Decoding + Dynamic KV-Cache Compression Co-Optimization:
  1. `ExactSync-SpecKV`: Asymmetric draft-compressed / target-exact rejection
     sampling with online KL-guided draft KV budget `r*(L, B)` and adaptive
     draft length `gamma*(L, B)`.
  2. `BitPlane-DualView KV`: Shared-page zero-copy prefix cache + bitplane-split
     layout (4-bit MSB coarse draft view, bit-exact 8-bit FP8 target view,
     3.125% Quest min/max page descriptors).
  3. Baselines & Dead Ends:
     - `Autoregressive-Exact`
     - `SpecDecode-Uncompressed` (r=1.0, duplicated KV, gamma=5)
     - `Lossy-Target-Verify` (Dead End 1: target verifies against H2O/StreamingLLM evicted KV)
     - `OverAggressive-DraftKV-10%` (Dead End 2: fixed 10% 2-bit draft KV)
     - `Duplicated-DraftTarget-KV` (Dead End 3: separate full draft + target KV caches)
     - `Fixed-Gamma8-SpecDecode` (Dead End 4: static gamma=8 at high batch + long context)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    hbm_capacity_gb: float
    hbm_bw_tbps: float
    fp8_tflops: float
    # Realistic sustained utilization factors for decode/verify kernels
    bw_util: float = 0.82
    compute_util: float = 0.58
    attn_util: float = 0.28

    @property
    def eff_bw_gbps(self) -> float:
        return self.hbm_bw_tbps * 1000.0 * self.bw_util

    @property
    def eff_tflops(self) -> float:
        return self.fp8_tflops * self.compute_util

    @property
    def eff_attn_tflops(self) -> float:
        return self.fp8_tflops * self.attn_util


@dataclass(frozen=True)
class ModelPairProfile:
    name: str = "Llama-3-70B-FP8 + 8B-Draft"
    target_params_b: float = 70.0
    draft_params_b: float = 8.0
    target_weight_gb: float = 70.0
    draft_weight_gb: float = 8.0
    # Llama-3-70B GQA: 80 layers, 8 KV heads, head_dim=128, FP8 (1 byte/elem) -> 163,840 B/tok
    target_kv_bytes_per_tok: int = 163_840
    # Separate 8B draft GQA: 32 layers, 8 KV heads, head_dim=128, FP8 -> 65,536 B/tok
    draft_kv_bytes_per_tok: int = 65_536
    target_layers: int = 80
    target_d_model: int = 8192
    draft_layers: int = 32
    draft_d_model: int = 4096
    # Quest min/max page summary overhead: 2 FP16 scalars per 64-token page on K -> 3.125% of KV
    quest_meta_frac: float = 0.03125
    # BitPlane-DualView: 4-bit MSB coarse plane out of 8-bit FP8 -> 0.50x byte fetch for draft
    bitplane_coarse_frac: float = 0.50


RUBIN_2027_TP2 = HardwareProfile(
    name="Rubin-2027-HBM4 (TP=2)",
    hbm_capacity_gb=576.0,
    hbm_bw_tbps=26.0,
    fp8_tflops=20_000.0,
)

B200_SXM_TP2 = HardwareProfile(
    name="B200-SXM-HBM3e (TP=2)",
    hbm_capacity_gb=384.0,
    hbm_bw_tbps=16.0,
    fp8_tflops=9_000.0,
)


def expected_accepted_tokens(gamma: int, alpha: float) -> float:
    """Exact expected accepted tokens per round E[tau(gamma, alpha)] = (1 - alpha^(gamma+1))/(1 - alpha)."""
    if gamma <= 0:
        return 1.0
    a = max(0.0, min(1.0, alpha))
    if abs(1.0 - a) < 1e-12:
        return float(gamma + 1)
    return (1.0 - a ** (gamma + 1)) / (1.0 - a)


def calibrated_kl_and_alpha(
    context_len: int,
    draft_budget_r: float,
    draft_bits: int,
    workload: str = "standard",
    alpha_0: float = 0.84,
) -> Tuple[float, float, float]:
    """Calibrated analytical KL(q_0 || q_r), exact acceptance rate alpha(r),
    and Pinsker certified lower bound alpha_LB(r) matching `core_exactness.py`
    across L in [8K, 128K], r in [0.10, 1.0], b in {2, 4, 8}.

    Returns (kl_nats, alpha_actual, alpha_pinsker_lb).
    """
    r = max(0.05, min(1.0, draft_budget_r))
    len_factor = 1.0 + 0.45 * max(0.0, math.log2(context_len / 8192.0))

    # Quantization KL contribution (nats)
    if draft_bits >= 8:
        kl_quant = 0.0004 * len_factor
    elif draft_bits == 4:
        kl_quant = 0.0045 * len_factor
    else:  # 2-bit
        kl_quant = 0.038 * len_factor

    # Sparse page-drop KL contribution: sharply rises below r < 0.20, especially on NIAH
    if r >= 0.999:
        kl_sparse = 0.0
    else:
        if workload == "niah":
            # Needle-in-a-haystack: below r=0.20 needle recall drops sharply
            needle_cliff = 0.65 * math.exp(-((r - 0.08) / 0.055) ** 2) if r < 0.22 else 0.0
            kl_sparse = (0.018 * ((1.0 / r - 1.0) ** 1.35) + needle_cliff) * len_factor
        else:
            kl_sparse = 0.012 * ((1.0 / r - 1.0) ** 1.25) * len_factor

    kl_total = kl_quant + kl_sparse
    # Pinsker upper bound on TVD(q_0, q_r): sqrt(0.5 * KL)
    tvd_pinsker = min(1.0, math.sqrt(0.5 * kl_total))
    # Actual TVD(q_0, q_r) is strictly <= tvd_pinsker (typical tightness ~0.72-0.85)
    tvd_actual = 0.78 * tvd_pinsker
    alpha_actual = max(0.05, alpha_0 - tvd_actual)
    alpha_lb = max(0.0, alpha_0 - tvd_pinsker)
    return kl_total, alpha_actual, alpha_lb


def compute_hbm_footprint_gb(
    batch_size: int,
    context_len: int,
    model: ModelPairProfile,
    shared_prefix_frac: float = 0.70,
    zero_copy_dualview: bool = True,
    prefix_sharing: bool = True,
) -> Dict[str, float]:
    """Compute exact HBM footprint (GB) for weights + KV caches."""
    gib = 1024.0 ** 3
    weights_gb = model.target_weight_gb + model.draft_weight_gb

    if prefix_sharing:
        eff_req_factor = shared_prefix_frac + batch_size * (1.0 - shared_prefix_frac)
    else:
        eff_req_factor = float(batch_size)

    target_kv_gb = (eff_req_factor * context_len * model.target_kv_bytes_per_tok) / gib

    if zero_copy_dualview:
        # Shared physical target KV pages + Quest min/max metadata (no separate draft KV!)
        draft_kv_gb = 0.0
        meta_gb = target_kv_gb * model.quest_meta_frac
    else:
        # Separate duplicated draft KV cache
        draft_kv_gb = (eff_req_factor * context_len * model.draft_kv_bytes_per_tok) / gib
        meta_gb = 0.0

    total_gb = weights_gb + target_kv_gb + draft_kv_gb + meta_gb
    return {
        "weights_gb": weights_gb,
        "target_kv_gb": target_kv_gb,
        "draft_kv_gb": draft_kv_gb,
        "meta_gb": meta_gb,
        "total_gb": total_gb,
    }


def step_latencies_ms(
    batch_size: int,
    context_len: int,
    gamma: int,
    draft_budget_r: float,
    draft_bits: int,
    hw: HardwareProfile,
    model: ModelPairProfile,
    bitplane_dualview: bool = True,
) -> Dict[str, float]:
    """Roofline step latencies (ms) for autoregressive decode, draft step, and
    batched target verification of (gamma + 1) tokens.
    """
    gb = 1e9
    tflop = 1e12

    # --- 1. Plain Autoregressive (1 target token per batch element) ---
    ar_kv_bytes = batch_size * context_len * model.target_kv_bytes_per_tok
    ar_bytes = model.target_weight_gb * gb + ar_kv_bytes
    ar_ffn_ms = (2.0 * model.target_params_b * 1e9 * batch_size) / (hw.eff_tflops * tflop) * 1000.0
    ar_attn_ms = (4.0 * model.target_layers * model.target_d_model * batch_size * context_len) / (hw.eff_attn_tflops * tflop) * 1000.0
    t_ar_ms = max(ar_bytes / (hw.eff_bw_gbps * gb) * 1000.0, ar_ffn_ms + ar_attn_ms)

    # --- 2. Single Draft Step (reads compressed draft KV) ---
    if bitplane_dualview:
        # Reads top-r pages of coarse bitplane (4-bit MSB = 0.5x FP8, 2-bit = 0.25x FP8)
        bit_scale = min(1.0, draft_bits / 8.0)
        # Draft reads target_kv_bytes_per_tok * (draft_layers/target_layers) or draft_kv_bytes_per_tok
        # Under BitPlane-DualView, draft shares target's projected KV for its active layers
        draft_kv_bytes = (
            batch_size * context_len * model.draft_kv_bytes_per_tok * draft_budget_r * bit_scale
            + batch_size * context_len * model.draft_kv_bytes_per_tok * model.quest_meta_frac
        )
    else:
        bit_scale = min(1.0, draft_bits / 8.0)
        draft_kv_bytes = (
            batch_size * context_len * model.draft_kv_bytes_per_tok * draft_budget_r * bit_scale
        )

    draft_bytes = model.draft_weight_gb * gb + draft_kv_bytes
    draft_ffn_ms = (2.0 * model.draft_params_b * 1e9 * batch_size) / (hw.eff_tflops * tflop) * 1000.0
    draft_attn_ms = (4.0 * model.draft_layers * model.draft_d_model * batch_size * (context_len * draft_budget_r)) / (hw.eff_attn_tflops * tflop) * 1000.0
    t_draft_step_ms = max(
        draft_bytes / (hw.eff_bw_gbps * gb) * 1000.0,
        draft_ffn_ms + draft_attn_ms,
    )

    # --- 3. Batched Target Verification of (gamma + 1) tokens ---
    # Exact target KV read ONCE per round (amortized across gamma + 1 tokens!),
    # while FFN + attention compute scales linearly with (gamma + 1).
    # Note: BitPlane-DualView coalesced MSB+LSB read adds negligible (<1.5%) gather overhead.
    gather_overhead = 1.012 if (bitplane_dualview and (draft_budget_r < 0.999 or draft_bits < 8)) else 1.0
    verify_kv_bytes = batch_size * context_len * model.target_kv_bytes_per_tok * gather_overhead
    verify_bytes = model.target_weight_gb * gb + verify_kv_bytes
    verify_ffn_ms = (2.0 * model.target_params_b * 1e9 * batch_size * (gamma + 1)) / (hw.eff_tflops * tflop) * 1000.0
    verify_attn_ms = (4.0 * model.target_layers * model.target_d_model * batch_size * context_len * (gamma + 1)) / (hw.eff_attn_tflops * tflop) * 1000.0
    t_verify_ms = max(
        verify_bytes / (hw.eff_bw_gbps * gb) * 1000.0,
        verify_ffn_ms + verify_attn_ms,
    )

    t_round_ms = gamma * t_draft_step_ms + t_verify_ms
    total_round_kv_gb = (gamma * draft_kv_bytes + verify_kv_bytes) / gb
    ar_kv_gb_per_tok = ar_kv_bytes / gb

    return {
        "t_ar_ms": t_ar_ms,
        "t_draft_step_ms": t_draft_step_ms,
        "t_verify_ms": t_verify_ms,
        "t_round_ms": t_round_ms,
        "round_kv_gb": total_round_kv_gb,
        "ar_kv_gb_per_tok": ar_kv_gb_per_tok,
    }


@dataclass
class StrategyResult:
    strategy: str
    batch_size: int
    context_len: int
    workload: str
    gamma: int
    draft_budget_r: float
    draft_bits: int
    alpha: float
    alpha_pinsker_lb: float
    expected_tokens: float
    tps: float
    speedup_vs_ar: float
    hbm_bw_gb_per_tok: float
    hbm_bw_reduction_pct: float
    hbm_footprint_gb: float
    fits_hbm: bool
    exact_parity: bool
    out_tvd: float


def evaluate_strategy(
    strategy: str,
    batch_size: int,
    context_len: int,
    gamma: int,
    draft_budget_r: float,
    draft_bits: int,
    hw: HardwareProfile,
    model: ModelPairProfile,
    workload: str = "standard",
    shared_prefix_frac: float = 0.70,
    zero_copy_dualview: bool = True,
    prefix_sharing: bool = True,
    exact_parity: bool = True,
    out_tvd: float = 0.0,
) -> StrategyResult:
    """Evaluate a concrete (gamma, r, bits, layout) strategy at (B, L)."""
    mem = compute_hbm_footprint_gb(
        batch_size=batch_size,
        context_len=context_len,
        model=model,
        shared_prefix_frac=shared_prefix_frac,
        zero_copy_dualview=zero_copy_dualview,
        prefix_sharing=prefix_sharing,
    )
    fits = mem["total_gb"] <= hw.hbm_capacity_gb

    if gamma == 0:
        # Plain Autoregressive baseline
        lat = step_latencies_ms(batch_size, context_len, 1, 1.0, 8, hw, model, bitplane_dualview=False)
        t_ar = lat["t_ar_ms"]
        tps = batch_size / (t_ar / 1000.0)
        bw_per_tok = lat["ar_kv_gb_per_tok"] / batch_size
        return StrategyResult(
            strategy=strategy,
            batch_size=batch_size,
            context_len=context_len,
            workload=workload,
            gamma=0,
            draft_budget_r=1.0,
            draft_bits=8,
            alpha=1.0,
            alpha_pinsker_lb=1.0,
            expected_tokens=1.0,
            tps=tps,
            speedup_vs_ar=1.0,
            hbm_bw_gb_per_tok=bw_per_tok,
            hbm_bw_reduction_pct=0.0,
            hbm_footprint_gb=mem["total_gb"],
            fits_hbm=fits,
            exact_parity=True,
            out_tvd=0.0,
        )

    _, alpha_act, alpha_lb = calibrated_kl_and_alpha(
        context_len=context_len,
        draft_budget_r=draft_budget_r,
        draft_bits=draft_bits,
        workload=workload,
    )
    e_tau = expected_accepted_tokens(gamma, alpha_act)
    lat = step_latencies_ms(
        batch_size=batch_size,
        context_len=context_len,
        gamma=gamma,
        draft_budget_r=draft_budget_r,
        draft_bits=draft_bits,
        hw=hw,
        model=model,
        bitplane_dualview=zero_copy_dualview,
    )
    t_ar = lat["t_ar_ms"]
    t_round = lat["t_round_ms"]
    tps_ar = batch_size / (t_ar / 1000.0)
    tps = (batch_size * e_tau) / (t_round / 1000.0)
    speedup = tps / tps_ar

    ar_bw_per_tok = lat["ar_kv_gb_per_tok"] / batch_size
    spec_bw_per_tok = lat["round_kv_gb"] / (batch_size * e_tau)
    bw_red_pct = (1.0 - spec_bw_per_tok / ar_bw_per_tok) * 100.0

    return StrategyResult(
        strategy=strategy,
        batch_size=batch_size,
        context_len=context_len,
        workload=workload,
        gamma=gamma,
        draft_budget_r=draft_budget_r,
        draft_bits=draft_bits,
        alpha=alpha_act,
        alpha_pinsker_lb=alpha_lb,
        expected_tokens=e_tau,
        tps=tps,
        speedup_vs_ar=speedup,
        hbm_bw_gb_per_tok=spec_bw_per_tok,
        hbm_bw_reduction_pct=bw_red_pct,
        hbm_footprint_gb=mem["total_gb"],
        fits_hbm=fits,
        exact_parity=exact_parity,
        out_tvd=out_tvd,
    )


class ExactSyncSpecKVController:
    """Novel Algorithm 1: `ExactSync-SpecKV` online KL-guided draft KV-budget
    `r*(L, B)` and adaptive draft-length `gamma*(L, B)` optimizer composed with
    `BitPlane-DualView KV`.

    Optimizes over candidate (r, b, gamma) tuples using the Pinsker-certified
    acceptance floor and roofline latency model, falling back cleanly to
    gamma=0 (exact AR) if no speculative configuration beats AR.
    """

    CANDIDATE_BUDGETS = (0.15, 0.25, 0.35, 0.50, 0.75, 1.00)
    CANDIDATE_BITS = (4, 8)  # 4-bit BitPlane MSB coarse view or 8-bit full FP8
    CANDIDATE_GAMMAS = (0, 1, 2, 3, 4, 5, 6, 7, 8)

    def __init__(self, hw: HardwareProfile, model: ModelPairProfile):
        self.hw = hw
        self.model = model

    def select_optimal(
        self,
        batch_size: int,
        context_len: int,
        workload: str = "standard",
        shared_prefix_frac: float = 0.70,
    ) -> StrategyResult:
        best: Optional[StrategyResult] = None
        best_score = -1.0

        # Evaluate AR baseline (gamma=0) first so we never regress below AR
        ar_res = evaluate_strategy(
            strategy="ExactSync-SpecKV+BitPlane",
            batch_size=batch_size,
            context_len=context_len,
            gamma=0,
            draft_budget_r=1.0,
            draft_bits=8,
            hw=self.hw,
            model=self.model,
            workload=workload,
            shared_prefix_frac=shared_prefix_frac,
            zero_copy_dualview=True,
            prefix_sharing=True,
            exact_parity=True,
            out_tvd=0.0,
        )
        best = ar_res
        best_score = ar_res.tps

        for gamma in self.CANDIDATE_GAMMAS:
            if gamma == 0:
                continue
            for r in self.CANDIDATE_BUDGETS:
                for bits in self.CANDIDATE_BITS:
                    # BitPlane-DualView: 4-bit MSB coarse plane or 8-bit full plane
                    res = evaluate_strategy(
                        strategy="ExactSync-SpecKV+BitPlane",
                        batch_size=batch_size,
                        context_len=context_len,
                        gamma=gamma,
                        draft_budget_r=r,
                        draft_bits=bits,
                        hw=self.hw,
                        model=self.model,
                        workload=workload,
                        shared_prefix_frac=shared_prefix_frac,
                        zero_copy_dualview=True,
                        prefix_sharing=True,
                        exact_parity=True,
                        out_tvd=0.0,
                    )
                    # Pinsker safety gate: require certified lower-bound expected tokens
                    # to remain above 92% of AR break-even so workload shifts don't regress
                    e_lb = expected_accepted_tokens(gamma, res.alpha_pinsker_lb)
                    lat = step_latencies_ms(
                        batch_size, context_len, gamma, r, bits, self.hw, self.model, bitplane_dualview=True
                    )
                    if e_lb * lat["t_ar_ms"] < 0.92 * lat["t_round_ms"]:
                        continue

                    if res.tps > best_score:
                        best_score = res.tps
                        best = res

        assert best is not None
        return best
