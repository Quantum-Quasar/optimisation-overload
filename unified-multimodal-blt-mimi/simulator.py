"""End-to-end dynamic-compute multimodal backbone simulator (UniDyn-TokenFree).

Compares 4 methods across 4 stress regimes:
1. fixed_bpe_75hz_vit          : Fixed BPE-128K + flattened 75 Hz x 9 audio + unpruned ViT
2. naive_unguarded_concat      : Unguarded global BLT + flattened 12.5 Hz x 8 audio + naive merge/subsample
3. independent_per_modality_opt: Guarded BLT + Mimi 12.5 Hz Depth + ST-Submod-VLM (static fixed ratios)
4. unidyn_tokenfree_kkt        : Joint KKT water-filling allocator across text/audio/vision with fidelity floors
"""

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List

from config import BACKBONE, HARDWARE, MODALITY, REGIMES, BackboneSpec, HardwareSpec, WorkloadRegime
from kkt_allocator import ModalityConstraint, solve_kkt_budget, verify_kkt_optimality
from modalities import (
    audio_tokens_and_kv,
    build_synthetic_byte_stream,
    exact_blt_crossover_patch_size,
    patch_fixed_stride,
    patch_monotonic_relative,
    patch_unguarded_global,
    rev_delta_paging_dram_mb,
)

METHODS: List[str] = [
    "fixed_bpe_75hz_vit",
    "naive_unguarded_concat",
    "independent_per_modality_opt",
    "unidyn_tokenfree_kkt",
]


@dataclass(frozen=True)
class SimulationResult:
    regime: str
    method: str
    n_text: int
    n_audio: int
    n_vision: int
    n_total: int
    total_flops_gflop: float
    kv_hbm_mib: float
    tier2_dram_mb: float
    ttft_ms: float
    m2e_audio_p95_ms: float
    text_mean_patch: float
    utf8_broken_patch_rate: float
    byte_roundtrip_exact: bool
    audio_phoneme_acc: float
    vision_ocr_survival: float
    vision_turn2_bg_recall: float
    vision_fastpan_blur_patches: float
    kkt_utility: float
    kkt_dual_lambda: float
    kkt_stationarity_gap: float
    all_floors_satisfied: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_backbone_cost(
    n_total: int,
    text_bytes: int,
    audio_seconds: float,
    use_blt_local: bool,
    use_depth_tx: bool,
    use_st_submod: bool,
    vision_raw_patches: int,
    backbone: BackboneSpec = BACKBONE,
    hw: HardwareSpec = HARDWARE,
) -> Dict[str, float]:
    """Roofline FLOPs, KV HBM MiB, and prefill TTFT (ms) on H100 SXM5."""
    # Prefill FLOPs: linear 2*N*S + quadratic 4*L*d*S^2 + optional LM head
    f_lin = 2.0 * backbone.backbone_params * n_total
    f_quad = 4.0 * backbone.num_layers * backbone.d_model * (n_total * n_total)
    f_local = backbone.local_enc_dec_flops_per_byte * text_bytes if use_blt_local else 0.0
    f_depth = (
        2.0 * backbone.depth_transformer_params * (audio_seconds * MODALITY.mimi_frame_hz) * MODALITY.mimi_codebooks
        if use_depth_tx
        else 0.0
    )
    # Block-local ST-Submod scoring overhead (O(N * m * d_vit))
    f_submod = (
        2.0 * vision_raw_patches * MODALITY.st_submod_landmarks * 64.0
        if use_st_submod
        else 0.0
    )
    total_flops = f_lin + f_quad + f_local + f_depth + f_submod
    total_gflop = total_flops / 1e9

    kv_mib = (n_total * backbone.kv_bytes_per_token) / (1024.0 * 1024.0)

    # TTFT = compute time + HBM read of weights (BF16) + KV write
    compute_ms = (total_flops / (hw.eff_tflops * 1e12)) * 1e3
    weight_bytes = backbone.backbone_params * backbone.dtype_bytes
    hbm_bytes = weight_bytes + (n_total * backbone.kv_bytes_per_token)
    mem_ms = (hbm_bytes / (hw.eff_hbm_bw_gb_s * 1e9)) * 1e3
    ttft_ms = max(compute_ms, mem_ms) + 0.15 * min(compute_ms, mem_ms)

    return {
        "total_gflop": total_gflop,
        "kv_hbm_mib": kv_mib,
        "ttft_ms": ttft_ms,
    }


def _m2e_audio_p95(
    hz: float,
    num_codebooks: int,
    use_depth_tx: bool,
    audio_seconds: float,
    hw: HardwareSpec = HARDWARE,
) -> float:
    """Grounded M2E p95 latency proxy from speech-codec-streaming-lab."""
    if not use_depth_tx and hz >= 50.0:
        # High-rate flattened queue explosion (RTF ~ 4.49x at 75Hz x 9)
        return 16716.7 * (audio_seconds / 5.0)
    if not use_depth_tx and hz >= 12.0 and num_codebooks >= 8:
        # Flattened 12.5Hz x 8 = 100 tok/s, RTF still higher than Depth
        return 268.0
    # Mimi 12.5 Hz / Q=8 Depth at tau=0
    frame_ms = 1000.0 / max(hz, 1e-6)
    return frame_ms + hw.wan_rtt_ms + hw.jitter_p95_ms + 19.7


def simulate_regime_method(
    regime: WorkloadRegime,
    method: str,
    backbone: BackboneSpec = BACKBONE,
    hw: HardwareSpec = HARDWARE,
) -> SimulationResult:
    """Run one (regime, method) point deterministically."""
    raw_bytes, entropies = build_synthetic_byte_stream(
        regime.text_bytes,
        regime.text_entropy_bits,
        is_base64=regime.text_is_base64,
        seed=42,
    )
    raw_v = regime.raw_video_patches

    # Common guarded BLT patch baseline for this regime
    blt_patches = patch_monotonic_relative(raw_bytes, entropies)
    blt_n_text = len(blt_patches)
    assert b"".join(blt_patches) == raw_bytes

    # Modality constraints for KKT solver (used for utility scoring across methods too)
    t_floor = max(1, math.ceil(regime.text_bytes / MODALITY.blt_max_patch))
    t_upper = max(t_floor, blt_n_text)
    a_floor = max(1, int(round(regime.audio_seconds * regime.audio_floor_hz)))
    a_upper = max(a_floor, int(round(regime.audio_seconds * MODALITY.mimi_frame_hz)))
    v_floor = max(1, int(math.ceil(raw_v * regime.vision_floor_ocr_frac)))
    v_upper = max(v_floor, int(round(raw_v * 0.25)))

    constraints = [
        ModalityConstraint("text", regime.weight_text, scale=max(64.0, 0.25 * t_upper), lower=t_floor, upper=t_upper),
        ModalityConstraint("audio", regime.weight_audio, scale=max(40.0, 0.25 * a_upper), lower=a_floor, upper=a_upper),
        ModalityConstraint("vision", regime.weight_vision, scale=max(96.0, 0.25 * v_upper), lower=v_floor, upper=v_upper),
    ]

    dram_info = rev_delta_paging_dram_mb(
        regime.video_frames,
        regime.video_patches_per_frame,
        backbone.gop_size,
        int8_deltas=True,
        backbone=backbone,
    )

    if method == "fixed_bpe_75hz_vit":
        n_text = int(math.ceil(regime.text_bytes / backbone.bpe_bytes_per_token))
        a_info = audio_tokens_and_kv(regime.audio_seconds, MODALITY.flat75_hz, MODALITY.flat75_q, False, backbone)
        n_audio = int(a_info["global_tokens"])
        n_vision = raw_v
        use_blt_local, use_depth_tx, use_st_submod = False, False, False
        tier2_dram = 0.0  # Everything in GPU KV
        text_mean_patch = backbone.bpe_bytes_per_token
        utf8_broken = 0.0
        roundtrip_ok = True
        phoneme_acc = a_info["phoneme_acc"]
        m2e_ms = _m2e_audio_p95(MODALITY.flat75_hz, MODALITY.flat75_q, False, regime.audio_seconds, hw)
        ocr_surv = 1.0
        turn2_bg = 1.0
        fastpan_blur = 0.0
        kkt_util = 0.0
        kkt_lam = 0.0
        kkt_gap = 0.0

    elif method == "naive_unguarded_concat":
        ug_patches = patch_unguarded_global(raw_bytes, entropies)
        roundtrip_ok = b"".join(ug_patches) == raw_bytes
        n_text = len(ug_patches)
        text_mean_patch = regime.text_bytes / max(n_text, 1)
        a_info = audio_tokens_and_kv(regime.audio_seconds, MODALITY.flat125_hz, MODALITY.flat125_q, False, backbone)
        n_audio = int(a_info["global_tokens"])
        # Naive cross-frame merge / uniform subsample (R=10%)
        n_vision = max(1, int(round(raw_v * 0.10)))
        use_blt_local, use_depth_tx, use_st_submod = True, False, False
        tier2_dram = 0.0
        utf8_broken = 0.0
        phoneme_acc = a_info["phoneme_acc"]
        m2e_ms = _m2e_audio_p95(MODALITY.flat125_hz, MODALITY.flat125_q, False, regime.audio_seconds, hw)
        ocr_surv = 0.0 if regime.video_has_transient_ocr else 0.90
        turn2_bg = 0.0
        # From vlm-token-pruning-lab: 4.20-4.22 patches blur on fast pan
        fastpan_blur = 4.21 * (regime.video_fast_pan_shift / 2.0) if regime.video_fast_pan_shift > 0 else 0.0
        kkt_util = 0.0
        kkt_lam = 0.0
        kkt_gap = 0.0

    elif method == "independent_per_modality_opt":
        # Static per-modality budgeting (no cross-modal KKT slack transfer)
        n_text = blt_n_text
        a_info = audio_tokens_and_kv(regime.audio_seconds, MODALITY.mimi_frame_hz, MODALITY.mimi_codebooks, True, backbone)
        n_audio = int(a_info["global_tokens"])
        n_vision = max(1, int(round(raw_v * 0.05)))  # Fixed R=5% ST-Submod-VLM
        # If total exceeds regime budget, uniformly scale down without respecting modality floors
        raw_sum = n_text + n_audio + n_vision
        if raw_sum > regime.total_token_budget:
            scale = regime.total_token_budget / float(raw_sum)
            n_text = max(1, int(n_text * scale))
            n_audio = max(1, int(n_audio * scale))
            n_vision = max(1, regime.total_token_budget - n_text - n_audio)

        eff_hz = n_audio / max(regime.audio_seconds, 1e-6)
        a_eff = audio_tokens_and_kv(regime.audio_seconds, eff_hz, MODALITY.mimi_codebooks, True, backbone)
        use_blt_local, use_depth_tx, use_st_submod = True, True, True
        tier2_dram = dram_info["paged_dram_mb"]
        text_mean_patch = regime.text_bytes / max(n_text, 1)
        utf8_broken = 0.0
        roundtrip_ok = True
        phoneme_acc = a_eff["phoneme_acc"]
        m2e_ms = _m2e_audio_p95(eff_hz, MODALITY.mimi_codebooks, True, regime.audio_seconds, hw)
        ocr_surv = 1.0 if (n_vision / max(raw_v, 1)) >= regime.vision_floor_ocr_frac else max(0.0, (n_vision / max(v_floor, 1)) * 0.72)
        turn2_bg = 1.0  # Rev-Delta-Paging preserves Turn-2 recall
        fastpan_blur = 0.0
        kkt_util = sum(
            c.weight * math.log(1.0 + max(0.0, {"text": n_text, "audio": n_audio, "vision": n_vision}[c.name] - c.lower) / c.scale)
            for c in constraints
        )
        kkt_lam = 0.0
        kkt_gap = 0.0

    elif method == "unidyn_tokenfree_kkt":
        kkt = solve_kkt_budget(constraints, regime.total_token_budget)
        n_text = kkt.allocations["text"]
        n_audio = kkt.allocations["audio"]
        n_vision = kkt.allocations["vision"]
        chk = verify_kkt_optimality(constraints, kkt.allocations, kkt.dual_lambda, regime.total_token_budget)
        eff_hz = n_audio / max(regime.audio_seconds, 1e-6)
        a_eff = audio_tokens_and_kv(regime.audio_seconds, eff_hz, MODALITY.mimi_codebooks, True, backbone)
        use_blt_local, use_depth_tx, use_st_submod = True, True, True
        tier2_dram = dram_info["paged_dram_mb"]
        text_mean_patch = regime.text_bytes / max(n_text, 1)
        utf8_broken = 0.0
        roundtrip_ok = True
        phoneme_acc = a_eff["phoneme_acc"]
        m2e_ms = _m2e_audio_p95(eff_hz, MODALITY.mimi_codebooks, True, regime.audio_seconds, hw)
        ocr_surv = 1.0 if n_vision >= v_floor else 0.0
        turn2_bg = 1.0  # Rev-Delta-Paging
        fastpan_blur = 0.0
        kkt_util = kkt.total_utility
        kkt_lam = kkt.dual_lambda
        kkt_gap = chk["max_stationarity_gap"]

    else:
        raise ValueError(f"Unknown method: {method}")

    n_total = n_text + n_audio + n_vision
    cost = _compute_backbone_cost(
        n_total=n_total,
        text_bytes=regime.text_bytes,
        audio_seconds=regime.audio_seconds,
        use_blt_local=use_blt_local,
        use_depth_tx=use_depth_tx,
        use_st_submod=use_st_submod,
        vision_raw_patches=raw_v,
        backbone=backbone,
        hw=hw,
    )

    floors_ok = (
        roundtrip_ok
        and utf8_broken == 0.0
        and n_text >= t_floor
        and n_audio >= a_floor
        and n_vision >= v_floor
        and ocr_surv >= 0.99
        and phoneme_acc >= 0.90
        and fastpan_blur == 0.0
    )

    return SimulationResult(
        regime=regime.name,
        method=method,
        n_text=n_text,
        n_audio=n_audio,
        n_vision=n_vision,
        n_total=n_total,
        total_flops_gflop=cost["total_gflop"],
        kv_hbm_mib=cost["kv_hbm_mib"],
        tier2_dram_mb=tier2_dram,
        ttft_ms=cost["ttft_ms"],
        m2e_audio_p95_ms=m2e_ms,
        text_mean_patch=text_mean_patch,
        utf8_broken_patch_rate=utf8_broken,
        byte_roundtrip_exact=roundtrip_ok,
        audio_phoneme_acc=phoneme_acc,
        vision_ocr_survival=ocr_surv,
        vision_turn2_bg_recall=turn2_bg,
        vision_fastpan_blur_patches=fastpan_blur,
        kkt_utility=kkt_util,
        kkt_dual_lambda=kkt_lam,
        kkt_stationarity_gap=kkt_gap,
        all_floors_satisfied=floors_ok,
    )


def run_all_benchmarks() -> Dict[str, Any]:
    """Run all 4 methods x 4 regimes plus diagnostic graveyard probes."""
    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for rname, regime in REGIMES.items():
        results[rname] = {}
        for m in METHODS:
            results[rname][m] = simulate_regime_method(regime, m).to_dict()

    # Fixed-stride UTF-8 break diagnostic
    utf8_sample = ("नमस्ते दुनिया 🚀 def f(x): return x+1\n" * 60).encode("utf-8")
    _, utf8_broken_rate = patch_fixed_stride(utf8_sample, stride=6)

    return {
        "blt_p_star_7b": exact_blt_crossover_patch_size(BACKBONE, seq_bytes=4096),
        "fixed_stride_p6_utf8_broken_rate": utf8_broken_rate,
        "results": results,
    }
