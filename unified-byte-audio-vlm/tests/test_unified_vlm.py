"""Unit, mathematical-invariant, and regression tests for `unified-byte-audio-vlm`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms import (
    CausalCrossModalPager,
    patch_bytes_blt_global_unguarded,
    patch_bytes_blt_guarded,
    run_method,
    select_visual_tokens_st_submod,
)
from models import DEFAULT_HW
from workloads import ByteChunk, build_workloads


def test_hardware_exact_identities() -> None:
    # 7B-class GQA BF16 KV = 2 * 32 * 8 * 128 * 2 = 131,072 B (128 KiB)
    assert DEFAULT_HW.kv_bytes_per_token == 131_072
    # Pre-LLM ViT FP16 embedding = 2,048 B -> exact 64x smaller than LLM KV
    assert DEFAULT_HW.vit_emb_bytes_per_patch == 2_048
    assert DEFAULT_HW.kv_bytes_per_token // DEFAULT_HW.vit_emb_bytes_per_patch == 64
    # Fixed duplex floor = 80 + 45 + 27 + 4 = 156.0 ms
    assert abs(DEFAULT_HW.fixed_duplex_floor_ms - 156.0) < 1e-9


def test_guarded_patcher_monotonic_length_bound_and_lossless() -> None:
    rng = np.random.default_rng(42)
    raw = bytes(rng.integers(33, 126, size=120, dtype=np.uint8))
    ent = rng.uniform(5.8, 7.6, size=120)
    chunk = ByteChunk(
        tick_idx=0,
        raw_bytes=raw,
        byte_entropies=ent,
        is_high_entropy_burst=True,
        is_code_syntax_critical=False,
    )

    p_min = 3
    guarded, mm_g = patch_bytes_blt_guarded(chunk, p_min=p_min, p_max=12)
    unguarded, mm_u = patch_bytes_blt_global_unguarded(chunk)

    assert mm_g == 0 and mm_u == 0
    assert b"".join(guarded) == raw
    assert b"".join(unguarded) == raw
    # All non-final guarded patches satisfy length >= p_min
    assert all(len(p) >= p_min for p in guarded[:-1])
    # Guarded produces at most ceil(L / p_min) patches, while unguarded collapses to ~1 B/patch
    assert len(guarded) <= (len(raw) + p_min - 1) // p_min
    assert len(unguarded) >= 100


def test_causal_cross_modal_pager_floors_and_ceiling() -> None:
    pager = CausalCrossModalPager(
        hw=DEFAULT_HW,
        hbm_max_tokens=1000,
        audio_floor=200,
        text_floor=300,
        visual_floor=300,
        reversible=True,
    )
    pager.admit_audio(250)
    pager.admit_text(400)
    pager.admit_visual_frame(build_workloads(seed=7)[0].ticks[0].visual_frame, np.arange(500))
    total = pager.hbm_audio + pager.hbm_text + pager.hbm_visual
    assert total <= 1000
    assert pager.hbm_audio >= 200
    assert pager.hbm_text >= 300
    assert pager.hbm_visual >= 300


def test_st_submod_pins_100pct_transient_ocr() -> None:
    wl = build_workloads(seed=2026)[0]
    ocr_frames = [t.visual_frame for t in wl.ticks if t.visual_frame is not None and np.any(t.visual_frame.ocr_mask)]
    assert len(ocr_frames) >= 3
    for vf in ocr_frames:
        kept = set(select_visual_tokens_st_submod(vf, budget=29, pin_ocr=True).tolist())
        ocr_idx = np.where(vf.ocr_mask)[0]
        assert all(int(i) in kept for i in ocr_idx)


def test_omni_patch_router_vs_dead_ends_end_to_end() -> None:
    workloads = build_workloads(seed=2026)
    burst_wl = workloads[1]  # high_entropy_burst_duplex_ocr

    omni = run_method(burst_wl, "omni_patch_router")
    static = run_method(burst_wl, "static_bpe_fixed_vit_50hz")
    ug_global = run_method(burst_wl, "unguarded_global_pruning")
    ug_blt = run_method(burst_wl, "unguarded_blt_duplex")
    noncausal = run_method(burst_wl, "noncausal_batch_pooled")
    irrev = run_method(burst_wl, "irreversible_visual_drop")

    # OmniPatch-Router wins on every dimension simultaneously
    assert omni.duplex_sla_pass and omni.duplex_max_ms < 200.0
    assert omni.turn1_ocr_recall_pct == 100.0
    assert omni.turn2_bg_recall_pct == 100.0
    assert omni.max_tick_tokens <= 40
    assert omni.roundtrip_byte_mismatches == 0

    # Each dead end fails its predicted failure mode
    assert not static.duplex_sla_pass and static.tflops_per_sec > 7.5 * omni.tflops_per_sec
    assert ug_global.turn1_ocr_recall_pct <= 15.0 and ug_global.byte_bpb > 1.4
    assert not ug_blt.duplex_sla_pass and ug_blt.duplex_p95_ms > 200.0
    assert not noncausal.duplex_sla_pass and noncausal.duplex_p95_ms > 480.0
    assert irrev.turn2_bg_recall_pct == 0.0
