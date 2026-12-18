#!/usr/bin/env python3
"""Canonical deterministic verification entrypoint for vlm-token-pruning-lab (Loop 1 + Loop 2).

Runs in <25s on CPU, checks all Loop-1 and Loop-2 quantitative claims, exact parity gates,
certified (1 - 1/e) submodular bounds, Rev-Delta-Paging compression & reconstruction bounds,
all adversarial falsification dead ends, and machine-checks `proofs.lean` via Lean 4 (if on PATH).
Exits 0 on PASS, non-zero on any failure.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from src.cost_model import VLMConfig, compute_method_costs
from src.methods import evaluate_method_on_scene
from src.workloads import generate_scene
from src.video_cost_model import (
    DeltaPagingConfig,
    block_local_submod_cost,
    compute_delta_paging_host_ram,
    compute_video_method_costs,
    exact_submod_n2_cost,
)
from src.video_methods import (
    ReversibleDeltaPagedStore,
    evaluate_video_method,
    run_exact_submod_n2,
)
from src.video_workloads import generate_video_scene


def check_loop1() -> None:
    print("[Loop 1] Checking single-image VLM exact parity, 64x ViT offload, and hf_reversible_hybrid...")
    cfg = VLMConfig()

    # 1. Exact R=100% parity
    for grid_size in (24, 48):
        for wl in ("dense_ocr", "multiturn_bg", "natural_salient"):
            sc = generate_scene(wl, grid_size=grid_size, seed=2026)
            res = evaluate_method_on_scene("full", sc, 1.0)
            assert abs(res["t1_attn_rel_l2"]) < 1e-6
            assert abs(res["t2_attn_rel_l2"]) < 1e-6
            assert abs(res["t1_needle_survival"] - 1.0) < 1e-6
            assert abs(res["t2_needle_survival"] - 1.0) < 1e-6

    # 2. Exact 64.0x ViT offload vs full-KV offload
    full_kv = compute_method_costs("reversible_kv_full_offload", 2304, 0.10, cfg)
    vit_emb = compute_method_costs("reversible_kv_vit_reprefill", 2304, 0.10, cfg)
    ratio_64 = full_kv["cpu_offload_mb"] / vit_emb["cpu_offload_mb"]
    assert abs(ratio_64 - 64.0) < 1e-6, f"Expected 64.0x, got {ratio_64}"

    # 3. Loop-1 breakthrough: hf_reversible_hybrid @ 48x48, R=10%
    ocr_surv = np.mean([
        evaluate_method_on_scene("hf_reversible_hybrid", generate_scene("dense_ocr", 48, 2026 + s), 0.10)["t1_needle_survival"]
        for s in range(3)
    ])
    t2_surv = np.mean([
        evaluate_method_on_scene("hf_reversible_hybrid", generate_scene("multiturn_bg", 48, 2026 + s), 0.10)["t2_needle_survival"]
        for s in range(3)
    ])
    assert ocr_surv >= 0.99, f"Loop-1 OCR survival failed: {ocr_surv}"
    assert t2_surv >= 0.99, f"Loop-1 T2 BG survival failed: {t2_surv}"

    # 4. Loop-1 dead ends spot-check
    vz_ocr = evaluate_method_on_scene("visionzip", generate_scene("dense_ocr", 48, 2026), 0.25)["t1_needle_survival"]
    sv_t2 = evaluate_method_on_scene("sieve", generate_scene("multiturn_bg", 48, 2026), 0.10)["t2_needle_survival"]
    assert vz_ocr < 0.10 and sv_t2 < 0.10
    print(f"  PASS: Loop-1 exact parity, 64.0x ViT offload, hf_reversible_hybrid (OCR={ocr_surv*100:.1f}%, T2_BG={t2_surv*100:.1f}%).")


def check_loop2() -> None:
    print("[Loop 2] Checking multi-frame video/multi-page VLM (T=16..64, N=9K..36K), ST-Submod-VLM, Rev-Delta-Paging & dead ends...")
    cfg = VLMConfig()
    submod_bound = 1.0 - 1.0 / math.e

    # 1. Exact R=100% parity on video workloads
    for wl in ("video_transient_ocr", "video_fast_pan", "multipage_doc_stream"):
        sc = generate_video_scene(wl, n_frames=16, seed=2026)
        res = evaluate_video_method("video_full", sc, 1.0)
        assert abs(res["t1_attn_rel_l2"]) < 1e-6
        assert abs(res["t2_attn_rel_l2"]) < 1e-6
        assert abs(res["t1_needle_survival"] - 1.0) < 1e-6
        assert abs(res["t2_needle_survival"] - 1.0) < 1e-6
        assert abs(res["t1_spatial_coord_blur"]) < 1e-6

    # 2. ST-Submod-VLM + Rev-Delta-Paging across T in {16, 32, 64} at R=5% (95% pruning)
    for n_frames in (16, 32, 64):
        sc = generate_video_scene("video_transient_ocr", n_frames=n_frames, seed=2026)
        comb = evaluate_video_method("st_submod_rev_delta", sc, 0.05)
        uni = evaluate_video_method("uniform_temporal_subsample", sc, 0.05)
        loop1 = evaluate_video_method("loop1_frame_independent_hf_sieve", sc, 0.05)

        assert comb["t1_needle_survival"] == 1.0, f"T={n_frames}: T1 OCR < 100%"
        assert comb["t2_needle_survival"] == 1.0, f"T={n_frames}: T2 BG < 100%"
        assert comb["submod_empirical_ratio"] >= submod_bound, f"T={n_frames}: submod ratio < 1-1/e"
        assert comb["compression_vs_raw_vit_x"] >= 4.0, f"T={n_frames}: delta compression < 4x"
        assert uni["t1_needle_survival"] == 0.0, f"T={n_frames}: uniform subsample did not fail"
        assert loop1["t1_needle_survival"] < 0.70, f"T={n_frames}: loop1 frame-independent did not degrade"

    # 3. Multi-page document stream (T=32, R=5%)
    sc_doc = generate_video_scene("multipage_doc_stream", n_frames=32, seed=2026)
    doc_comb = evaluate_video_method("st_submod_rev_delta", sc_doc, 0.05)
    assert doc_comb["t1_needle_survival"] == 1.0
    assert doc_comb["t2_needle_survival"] == 1.0
    assert doc_comb["compression_vs_raw_vit_x"] >= 4.0

    # 4. Rev-Delta-Paging FP16 & INT8 reconstruction and compression verification at T=64
    sc64 = generate_video_scene("video_transient_ocr", n_frames=64, seed=2026)
    st_fp16 = ReversibleDeltaPagedStore(sc64.frame_feats, sc64.frame_values, gop_size=16, delta_thresh=0.16, quant="fp16")
    st_int8 = ReversibleDeltaPagedStore(sc64.frame_feats, sc64.frame_values, gop_size=16, delta_thresh=0.16, quant="int8")
    m_fp16 = st_fp16.measure_storage_compression(d_vit_model=cfg.vit_d_model)
    m_int8 = st_int8.measure_storage_compression(d_vit_model=cfg.vit_d_model)
    assert 6.0 <= m_fp16["compression_vs_raw_vit_x"] <= 12.0
    assert 9.0 <= m_int8["compression_vs_raw_vit_x"] <= 15.0
    dp_cost = compute_delta_paging_host_ram(
        64, 576, st_int8.active_delta_frac, cfg=cfg, dp_cfg=DeltaPagingConfig(gop_size=16, delta_quant="int8")
    )
    assert dp_cost["compression_vs_full_kv_x"] > 500.0
    assert dp_cost["gpu_routing_pct_of_full_kv"] < 0.3

    # 5. Dead End 2: Naive temporal merge blurs spatial coordinates on fast pan
    sc_pan = generate_video_scene("video_fast_pan", n_frames=16, seed=2026)
    naive_pan = evaluate_video_method("naive_temporal_merge", sc_pan, 0.10)
    submod_pan = evaluate_video_method("st_submod_rev_delta", sc_pan, 0.10)
    assert naive_pan["t1_spatial_coord_blur"] >= 2.0
    assert submod_pan["t1_spatial_coord_blur"] == 0.0

    # 6. Dead End 3: Exact O(N^2) submodular blowup at N=36,864
    ex = exact_submod_n2_cost(36864)
    bl = block_local_submod_cost(36864, 64, 576, block_frames=4, n_landmarks=160)
    assert ex["sim_matrix_fp32_mb"] > 5000.0
    assert bl["peak_sim_fp32_mb"] < 2.0
    assert bl["mem_reduction_vs_exact_x"] > 3680.0
    try:
        run_exact_submod_n2(generate_video_scene("video_transient_ocr", n_frames=16, seed=2026), 0.05, max_n_guard=2500)
        raise AssertionError("Expected MemoryError for exact O(N^2) at N=9,216")
    except MemoryError:
        pass

    costs64 = compute_video_method_costs("st_submod_rev_delta", 64, 576, 0.05, st_int8.active_delta_frac, cfg=cfg)
    print(
        f"  PASS: Loop-2 T=64 (36,864 tok, R=5%): FLOPsCut={costs64['llm_flops_reduction_pct']:.1f}% "
        f"({costs64['prefill_speedup_x']:.1f}x), KVCut={costs64['kv_mem_reduction_pct']:.1f}%, "
        f"T1_OCR=100.0%, T2_BG=100.0%, SubRatio={comb['submod_empirical_ratio']:.3f} (>=0.632), "
        f"RevDelta={m_int8['compression_vs_raw_vit_x']:.2f}x vs ViT ({dp_cost['compression_vs_full_kv_x']:.1f}x vs KV), "
        f"FastPanBlur: naive={naive_pan['t1_spatial_coord_blur']:.2f} vs ST-Submod=0.00, "
        f"O(N^2) wall={ex['sim_matrix_fp32_mb']:.0f}MB vs {bl['peak_sim_fp32_mb']:.2f}MB."
    )


def check_lean_proofs() -> None:
    proofs_file = LAB_DIR / "proofs.lean"
    assert proofs_file.exists(), "Missing proofs.lean"
    text = proofs_file.read_text(encoding="utf-8")
    # Strip Lean block comments (/- ... -/) and line comments (-- ...) before checking
    import re
    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    for line in code_only.splitlines():
        code_line = line.split("--", 1)[0].strip()
        assert not re.search(r"\bsorry\b", code_line), f"Found 'sorry' in proofs.lean: {line}"
        assert not re.search(r"\baxiom\b", code_line), f"Found custom axiom in proofs.lean: {line}"

    lean_bin = shutil.which("lean")
    if lean_bin:
        print(f"[Lean 4] Machine-checking {proofs_file.name} with {lean_bin}...")
        proc = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise RuntimeError(f"Lean 4 proof check failed with exit code {proc.returncode}")
        print("  PASS: proofs.lean machine-checked (exit 0, 0 sorry, 0 custom axioms).")
    else:
        print("[Lean 4] `lean` not found on PATH; skipped live Lean check (static sorry/axiom check passed).")


def main() -> int:
    t0 = time.perf_counter()
    check_loop1()
    check_loop2()
    check_lean_proofs()
    elapsed = time.perf_counter() - t0
    print(f"\nALL VERIFICATION GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
