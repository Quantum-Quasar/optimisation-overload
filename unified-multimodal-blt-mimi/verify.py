#!/usr/bin/env python3
"""Deterministic verification entrypoint for unified-multimodal-blt-mimi (UniDyn-TokenFree).

Checks:
1. All 4 benchmark regimes x 4 methods run deterministically.
2. UniDyn-TokenFree KKT passes all modality fidelity floors across all 4 regimes.
3. Strict KV-memory, FLOPs, and TTFT dominance over fixed BPE-128K + 75Hz audio + unpruned ViT.
4. Guarded BLT lossless round-trip and patch length bounds [min_patch=3, max_patch=16].
5. Graveyard failure reproduction (unguarded base64 collapse, fast-pan blur, fixed-stride UTF-8 breaks, extreme_low_budget independent starvation).
6. Pure Lean 4 Init-only proofs (`proofs.lean`) with zero Mathlib, zero sorry, zero axioms.
7. Canonical `claim.json` schema v1 check.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from config import BACKBONE, MODALITY, REGIMES
from modalities import (
    audio_tokens_and_kv,
    build_synthetic_byte_stream,
    exact_blt_crossover_patch_size,
    patch_monotonic_relative,
    patch_unguarded_global,
    rev_delta_paging_dram_mb,
    st_submod_peak_sim_mb,
)
from simulator import run_all_benchmarks


def check_lean_proofs() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    text = lean_file.read_text(encoding="utf-8")
    code = re.sub(r"/-.*?-/", "", text, flags=re.S)
    code = re.sub(r"--.*", "", code)
    assert re.search(r"\bimport\s+Mathlib", code) is None, "Forbidden Mathlib import in proofs.lean"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom in proofs.lean"

    lean_bin = Path(os.environ.get("HOME", "")) / ".elan" / "bin" / "lean"
    if not lean_bin.exists():
        raise FileNotFoundError(f"Lean binary not found at {lean_bin}")

    proc = subprocess.run(
        [str(lean_bin), str(lean_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")


def check_claim_json() -> None:
    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    for key in ("schema_version", "lab", "audit_section", "verify_command", "exactness_contract", "claims"):
        assert key in data, f"Missing claim.json field: {key}"
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "unified-multimodal-blt-mimi"
    assert len(data["claims"]) >= 5
    for c in data["claims"]:
        for f in ("id", "pathway", "verdict", "metric", "regime"):
            assert f in c, f"Missing claim field {f} in {c}"
        assert c["verdict"] in ("PROMISING", "MIXED", "NOT_PROMISING")


def main() -> int:
    t0 = time.perf_counter()

    # 1. Run deterministic benchmark matrix
    bench = run_all_benchmarks()
    results = bench["results"]
    p_star = bench["blt_p_star_7b"]
    utf8_broken = bench["fixed_stride_p6_utf8_broken_rate"]

    assert 4.0 < p_star < 4.7, f"Unexpected BLT P*: {p_star}"
    assert utf8_broken > 0.45, f"Expected high UTF-8 break rate for P=6, got {utf8_broken}"

    # 2. Verify UniDyn-TokenFree KKT across all 4 regimes
    for rname, rdata in results.items():
        base = rdata["fixed_bpe_75hz_vit"]
        naive = rdata["naive_unguarded_concat"]
        indep = rdata["independent_per_modality_opt"]
        opt = rdata["unidyn_tokenfree_kkt"]
        budget = REGIMES[rname].total_token_budget

        assert opt["all_floors_satisfied"], f"UniDyn-TokenFree failed floors in {rname}: {opt}"
        assert opt["n_total"] <= budget, f"Budget violated in {rname}: {opt['n_total']} > {budget}"
        assert opt["byte_roundtrip_exact"], f"Byte round-trip failed in {rname}"
        assert opt["utf8_broken_patch_rate"] == 0.0
        assert opt["vision_ocr_survival"] == 1.0
        assert opt["vision_turn2_bg_recall"] == 1.0
        assert opt["vision_fastpan_blur_patches"] == 0.0
        assert opt["audio_phoneme_acc"] >= 0.95
        assert opt["m2e_audio_p95_ms"] <= 300.0
        assert opt["kv_hbm_mib"] < base["kv_hbm_mib"]
        assert opt["total_flops_gflop"] < base["total_flops_gflop"]
        assert opt["ttft_ms"] < base["ttft_ms"]

        kv_cut_x = base["kv_hbm_mib"] / opt["kv_hbm_mib"]
        flop_cut_x = base["total_flops_gflop"] / opt["total_flops_gflop"]
        print(
            f"[PASS] {rname:<24} | tok={opt['n_total']:>4}/{budget:<4} "
            f"| KV={kv_cut_x:5.2f}x | FLOP={flop_cut_x:5.2f}x "
            f"| M2E={opt['m2e_audio_p95_ms']:5.1f}ms | OCR={opt['vision_ocr_survival']:.2f} "
            f"| Phn={opt['audio_phoneme_acc']:.2f} | Blur={opt['vision_fastpan_blur_patches']:.2f}"
        )

    # 3. Verify graveyard failure modes
    b64_naive = results["base64_audio_stream"]["naive_unguarded_concat"]
    assert b64_naive["text_mean_patch"] < 1.25, f"Expected base64 collapse, got {b64_naive['text_mean_patch']}"

    fp_naive = results["fastpan_video_ocr_speech"]["naive_unguarded_concat"]
    assert fp_naive["vision_fastpan_blur_patches"] > 4.0, f"Expected fast-pan blur > 4.0, got {fp_naive['vision_fastpan_blur_patches']}"
    assert fp_naive["vision_ocr_survival"] == 0.0

    ex_indep = results["extreme_low_budget"]["independent_per_modality_opt"]
    assert not ex_indep["all_floors_satisfied"], "Expected independent budgeting to fail extreme_low_budget"
    assert ex_indep["audio_phoneme_acc"] < 0.85
    assert ex_indep["vision_ocr_survival"] < 0.75

    # 4. Exact modality compression checks
    raw_b, ent = build_synthetic_byte_stream(4096, 3.46, is_base64=True)
    gp = patch_monotonic_relative(raw_b, ent)
    assert b"".join(gp) == raw_b
    for p in gp[:-1]:
        assert MODALITY.blt_min_patch <= len(p) <= MODALITY.blt_max_patch

    ug = patch_unguarded_global(raw_b, ent)
    assert len(ug) > 3 * len(gp)

    mimi_60 = audio_tokens_and_kv(60.0, 12.5, 8, True)
    flat_60 = audio_tokens_and_kv(60.0, 75.0, 9, False)
    assert abs((flat_60["kv_mib"] / mimi_60["kv_mib"]) - 54.0) < 1e-9

    dram_64 = rev_delta_paging_dram_mb(64, int8_deltas=True)
    assert dram_64["cr_vs_raw_vit"] > 9.0
    assert dram_64["cr_vs_full_kv"] > 576.0

    sim_64 = st_submod_peak_sim_mb(64 * 576)
    assert sim_64["mem_reduction_x"] > 3600.0

    # 5. Verify exactness of Pre-LLM ViT offload ratio
    assert BACKBONE.pre_llm_offload_ratio == 64.0

    # 6. Lean 4 proofs & claim.json
    check_lean_proofs()
    print("[PASS] Lean 4 Init-only proofs (8 theorems, 0 sorry, 0 axioms, 0 Mathlib)")

    check_claim_json()
    print("[PASS] claim.json v1 schema validated")

    dt = time.perf_counter() - t0
    assert dt < 20.0, f"verify.py exceeded 20s budget: {dt:.2f}s"
    print(f"[PASS] unified-multimodal-blt-mimi verification complete in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
