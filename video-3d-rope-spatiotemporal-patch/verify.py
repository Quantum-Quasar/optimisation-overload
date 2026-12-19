#!/usr/bin/env python3
"""Deterministic verification suite for video-3d-rope-spatiotemporal-patch."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sim import (  # noqa: E402
    run_benchmark_suite,
    verify_rope3d_shift_invariance,
    verify_static_weighted_attention_parity,
)


def find_lean() -> str | None:
    cand = Path("/home/spark/.elan/bin/lean")
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    # 1. Exact 3D-RoPE shift invariance & static weighted attention parity
    rope_err = verify_rope3d_shift_invariance(seed=42)
    attn_err = verify_static_weighted_attention_parity(window=16, seed=42)
    check(rope_err < 1e-12, f"Exact 3D-RoPE relative-offset shift invariance: max_err={rope_err:.2e} (<1e-12)")
    check(attn_err < 1e-12, f"Exact static-background weighted attention parity (W=16): max_err={attn_err:.2e} (<1e-12)")

    # 2. 10-minute video prefill benchmark suite
    res = run_benchmark_suite(seed=42)
    dense = res["dense_video"]
    u1 = res["uniform_1fps"]
    sp = res["spatial_only_pool"]
    nv = res["naive_reindex_rope"]
    tm = res["tubemerge_3drope"]

    # Check 3: TubeMerge-3DRoPE compression, quadratic attention speedup, prefill speedup, KV reduction
    alpha2_err = abs(tm.attn_speedup_vs_dense - tm.compression_ratio ** 2)
    check(
        tm.compression_ratio > 15.0
        and alpha2_err < 1e-6
        and tm.attn_speedup_vs_dense > 250.0
        and tm.prefill_speedup_vs_dense > 30.0
        and tm.kv_footprint_gb < 0.70
        and tm.event_recall_pct == 100.0
        and tm.spatial_motion_snr == 1.0
        and tm.static_recon_mse < 1e-24,
        (
            f"TubeMerge-3DRoPE vs Dense: {tm.num_tokens} vs {dense.num_tokens} tok ({tm.compression_ratio:.2f}x), "
            f"attn {tm.attn_speedup_vs_dense:.1f}x (exact alpha^2), prefill {tm.prefill_latency_ms:.1f}ms vs "
            f"{dense.prefill_latency_ms:.1f}ms ({tm.prefill_speedup_vs_dense:.2f}x), KV {tm.kv_footprint_gb:.2f}GB vs "
            f"{dense.kv_footprint_gb:.2f}GB, recall=100%, static_MSE={tm.static_recon_mse:.1e}"
        ),
    )

    # Check 4: Graveyard — Uniform 1fps misses rapid motion events
    check(
        u1.event_recall_pct <= 30.0 and tm.event_recall_pct == 100.0 and u1.prefill_latency_ms / tm.prefill_latency_ms > 4.5,
        (
            f"vs Uniform 1fps: TubeMerge recall={tm.event_recall_pct:.1f}% vs Uniform 1fps={u1.event_recall_pct:.1f}% "
            f"(misses {100.0 - u1.event_recall_pct:.1f}% of rapid events), while {u1.prefill_latency_ms / tm.prefill_latency_ms:.2f}x faster"
        ),
    )

    # Check 5: Graveyard — Spatial-Only 2x2 Pooling blurs localized motion & under-compresses
    check(
        sp.spatial_motion_snr == 0.25 and tm.spatial_motion_snr == 1.0 and sp.num_tokens / tm.num_tokens > 3.9,
        (
            f"vs Spatial-Only 2x2 Pool: TubeMerge spatial SNR={tm.spatial_motion_snr:.2f} vs {sp.spatial_motion_snr:.2f} "
            f"(4x sharper) and {sp.num_tokens / tm.num_tokens:.2f}x fewer tokens ({tm.num_tokens} vs {sp.num_tokens})"
        ),
    )

    # Check 6: Graveyard — Naive contiguous re-indexing corrupts 3D-RoPE temporal phase
    check(
        nv.mean_temporal_phase_err_frames > 1000.0 and tm.mean_temporal_phase_err_frames < 1.0,
        (
            f"vs Naive Re-Indexed TubeMerge: TubeMerge phase_err={tm.mean_temporal_phase_err_frames:.2f} frames "
            f"vs Naive={nv.mean_temporal_phase_err_frames:.1f} frames (>1000x phase corruption)"
        ),
    )

    # Check 7: Lean 4 pure Init proofs (>= 8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms)
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 8,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
