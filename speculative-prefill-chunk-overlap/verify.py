"""Deterministic verification entrypoint for `speculative-prefill-chunk-overlap/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import SpecPrefillPipelineSim, generate_mixed_workload


def main() -> int:
    workload = generate_mixed_workload(
        num_prefills=12,
        num_chats=24,
        chat_output_tokens=64,
        spec_k=4,
        seed=42,
    )
    sim = SpecPrefillPipelineSim(
        itl_slo_ms=35.0,
        base_decode_ms=11.0,
        decode_tok_ms=0.12,
        prefill_tok_ms=0.015,
        spec_k=4,
        draft_ms=6.5,
        overlap_sync_ms=0.6,
    )

    m_adapt = sim.run_workload(workload, "Adaptive-TokenBudget-Piggyback")
    m_overlap = sim.run_workload(workload, "StallFree-SpecChunk-Overlap")
    m_fcfs = sim.run_workload(workload, "PrefillFirst-NonChunked-FCFS")
    m_large = sim.run_workload(workload, "FixedLargeChunk-NoSpec")
    m_naive_spec = sim.run_workload(workload, "NaiveSpec-SerializedLargeChunk")

    all_metrics = (m_adapt, m_overlap, m_fcfs, m_large, m_naive_spec)
    for m in all_metrics:
        assert m.token_conservation_ok, f"{m.policy}: token conservation violated"

    # Novel algorithms maintain 0% ITL SLO violations and high per-user decode speed
    assert m_overlap.itl_slo_violation_rate == 0.0
    assert m_adapt.itl_slo_violation_rate == 0.0
    assert m_adapt.p99_itl_ms <= 35.0
    assert m_overlap.p99_itl_ms <= 35.0
    assert m_adapt.mean_prefill_ttft_ms < m_overlap.mean_prefill_ttft_ms

    # Falsified baselines break ITL SLO and/or suffer slow per-user decode
    assert m_fcfs.p99_itl_ms > 250.0
    assert m_large.p99_itl_ms > 70.0
    assert m_large.itl_slo_violation_rate > 0.20
    assert m_naive_spec.p99_itl_ms > 75.0
    assert m_naive_spec.itl_slo_violation_rate > 0.25

    tps_gain_vs_large = m_adapt.per_user_decode_tps / m_large.per_user_decode_tps
    p99_red_vs_fcfs = m_fcfs.p99_itl_ms / m_adapt.p99_itl_ms
    assert tps_gain_vs_large > 2.2, f"Expected >2.2x per-user decode TPS gain, got {tps_gain_vs_large:.2f}x"
    assert p99_red_vs_fcfs > 10.0, f"Expected >10x p99 ITL reduction vs FCFS, got {p99_red_vs_fcfs:.2f}x"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print("=== speculative-prefill-chunk-overlap VERIFY PASS ===")
    for m in all_metrics:
        print(
            f"{m.policy:32s} | user_TPS={m.per_user_decode_tps:5.1f} | TPOT={m.mean_chat_tpot_ms:5.2f}ms "
            f"| p99_ITL={m.p99_itl_ms:6.2f}ms | SLO_viol={m.itl_slo_violation_rate*100:5.1f}% "
            f"| mean_TTFT={m.mean_prefill_ttft_ms:7.1f}ms"
        )
    print(f"Per-user decode TPS gain (Adaptive vs FixedLargeChunk-NoSpec): {tps_gain_vs_large:.2f}x")
    print(f"p99 ITL reduction (Adaptive vs PrefillFirst-NonChunked-FCFS): {p99_red_vs_fcfs:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
