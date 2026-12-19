"""Verification entrypoint for Wave 76 Lab 2: chunked-prefill-stall-free-batch."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import H100_SXM5_70B_SPEC, evaluate_all_chunk_policies


def main() -> int:
    # 1. Pure Lean 4.36.0 core proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Evaluate chunked prefill policies
    res = evaluate_all_chunk_policies(H100_SXM5_70B_SPEC)
    roof = res["slo_roofline_chunker"]
    srpt = res["adaptive_piggyback_srpt"]
    d1 = res["d1_unchunked_prefill"]
    d2 = res["d2_tiny_chunk_64"]
    d3 = res["d3_static_chunk_2048"]

    # Exactness contract: causal attention parity < 1e-13 & all 20 jobs completed
    for m in res.values():
        assert m.max_causal_attn_fp64_err < 1e-13, f"{m.policy} attn err {m.max_causal_attn_fp64_err}"
        assert m.completed_jobs == 20, f"{m.policy} dropped jobs"

    # Claim C1: SLO-Bounded-Roofline-Chunker achieves 0 SLO violations & >10x throughput vs D2
    assert roof.slo_violations == 0
    assert roof.max_itl_ms <= H100_SXM5_70B_SPEC.itl_slo_ms + 1e-9
    assert roof.prefill_throughput_tok_s > d2.prefill_throughput_tok_s * 10.0
    assert roof.mean_ttft_ms < d2.mean_ttft_ms * 0.06

    # Claim C2: Adaptive-Piggyback-Chunk-Scheduler achieves 0 SLO violations with jitter headroom
    # and cuts mean TTFT by >40% vs FIFO roofline chunker via SRPT
    assert srpt.slo_violations == 0
    assert srpt.max_itl_ms <= H100_SXM5_70B_SPEC.itl_slo_ms - H100_SXM5_70B_SPEC.jitter_headroom_ms + 1e-9
    assert srpt.mean_ttft_ms < roof.mean_ttft_ms * 0.60
    assert srpt.prefill_throughput_tok_s > d2.prefill_throughput_tok_s * 10.0

    # Dead-end falsifications
    assert d1.p99_itl_ms > 140.0 and d1.slo_violations >= 10
    assert d2.mean_ttft_ms > 15000.0
    assert d3.slo_violation_rate > 0.50 and d3.p99_itl_ms > 50.0

    print(
        f"[H100-70B ITL_SLO={H100_SXM5_70B_SPEC.itl_slo_ms:.0f}ms] "
        f"Roofline={roof.mean_ttft_ms:.1f}ms TTFT (viol={roof.slo_violations}, p99={roof.p99_itl_ms:.2f}ms) | "
        f"AdaptiveSRPT={srpt.mean_ttft_ms:.1f}ms TTFT (viol={srpt.slo_violations}, p99={srpt.p99_itl_ms:.2f}ms) | "
        f"D1_Unchunked p99={d1.p99_itl_ms:.1f}ms (viol={d1.slo_violations}) | "
        f"D2_C64 TTFT={d2.mean_ttft_ms:.1f}ms | D3_C2048 viol={d3.slo_violation_rate*100:.1f}%"
    )
    print("PASS: chunked-prefill-stall-free-batch verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
