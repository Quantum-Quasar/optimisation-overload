"""Verification script for Lab 3: multi-draft-parallel-verify-batch."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import BatchSpecConfig, allocate_waterfill_k, build_heterogeneous_sessions, run_benchmark


def main() -> int:
    res = run_benchmark(seed=42)
    wf = res["Dynamic-MarginalYield-Waterfill"]
    rag = res["Ragged-HeteroK-RidgePacked-Verify"]
    unif = res["Uniform-MaxK-Padded-Verify"]
    ser = res["Serialized-PerClass-Verify"]
    nospec = res["NoSpec-Autoregressive-Batch"]

    # 1. Exact lossless rejection sampling (TVD == 0 to FP64 precision) for all policies
    for name, m in res.items():
        assert m.tvd_vs_exact_target < 1e-14, f"Non-zero TVD for {name}: {m.tvd_vs_exact_target}"

    # 2. Waterfill stays within Tensor Core ridge budget
    cfg = BatchSpecConfig()
    ks = allocate_waterfill_k(build_heterogeneous_sessions(cfg), cfg)
    assert sum(k + 1 for k in ks) <= cfg.ridge_tokens

    # 3. Novel methods achieve >= 2.0x throughput over NoSpec AR and beat all baselines
    assert wf.throughput_tok_per_s > nospec.throughput_tok_per_s * 2.0
    assert rag.throughput_tok_per_s > nospec.throughput_tok_per_s * 2.0
    assert wf.throughput_tok_per_s > ser.throughput_tok_per_s * 2.4
    assert wf.throughput_tok_per_s > unif.throughput_tok_per_s * 1.12
    assert rag.throughput_tok_per_s > unif.throughput_tok_per_s * 1.10

    # 4. Falsified baselines exhibit their documented failure modes
    assert unif.waste_ratio_pct > 55.0 and wf.waste_ratio_pct < 40.0
    assert ser.throughput_tok_per_s < nospec.throughput_tok_per_s  # Worse than no speculation!

    # 5. Lean 4 proof check if available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: Waterfill={wf.throughput_tok_per_s:.1f} tok/s (waste={wf.waste_ratio_pct:.1f}%) | "
        f"Ragged={rag.throughput_tok_per_s:.1f} tok/s (waste={rag.waste_ratio_pct:.1f}%) | "
        f"Uniform={unif.throughput_tok_per_s:.1f} tok/s (waste={unif.waste_ratio_pct:.1f}%) | "
        f"Serialized={ser.throughput_tok_per_s:.1f} tok/s | NoSpec={nospec.throughput_tok_per_s:.1f} tok/s | "
        f"TVD={wf.tvd_vs_exact_target:.1e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
