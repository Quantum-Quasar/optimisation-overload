"""Deterministic verification entrypoint for `hierarchical-fsdp-hybrid-shard-opt/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import run_benchmark_suite


def main() -> int:
    res = run_benchmark_suite(seed=42)
    c1 = res["c1_exact_hsdp"]
    c2 = res["c2_bucket_hsdp"]
    f1 = res["f1_flat_fsdp"]
    f2_ddp = res["f2_pure_ddp"]
    f2_node = res["f2_node_only"]

    # 1. Exact FP64 gradient-averaging parity (< 1e-13)
    assert res["rel_l2_grad"] < 1e-13, f"FP64 parity failed: {res['rel_l2_grad']}"

    # 2. Exact rack-aligned optimizer finds S*=64 (R*=16)
    assert res["s_opt_c1"] == 64
    assert res["s_opt_c2"] == 64
    assert c1["feasible"] == 1.0
    assert c2["feasible"] == 1.0

    # 3. F2 baselines OOM on 80 GB HBM (56 GB avail)
    assert f2_ddp["feasible"] == 0.0
    assert f2_node["feasible"] == 0.0

    # 4. Massive WAN reduction and speedup vs F1 Flat-FSDP
    wan_reduction = f1["wan_gb_per_gpu"] / c1["wan_gb_per_gpu"]
    speedup_c1_f1 = f1["step_ms"] / c1["step_ms"]
    speedup_c2_f1 = f1["step_ms"] / c2["step_ms"]
    assert wan_reduction > 100.0, f"Expected >100x WAN reduction, got {wan_reduction:.2f}x"
    assert speedup_c1_f1 > 6.4
    assert speedup_c2_f1 > 6.8
    assert c2["exposed_comm_ms"] < c1["exposed_comm_ms"] / 15.0

    # 5. Lean 4 verification
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run(
            [lean_bin, str(ROOT / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}"

    print("PASS: hierarchical-fsdp-hybrid-shard-opt")
    print(f"  C1 Exact-HSDP (S*=64):   {c1['step_ms']:.2f} ms (WAN={c1['wan_gb_per_gpu']:.2f} GB, {wan_reduction:.1f}x WAN cut, {speedup_c1_f1:.2f}x vs F1)")
    print(f"  C2 Bucket-HSDP (S*=64):  {c2['step_ms']:.2f} ms (exposed={c2['exposed_comm_ms']:.2f} ms vs {c1['exposed_comm_ms']:.2f} ms, {speedup_c2_f1:.2f}x vs F1)")
    print(f"  F1 Flat-FSDP (S=1024):   {f1['step_ms']:.2f} ms (WAN={f1['wan_gb_per_gpu']:.2f} GB)")
    print(f"  F2 Pure-DDP/NodeOnly:    OOM ({f2_ddp['state_gb']:.1f} GB / {f2_node['state_gb']:.1f} GB > {f2_ddp['avail_gb']:.1f} GB avail)")
    print(f"  FP64 Gradient Parity:    relL2={res['rel_l2_grad']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
