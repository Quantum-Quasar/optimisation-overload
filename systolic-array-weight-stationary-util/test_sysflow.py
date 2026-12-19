"""Pytest suite for systolic-array-weight-stationary-util."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    POLICIES,
    TOTAL_MACS_PER_CYCLE,
    run_batch_sweep,
    run_moe_grouped_gemm_benchmark,
    simulate_policy,
)


@pytest.mark.parametrize("policy", POLICIES)
def test_exact_silicon_mac_conservation(policy: str) -> None:
    r = simulate_policy(policy, m=16)
    assert r.num_subarrays * r.array_dim * r.array_dim == TOTAL_MACS_PER_CYCLE
    assert r.ramp_cycles == 2 * r.array_dim - 1


def test_fixed_256_ws_tall_skinny_underutilization() -> None:
    r1 = simulate_policy("fixed_256_ws", m=1)
    r16 = simulate_policy("fixed_256_ws", m=16)
    assert r1.utilization_pct < 0.5
    assert r16.utilization_pct < 6.5
    assert r1.total_cycles == r16.total_cycles  # Both pinned at S=256 weight-preload floor


def test_sysflow_dynamic_dataflow_switching() -> None:
    # Tall-skinny B <= 32 selects OS-Fold; B >= 64 switches to WS
    assert simulate_policy("sysflow_array_util", m=16).dataflow_used == "OS-Fold4x"
    assert simulate_policy("sysflow_array_util", m=32).dataflow_used == "OS-Fold2x"
    assert simulate_policy("sysflow_array_util", m=64).dataflow_used == "WS"
    assert simulate_policy("sysflow_array_util", m=144).dataflow_used == "WS"


def test_sysflow_universal_dominance_across_batch_sweep() -> None:
    sweep = run_batch_sweep()
    for b, row in sweep.items():
        sf = row["sysflow_array_util"]
        for p, cand in row.items():
            assert sf.total_cycles <= cand.total_cycles, f"B={b}, failed vs {p}"


def test_os_quantization_cliff_at_b144() -> None:
    o128 = simulate_policy("fixed_128_os", m=144)
    sf = simulate_policy("sysflow_array_util", m=144)
    assert o128.utilization_pct < 56.0
    assert sf.utilization_pct > 99.0
    assert o128.total_cycles / sf.total_cycles > 1.80


def test_over_partitioned_16x16_noc_tax_graveyard() -> None:
    op16 = simulate_policy("over_partitioned_16_ws", m=64)
    sf = simulate_policy("sysflow_array_util", m=64)
    assert op16.total_cycles > sf.total_cycles * 2.0


def test_moe_grouped_gemm_speedup() -> None:
    moe = run_moe_grouped_gemm_benchmark()
    sf_cyc, sf_util = moe["sysflow_array_util"]
    w256_cyc, w256_util = moe["fixed_256_ws"]
    o128_cyc, _ = moe["fixed_128_os"]
    assert sf_util > 65.0
    assert w256_util < 8.0
    assert w256_cyc / sf_cyc > 9.0
    assert o128_cyc / sf_cyc > 4.5


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = Path("/home/spark/.elan/bin/lean")
    lean_cmd = str(lean_bin) if lean_bin.exists() else shutil.which("lean")
    assert lean_cmd is not None
    proofs_path = LAB_DIR / "proofs.lean"
    raw = proofs_path.read_text()
    txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    txt = re.sub(r"--.*", "", txt)
    assert not re.search(r"\bsorry\b", txt)
    assert not re.search(r"\bimport\s+Mathlib\b", txt)
    assert not re.search(r"\baxiom\b", txt)
    assert len(re.findall(r"\btheorem\s+", txt)) >= 8
    proc = subprocess.run([lean_cmd, str(proofs_path)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr + proc.stdout
