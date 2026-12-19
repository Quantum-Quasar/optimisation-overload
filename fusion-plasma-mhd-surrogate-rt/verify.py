"""
Verification entrypoint for `fusion-plasma-mhd-surrogate-rt/`.
Deterministic, zero fragile wall-clock assertions, exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks  # noqa: E402


def main() -> int:
    res = run_all_benchmarks(seed=42)

    # 1. Exact FP64 recurrent parity & bounded INT8 quantization error (< 1.5%)
    assert res["fp64_cmd_err"] < 1e-12, f"FP64 cmd err: {res['fp64_cmd_err']}"
    assert res["fp64_prob_err"] < 1e-12, f"FP64 prob err: {res['fp64_prob_err']}"
    assert res["int8_rel_err"] < 0.015, f"INT8 rel err too high: {res['int8_rel_err']}"

    # 2. Hard WCET certificates (< 1000 us for StaticDAG-INT8; > 1000 us for FEM & Transformer)
    wcets = res["wcets"]
    assert wcets["static_dag_int8"].meets_hard_deadline
    assert wcets["static_dag_int8"].total_wcet_us < 200.0
    assert not wcets["fem_grad_shafranov"].meets_hard_deadline
    assert not wcets["dynamic_transformer"].meets_hard_deadline

    # 3. CBF safety invariance vs unconstrained NN falsification
    cbf = res["cbf_closed_loop"]
    raw = res["raw_closed_loop"]
    assert cbf["wall_breaches"] == 0.0, f"CBF wall breaches: {cbf}"
    assert cbf["coil_violations"] == 0.0, f"CBF coil violations: {cbf}"
    assert raw["wall_breaches"] > 0.0, f"Expected raw NN wall breaches > 0, got {raw}"

    # 4. Disruption early warning recall & lead time
    ew = res["disruption_ew"]
    assert ew["recall"] == 1.0, f"Missed disruptions: {ew}"
    assert ew["min_lead_time_ms"] >= 10.0, f"Insufficient lead time: {ew}"

    # 5. Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        f"PASS fusion-plasma-mhd-surrogate-rt | "
        f"fp64_err={res['fp64_cmd_err']:.2e} | int8_err={res['int8_rel_err']*100:.2f}% | "
        f"WCET={wcets['static_dag_int8'].total_wcet_us:.1f}us (<1000us) | "
        f"CBF_breaches=0 vs raw={int(raw['wall_breaches'])} | "
        f"recall={ew['recall']*100:.0f}% min_lead={ew['min_lead_time_ms']:.0f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
