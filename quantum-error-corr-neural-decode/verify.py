"""
Verification entrypoint for `quantum-error-corr-neural-decode/`.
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

    assert res["gnn_parity_err"] < 1e-12, f"GNN parity err: {res['gnn_parity_err']}"

    lut = res["lut_bypass"]
    assert lut["lut_hit_rate"] > 0.85, f"LUT hit rate too low: {lut}"
    assert lut["lut_syndrome_clear_rate"] == 1.0, f"LUT clear rate < 1.0: {lut}"

    win = res["sliding_window"]
    assert win["seam_mismatches"] == 0.0, f"Seam mismatches: {win}"

    gf = res["greedy_fail"]
    assert gf["error_weight"] == 2
    assert gf["optimal_logical_err"] == 0
    assert gf["greedy_logical_err"] == 1

    lat = res["latency"]
    assert lat["windowed_lut_gnn"].meets_sub_us
    assert lat["windowed_lut_gnn"].wcet_latency_ns < 500.0
    assert lat["windowed_lut_gnn"].backlog_ratio_rho < 1.0
    assert not lat["dense_transformer"].meets_sub_us
    assert lat["dense_transformer"].backlog_ratio_rho > 10.0
    assert not lat["global_mwpm"].meets_sub_us

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    lg = lat["windowed_lut_gnn"]
    print(
        f"PASS quantum-error-corr-neural-decode | "
        f"gnn_err={res['gnn_parity_err']:.2e} | lut_hit={lut['lut_hit_rate']*100:.1f}% | "
        f"seam_err=0 | greedy_d5_fail=1 | "
        f"avg={lg.avg_latency_ns:.1f}ns wcet={lg.wcet_latency_ns:.0f}ns (<1000ns, rho={lg.backlog_ratio_rho:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
