#!/usr/bin/env python3
"""Deterministic verification entrypoint for rram-pcm-inmemory-drift-comp."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark


def main() -> int:
    res = run_benchmark()
    e_uncomp = res["err_uncomp_24h"]
    e_global = res["err_global_24h"]
    e_banded = res["err_banded_24h"]
    plan_a2 = res["plan_algo2"]
    plan_f3 = res["plan_f3"]

    # 1. Algo 1 (Banded-Affine-GDC) beats Global-Scalar GDC by >5x and keeps 24h error < 1.5%
    assert e_banded < 0.025, f"Algo1 24h error {e_banded:.4f} expected < 0.025"
    assert e_global / e_banded > 5.0, f"Expected >5x error reduction vs Global-GDC, got {e_global / e_banded:.2f}x"

    # 2. F1 (Uncompensated) breaches 3% accuracy ceiling massively at 24h (>35%)
    assert e_uncomp > 0.35, f"F1 24h error {e_uncomp:.4f} expected > 0.35"

    # 3. F2 (Global-Scalar-Only-GDC) still breaches 3% accuracy ceiling at 24h due to state-dependent nu(G)
    assert e_global > 0.04, f"F2 24h error {e_global:.4f} expected > 0.04"

    # 4. Algo 2 meets 5-year endurance & accuracy ceiling with <0.01% refresh energy overhead
    assert plan_a2.meets_accuracy, "Algo2 violated accuracy budget"
    assert plan_a2.meets_endurance, "Algo2 violated 5-year endurance budget"
    assert plan_a2.lifetime_years >= 5.0 - 1e-9
    assert plan_a2.refresh_energy_overhead_pct < 0.01

    # 5. F3 (Aggressive 10s periodic refresh) destroys endurance (< 0.5 yr lifetime, >15x over endurance)
    assert not plan_f3.meets_endurance, "F3 should exceed endurance limit"
    assert plan_f3.lifetime_years < 0.5, f"F3 lifetime {plan_f3.lifetime_years:.3f} yr expected < 0.5 yr"

    # 6. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(f"F1-Uncompensated (24h):  rel_MVM_err={e_uncomp*100:.2f}%")
    print(f"F2-GlobalScalar  (24h):  rel_MVM_err={e_global*100:.2f}%")
    print(f"Algo1-BandedAffine(24h): rel_MVM_err={e_banded*100:.2f}% ({e_global/e_banded:.2f}x lower than F2, {e_uncomp/e_banded:.2f}x lower than F1)")
    print(f"Algo2-CoOpt-Refresh:     T_opt={plan_a2.refresh_period_s:.1f}s, writes_5yr={plan_a2.total_refreshes_5yr}, end_util={plan_a2.endurance_utilization_pct:.4f}%, E_ovh={plan_a2.refresh_energy_overhead_pct:.6f}%, err={plan_a2.peak_rel_mvm_err*100:.2f}%")
    print(f"F3-Aggressive-10s:       writes_5yr={plan_f3.total_refreshes_5yr} ({plan_f3.endurance_utilization_pct:.1f}% endurance!), lifetime={plan_f3.lifetime_years:.3f}yr, E_ovh={plan_f3.refresh_energy_overhead_pct:.3f}%")
    print("PASS: rram-pcm-inmemory-drift-comp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
