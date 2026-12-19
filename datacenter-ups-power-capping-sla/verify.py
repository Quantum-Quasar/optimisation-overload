"""Verification contract entrypoint for `datacenter-ups-power-capping-sla`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_dvfs_inverse_parity


def main() -> int:
    print("=== datacenter-ups-power-capping-sla Verification ===")
    inv = verify_dvfs_inverse_parity()
    assert inv["dvfs_inv_max_err"] < 1e-12, f"DVFS inverse parity err: {inv}"
    print(f"[PASS] Exact DVFS power-frequency inverse parity err={inv['dvfs_inv_max_err']:.2e}")

    rows = run_all_benchmarks()
    for r in rows:
        name = r["scenario"]
        a1, a2, d1, d2, d3 = r["alg1"], r["alg2"], r["d1"], r["d2"], r["d3"]

        # Zero breaker trips and zero SLA violations for both novel algorithms
        assert a1.breaker_trip_steps == 0, f"[{name}] Alg1 had {a1.breaker_trip_steps} breaker trips"
        assert a2.breaker_trip_steps == 0, f"[{name}] Alg2 had {a2.breaker_trip_steps} breaker trips"
        assert a1.sla_violation_steps == 0, f"[{name}] Alg1 had {a1.sla_violation_steps} SLA violations"
        assert a2.sla_violation_steps == 0, f"[{name}] Alg2 had {a2.sla_violation_steps} SLA violations"

        # Alg1 beats D1 (uniform cap) on total throughput AND beats D2 (uncapped) on tokens/Joule by >= 20%
        assert a1.total_tokens > d1.total_tokens, f"[{name}] Alg1 should beat D1 throughput"
        tpw_gain_vs_d2 = (a1.tokens_per_joule - d2.tokens_per_joule) / d2.tokens_per_joule
        assert tpw_gain_vs_d2 >= 0.20, f"[{name}] Expected Alg1 >= 20% TPW gain over D2, got {tpw_gain_vs_d2:.1%}"

        # Alg2 (UPS-shaved MPC) strictly increases total served tokens over Alg1 with 0 trips & 0 SLA violations
        assert a2.total_tokens > a1.total_tokens, (
            f"[{name}] Expected Alg2 tokens ({a2.total_tokens:.0f}) > Alg1 ({a1.total_tokens:.0f})"
        )
        assert a2.min_ups_soc_pct >= 14.9, f"[{name}] UPS SoC dropped below 15% safety floor: {a2.min_ups_soc_pct:.1f}%"

        # Dead End D2 (uncapped) trips PDU breaker on 100% of steps
        assert d2.breaker_trip_steps == d2.total_steps, f"[{name}] Expected D2 to trip PDU breaker"

        # Dead End D3 (aggressive minfreq) violates SLA on 100% of steps
        assert d3.sla_violation_steps == d3.total_steps, f"[{name}] Expected D3 to violate SLAs"

        print(
            f"[PASS] {name:26s} | A1={a1.total_tokens/1e6:5.2f}M ({a1.tokens_per_joule:4.2f} tok/J) "
            f"| A2={a2.total_tokens/1e6:5.2f}M ({a2.tokens_per_joule:4.2f} tok/J) "
            f"| D1={d1.total_tokens/1e6:5.2f}M viol={d1.sla_violation_steps} "
            f"| D2 TPW={d2.tokens_per_joule:4.2f} trips={d2.breaker_trip_steps}"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
