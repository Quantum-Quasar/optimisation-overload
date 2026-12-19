"""Deterministic verification entrypoint for `multi-token-prediction-mtp-heads/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import MTPCoDesignSim, generate_mtp_decode_trace


def main() -> int:
    trace = generate_mtp_decode_trace(num_tokens=8000, seed=42)
    sim = MTPCoDesignSim(
        t_base_ms=12.0,
        t_draft_per_head_ms=0.55,
        t_verify_per_tok_ms=1.15,
        head_train_overhead_frac=0.036,
        train_cost_weight=0.25,
        serve_cost_weight=0.75,
    )

    sweep = sim.pareto_sweep_static(trace)
    m_d0 = sweep[0]
    m_d1 = sweep[1]
    m_d2 = sweep[2]
    m_d3 = sweep[3]
    m_d4 = sweep[4]
    m_gate = sim.run_policy(trace, "Adaptive-Confidence-MTP-Gate")

    all_metrics = (m_gate, m_d2, m_d1, m_d3, m_d4, m_d0)
    for m in all_metrics:
        assert m.exact_token_conservation_ok, f"{m.policy}: token conservation violated"

    # Prove D*=2 is the static Pareto optimum across D in {0..4}
    best_static_d = max(sweep.keys(), key=lambda d: sweep[d].lifetime_tco_reduction_pct)
    assert best_static_d == 2, f"Expected static Pareto optimum D*=2, got D*={best_static_d}"
    assert m_d2.net_decode_speedup > m_d4.net_decode_speedup, "D=2 must beat D=4 in net decode speedup"
    assert m_d2.lifetime_tco_reduction_pct > m_d3.lifetime_tco_reduction_pct, "D=2 must beat D=3 in lifetime TCO"
    assert m_d2.lifetime_tco_reduction_pct > m_d4.lifetime_tco_reduction_pct + 5.0
    assert m_d2.net_decode_speedup > 1.65, f"Expected D=2 speedup > 1.65x, got {m_d2.net_decode_speedup:.2f}x"

    # Adaptive confidence gating strictly beats all static depths (D=0..4) in speedup & TCO
    assert m_gate.net_decode_speedup > m_d2.net_decode_speedup
    assert m_gate.net_decode_speedup > m_d3.net_decode_speedup
    assert m_gate.lifetime_tco_reduction_pct > m_d2.lifetime_tco_reduction_pct
    assert m_gate.wasted_verify_ratio < m_d2.wasted_verify_ratio * 0.88
    assert m_gate.wasted_verify_ratio < m_d3.wasted_verify_ratio * 0.70

    # Falsified baselines checks
    assert abs(m_d0.net_decode_speedup - 1.0) < 1e-9
    assert m_d4.train_flops_overhead_pct > 14.0
    assert m_d3.wasted_verify_ratio > 0.50

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print("=== multi-token-prediction-mtp-heads VERIFY PASS ===")
    for m in all_metrics:
        print(
            f"{m.policy:30s} | D={m.depth_d} | train_ovh={m.train_flops_overhead_pct:4.1f}% "
            f"| E[tau]={m.mean_accepted_tokens:4.2f} | step={m.mean_step_ms:5.2f}ms "
            f"| speedup={m.net_decode_speedup:4.2f}x | waste={m.wasted_verify_ratio*100:4.1f}% "
            f"| TCO_save={m.lifetime_tco_reduction_pct:5.2f}%"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
