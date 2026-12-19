"""Deterministic verification script for `model-extraction-query-rate-guard/`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simulator import run_full_benchmark


def main() -> int:
    res = run_full_benchmark(seed=20261218)

    # C1: Algo 1 achieves 32x capacity reduction, 0.00% benign top-1 loss, strong extraction drop
    assert res.algo1_query_amplification_x == 32.0
    assert res.algo1_benign_top1_acc_loss_pct == 0.0
    assert res.undefended_attacker_fidelity >= 0.85
    assert res.algo1_attacker_fidelity <= res.undefended_attacker_fidelity - 0.15, (
        f"Algo 1 fidelity {res.algo1_attacker_fidelity} too close to undef {res.undefended_attacker_fidelity}"
    )

    # C2: Algo 2 achieves 0.0000 benign KL, 0.00% benign top-1 loss, fast OOD trigger, strong fidelity drop
    assert res.algo2_benign_kl_nats < 1e-12, f"Expected benign KL ~ 0, got {res.algo2_benign_kl_nats}"
    assert res.algo2_benign_top1_acc_loss_pct == 0.0
    assert 1 <= res.algo2_ood_trigger_query <= 15, f"Slow OOD trigger: {res.algo2_ood_trigger_query}"
    assert res.algo2_attacker_fidelity <= res.undefended_attacker_fidelity - 0.15

    # F1: Isotropic Gaussian noise fails at both small sigma (averaging) and large sigma (utility collapse)
    assert res.f1_small_noise_avg_m16_fidelity >= 0.85, (
        f"Expected F1 small-noise M=16 fidelity >= 0.85, got {res.f1_small_noise_avg_m16_fidelity}"
    )
    assert res.f1_large_noise_benign_acc_loss_pct >= 20.0, (
        f"Expected F1 large-noise benign loss >= 20%, got {res.f1_large_noise_benign_acc_loss_pct}"
    )

    # F2: Static QPS cap only bypassed 10x by Sybils with high fidelity
    assert res.f2_sybil_s10_rate_bypass_x == 10.0
    assert res.f2_sybil_attacker_fidelity >= 0.85

    # Machine-checked Lean 4 verification
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    if lean_bin:
        lean_file = os.path.join(HERE, "proofs.lean")
        proc = subprocess.run([lean_bin, lean_file], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        json.dumps(
            {
                "status": "PASS",
                "raw_capacity_bits_per_query": res.raw_capacity_bits_per_query,
                "algo1_capacity_bits_per_query": res.algo1_capacity_bits_per_query,
                "algo1_query_amplification_x": res.algo1_query_amplification_x,
                "algo1_benign_top1_acc_loss_pct": res.algo1_benign_top1_acc_loss_pct,
                "undefended_attacker_fidelity": round(res.undefended_attacker_fidelity, 4),
                "algo1_attacker_fidelity": round(res.algo1_attacker_fidelity, 4),
                "algo2_benign_kl_nats": res.algo2_benign_kl_nats,
                "algo2_benign_top1_acc_loss_pct": res.algo2_benign_top1_acc_loss_pct,
                "algo2_ood_trigger_query": res.algo2_ood_trigger_query,
                "algo2_attacker_fidelity": round(res.algo2_attacker_fidelity, 4),
                "f1_small_noise_avg_m16_fidelity": round(res.f1_small_noise_avg_m16_fidelity, 4),
                "f1_large_noise_benign_acc_loss_pct": round(res.f1_large_noise_benign_acc_loss_pct, 2),
                "f2_sybil_s10_rate_bypass_x": res.f2_sybil_s10_rate_bypass_x,
                "f2_sybil_attacker_fidelity": round(res.f2_sybil_attacker_fidelity, 4),
                "lean4_verified": bool(lean_bin),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
