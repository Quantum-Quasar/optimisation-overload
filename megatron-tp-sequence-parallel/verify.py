"""Deterministic verification entrypoint for megatron-tp-sequence-parallel."""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import BENCHMARK_CONFIGS, run_benchmark_suite, verify_tp_sp_numerical_parity  # noqa: E402


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    text = lean_file.read_text(encoding="utf-8")
    assert "sorry" not in text, "Found sorry in proofs.lean"
    assert "axiom " not in text, "Found custom axiom in proofs.lean"
    assert "import Mathlib" not in text, "Mathlib import forbidden"
    thm_count = sum(1 for line in text.splitlines() if line.strip().startswith("theorem "))
    assert thm_count >= 8, f"Expected >= 8 theorems, found {thm_count}"
    res = subprocess.run(["/usr/bin/lean", str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean failed: {res.stdout}\n{res.stderr}"
    return thm_count


def main() -> None:
    thm_count = verify_lean_proofs()

    fwd_err, grad_err = verify_tp_sp_numerical_parity(seed=42, tp_size=4)
    assert fwd_err < 1e-13, f"Forward parity failed: {fwd_err}"
    assert grad_err < 1e-13, f"Backward gradient parity failed: {grad_err}"

    suite = run_benchmark_suite()
    for cfg in BENCHMARK_CONFIGS:
        res = suite[cfg.name]
        a1 = res["A1_MegatronSPSharded"]
        a2 = res["A2_AsyncChunkedRS"]
        d1 = res["D1_StandardTPReplicated"]
        d2 = res["D2_BlockingSPNoOverlap"]
        d3 = res["D3_FullRecomputeOnly"]

        # Exact T-times non-TP activation reduction
        non_tp_ratio = d1["non_tp_act_gb"] / a2["non_tp_act_gb"]
        assert abs(non_tp_ratio - cfg.tp_size) < 0.02, f"{cfg.name}: non-TP ratio {non_tp_ratio} != {cfg.tp_size}"
        assert d1["total_act_gb"] / a2["total_act_gb"] >= 1.85, f"{cfg.name}: total act reduction check failed"
        assert a2["comm_vol_ratio"] == 1.0 and a2["flop_multiplier"] == 1.0
        assert a2["step_ms"] < a1["step_ms"] < d2["step_ms"]
        assert d2["exposed_comm_ms"] / a2["exposed_comm_ms"] >= 3.80, f"{cfg.name}: RS overlap hiding check failed"
        assert d3["step_ms"] / a2["step_ms"] >= 1.50, f"{cfg.name}: D3 recompute slowdown check failed"

    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "megatron-tp-sequence-parallel"

    print(
        f"PASS: megatron-tp-sequence-parallel | lean_theorems={thm_count} | "
        f"fwd_err={fwd_err:.2e} | grad_err={grad_err:.2e}"
    )


if __name__ == "__main__":
    main()
