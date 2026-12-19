"""Deterministic verification entrypoint for zero3-prefetch-bucket-sizing."""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite, verify_zero3_numerical_parity  # noqa: E402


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

    fwd_err, grad_err = verify_zero3_numerical_parity(seed=42)
    assert fwd_err < 1e-13, f"Forward parity failed: {fwd_err}"
    assert grad_err < 1e-13, f"Backward gradient parity failed: {grad_err}"

    suite = run_benchmark_suite()
    for name, res in suite.items():
        a1 = res["A1_RooflineOptBucket"]
        a2 = res["A2_SlabRingPool"]
        d1 = res["D1_OversizedMonolithic"]
        d2 = res["D2_UnbucketedPerTensor"]
        d3 = res["D3_SyncNoPrefetch"]

        assert a1["oom"] == 0.0 and a2["oom"] == 0.0, f"{name}: A1/A2 should fit in HBM"
        assert a2["frag_pct"] == 0.0, f"{name}: A2 must have 0% fragmentation"
        assert a2["peak_hbm_gb"] < a1["peak_hbm_gb"] < d1["peak_hbm_gb"], f"{name}: HBM ordering failed"
        assert d1["transient_gb"] / a2["transient_gb"] >= 10.0, f"{name}: D1 transient bloat check failed"
        assert d2["step_ms"] / a2["step_ms"] >= 1.40, f"{name}: D2 slowdown check failed"
        assert d3["step_ms"] / a2["step_ms"] >= 1.24, f"{name}: D3 slowdown check failed"

    # D1 must OOM on 70B and 175B
    assert suite["Llama-70B-32xH100"]["D1_OversizedMonolithic"]["oom"] == 1.0
    assert suite["Frontier-175B-64xH100"]["D1_OversizedMonolithic"]["oom"] == 1.0

    # Validate claim.json schema
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "zero3-prefetch-bucket-sizing"

    print(
        f"PASS: zero3-prefetch-bucket-sizing | lean_theorems={thm_count} | "
        f"fwd_err={fwd_err:.2e} | grad_err={grad_err:.2e}"
    )


if __name__ == "__main__":
    main()
