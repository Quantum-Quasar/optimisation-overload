"""Deterministic verification entrypoint for adamw-8bit-blockwise-state-opt."""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_adamw_benchmark, verify_outlier_isolation_metric  # noqa: E402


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

    bw_err, gl_err = verify_outlier_isolation_metric(seed=42, block_size=256)
    assert gl_err / bw_err >= 30.0, f"Expected >=30x outlier isolation gain, got {gl_err/bw_err}"

    res = run_adamw_benchmark(seed=42)
    a1 = res["A1_BlockwiseDynamic8Bit"]
    a2 = res["A2_StochasticFloorBlockwise8Bit"]
    d1 = res["D1_GlobalPerTensorInt8"]
    d2 = res["D2_UnscaledFixedFP8"]
    d3 = res["D3_FP32Uncompressed"]

    assert not a1.diverged and not a2.diverged
    assert d1.diverged and d2.diverged
    assert a2.compression_vs_fp32 >= 3.93
    assert a2.mean_update_drift < 1e-3
    assert a2.final_loss < 1e-3
    assert a2.mean_update_drift < a1.mean_update_drift < d1.mean_update_drift
    assert d3.hbm_70b_gb / a2.hbm_70b_gb >= 3.93

    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "adamw-8bit-blockwise-state-opt"

    print(
        f"PASS: adamw-8bit-blockwise-state-opt | lean_theorems={thm_count} | "
        f"A2_loss={a2.final_loss:.6f} (FP32={d3.final_loss:.6f}) | "
        f"A2_drift={a2.mean_update_drift:.6f} | compression={a2.compression_vs_fp32:.2f}x"
    )


if __name__ == "__main__":
    main()
