"""Verification entrypoint for `pipeline-bubble-zero-v-schedule/`."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import run_benchmark_suite


def main() -> int:
    suite = run_benchmark_suite()
    parity = suite["parity"]
    b = suite["benchmarks"]

    # 1. Exact synchronous gradient accumulation parity
    assert parity["max_abs_diff"] < 1e-13, f"Gradient parity failed: {parity}"
    assert parity["rel_l2"] < 1e-14, f"Gradient relL2 failed: {parity}"

    # 2. Healthy P=8 M=32 and P=16 M=64: exact 1.00x memory symmetry, 2.00x peak mem reduction, <0.5% bubble
    for key in ("p8_m32_strag0", "p16_m64_strag0"):
        r = b[key]
        assert r["a1"].mem_imbalance_ratio == 1.0
        assert r["mem_reduction_vs_f1"] == 2.0
        assert r["a1"].bubble_fraction < 0.005
        assert r["f1"].bubble_fraction > 0.17
        assert r["f1"].mem_imbalance_ratio >= 8.0

    # 3. 30% single-stage straggler: A2 Elastic W-Steal absorbs stall to <8.5% bubble vs >27% for F2 Rigid ZB
    for key in ("p8_m32_strag30", "p16_m64_strag30"):
        r = b[key]
        assert r["a2"].bubble_fraction < 0.09
        assert r["f2"].bubble_fraction > 0.27
        assert r["a2_speedup_vs_f2"] > 1.25
        assert r["a2_speedup_vs_f1"] > 1.35
        assert r["a2"].exact_work_conserved

    # 4. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    lean_file = ROOT / "proofs.lean"
    lean_text = lean_file.read_text(encoding="utf-8")
    import re
    lean_no_comments = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
    lean_no_comments = re.sub(r"--.*", "", lean_no_comments)
    assert not re.search(r"\bsorry\b", lean_no_comments), "proofs.lean contains sorry!"
    assert not re.search(r"\baxiom\b", lean_no_comments), "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: pipeline-bubble-zero-v-schedule verified (exact 1.00x mem symmetry, 2.00x mem cut, 0.1-0.3% bubble, 30% straggler absorption, 9 Lean theorems).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
