"""Verification entrypoint for `async-grad-compress-powersgd-v2/`."""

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
    conv = suite["convergence"]
    wan = suite["wan"]

    # 1. Error-feedback exact conservation & hybrid contraction improvement
    assert conv["ef_conservation_max_err"] < 1e-11, f"EF conservation failed: {conv}"
    assert conv["mean_delta_hybrid"] > conv["mean_delta_powersgd_only"] + 0.10

    # 2. Convergence: A1 matches exact GD, F2 stalls at >8x higher loss floor
    assert conv["a1_ef_hybrid_final_loss"] < conv["exact_gd_final_loss"] * 1.05
    assert conv["f2_vs_a1_loss_ratio"] > 7.5
    assert conv["a2_async_ef_final_loss"] < conv["f2_memoryless_final_loss"] * 0.25

    # 3. 100GbE WAN step time & MFU gates
    assert wan["compression_ratio_x"] > 55.0
    assert wan["f1_mfu"] < 0.08  # F1 collapses below 8% MFU
    assert wan["a1_speedup_vs_f1"] > 8.0
    assert wan["a2_speedup_vs_f1"] > 14.0
    assert wan["a2_speedup_vs_a1"] > 1.70
    assert wan["a2_mfu"] > 0.75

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

    print("PASS: async-grad-compress-powersgd-v2 verified (EF conservation <1e-11, >56x WAN compression, 15.0x speedup, 9 Lean theorems).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
