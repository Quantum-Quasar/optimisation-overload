"""Full verification suite for frontier-opt-r7-simhash-lsh-asymmetric-mips.

Checks:
  1. Pure Lean 4 (`Init` only) compilation of proofs.lean (>=10 theorems, 0 sorry, 0 axioms, 0 Mathlib)
  2. Exact ALSH inner-product preservation (<1e-13), norm-equalization telescoping identity (<1e-13),
     and >100x key norm CV collapse
  3. Sign-ALSH Multi-Table SimHash achieves >95% Recall@10 scanning <10% of keys, while Naive Cosine LSH fails
  4. Pytest suite execution
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_mips_benchmark

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean() -> int:
    lean_path = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_path.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code, "Mathlib import forbidden"
    assert re.search(r"\bsorry\b", code) is None, "sorry forbidden"
    assert re.search(r"\baxiom\b", code) is None, "custom axiom forbidden"
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, got {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = verify_lean()
    print(f"[PASS] Lean 4 pure Init verification ({n_theorems} theorems, 0 sorry, 0 axioms)")

    res = run_mips_benchmark(n_keys=8192, d=64, n_queries=40, top_k=10, seed=42)
    ids = res["identities"]
    assert ids["ip_preservation_max_err"] < 1e-13
    assert ids["norm_formula_max_err"] < 1e-13
    assert ids["raw_norm_cv"] / ids["alsh_norm_cv"] > 100.0
    print(
        f"[PASS] ALSH Identities: <P(k),Q(q)> err={ids['ip_preservation_max_err']:.2e}, "
        f"||P(k)||^2 err={ids['norm_formula_max_err']:.2e}, "
        f"Norm CV {ids['raw_norm_cv']:.3f} -> {ids['alsh_norm_cv']:.4f} "
        f"({ids['raw_norm_cv']/ids['alsh_norm_cv']:.0f}x collapse)"
    )

    cos = res["cosine_row"]
    r_mid = res["alsh_rows"][1]  # b=9, L=24
    r_hi = res["alsh_rows"][2]   # b=10, L=48
    assert cos.recall_at_10 < 0.15
    assert r_mid.recall_at_10 > 0.95 and r_mid.scan_fraction_pct < 10.0
    assert r_hi.recall_at_10 >= 0.99 and r_hi.scan_fraction_pct < 6.0
    print(
        f"[PASS] MIPS Retrieval (N=8192, d=64): "
        f"Sign-ALSH(b=9,L=24) Recall@10={r_mid.recall_at_10*100:.2f}% @ {r_mid.scan_fraction_pct:.2f}% scanned ({r_mid.scan_reduction_x:.1f}x) | "
        f"Sign-ALSH(b=10,L=48) Recall@10={r_hi.recall_at_10*100:.2f}% @ {r_hi.scan_fraction_pct:.2f}% scanned ({r_hi.scan_reduction_x:.1f}x) | "
        f"Naive Cosine LSH={cos.recall_at_10*100:.2f}%"
    )

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_alsh_mips.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pytest_proc.returncode == 0, f"pytest failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}"
    print(f"[PASS] Pytest: {pytest_proc.stdout.strip()}")

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
