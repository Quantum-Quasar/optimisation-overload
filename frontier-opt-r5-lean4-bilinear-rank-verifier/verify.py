"""Standalone verification suite for the Lean 4 Bilinear Tensor Rank Certificate Checker."""

from pathlib import Path
import re
import subprocess
import sys

import sim

ROOT = Path(__file__).resolve().parent
PROOFS_FILE = ROOT / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def verify_lean_proofs() -> int:
    assert PROOFS_FILE.exists(), f"Missing {PROOFS_FILE}"
    src = PROOFS_FILE.read_text(encoding="utf-8")

    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--.*", "", stripped)

    assert not re.search(r"\bimport\s+Mathlib\b", stripped), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", stripped), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", stripped, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")

    print(f"[PASS] Lean 4 pure Init verification ({len(theorems)} theorems, 0 sorry, 0 axiom, 0 Mathlib)")
    return len(theorems)


def verify_certificates_and_diagnostics() -> None:
    data = sim.run_all_certificates()
    certs = {c["name"]: c for c in data["certificates"]}
    assert len(certs) == 6, f"Expected 6 certificates, got {len(certs)}"

    expected = {
        "gauss_3m_complex": (3, 4, 5),
        "karatsuba_deg1": (3, 4, 4),
        "strassen_2x2": (7, 8, 18),
        "winograd_2x2": (7, 8, 15),
        "strassen_4x4_kron": (49, 64, 198),
        "winograd_4x4_kron": (49, 64, 165),
    }
    for name, (exp_rank, exp_naive, exp_adds) in expected.items():
        c = certs[name]
        assert c["rank"] == exp_rank, f"{name}: rank {c['rank']} != {exp_rank}"
        assert c["naive_muls"] == exp_naive, f"{name}: naive {c['naive_muls']} != {exp_naive}"
        assert c["dag_adds"] == exp_adds, f"{name}: adds {c['dag_adds']} != {exp_adds}"
        assert c["brent_exact"] is True and c["brent_mismatches"] == 0, f"{name}: Brent failed"
        assert c["redundant_terms"] == 0, f"{name}: unexpected redundant terms"
        assert c["random_int64_max_err"] == 0, f"{name}: int64 error {c['random_int64_max_err']}"
        assert c["random_fp64_max_err"] < 1e-13, f"{name}: fp64 error {c['random_fp64_max_err']}"
        print(
            f"[PASS] {name:<20} rank={c['rank']:>2}/{c['naive_muls']:<2} "
            f"cut={c['mul_reduction_pct']:5.2f}% adds={c['dag_adds']:>3} "
            f"int_err=0 fp64_err={c['random_fp64_max_err']:.2e}"
        )

    diag = data["diagnostics"]
    assert diag["rank6_truncation_brent_exact"] is False
    assert diag["rank6_truncation_mismatches"] == 4
    assert diag["rank9_redundant_brent_exact"] is True
    assert diag["rank9_redundant_terms_detected"] == 2
    assert diag["winograd_fp32_illcond_abs_err"] > diag["naive_fp32_illcond_abs_err"]
    print(
        "[PASS] Graveyard diagnostics verified "
        f"(rank6_mismatches={diag['rank6_truncation_mismatches']}, "
        f"rank9_redundant={diag['rank9_redundant_terms_detected']}, "
        f"winograd_fp32_err={diag['winograd_fp32_illcond_abs_err']:.1f} > "
        f"naive_fp32_err={diag['naive_fp32_illcond_abs_err']:.1f})"
    )


def main() -> int:
    verify_lean_proofs()
    verify_certificates_and_diagnostics()
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
