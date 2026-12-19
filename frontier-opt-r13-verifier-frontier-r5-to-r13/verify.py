"""Standalone verification suite for the Round 5-13 Meta-Verifier & Full-Repository Auditor."""

from pathlib import Path
import subprocess
import sys

import sim

ROOT = Path(__file__).resolve().parent
PROOFS_FILE = ROOT / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def verify_own_lean_proofs() -> int:
    assert PROOFS_FILE.exists(), f"Missing {PROOFS_FILE}"
    info = sim.audit_lean_file(PROOFS_FILE)
    assert info["purity_defects"] == 0, f"Purity defects in own proofs.lean: {info}"
    assert info["theorem_count"] >= 14, f"Expected >= 14 theorems, found {info['theorem_count']}"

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

    print(
        f"[PASS] Own proofs.lean compiled cleanly ({info['theorem_count']} theorems, "
        "0 sorry, 0 axiom, 0 Mathlib)"
    )
    return int(info["theorem_count"])


def verify_r5_to_r13_and_repo() -> None:
    report = sim.run_repository_audit(write_report=True)
    assert sim.REPORT_PATH.exists(), "audit_report.json was not written"

    for r in range(5, 14):
        s = report["rounds_r5_to_r13"][f"R{r}"]
        assert s["lab_count"] == 10, f"Round {r}: expected 10 labs, got {s['lab_count']}"
        assert s["passing_labs"] == 10, f"Round {r}: only {s['passing_labs']}/10 passing"
        assert s["min_theorems"] >= 10, f"Round {r}: min theorems {s['min_theorems']} < 10"
        assert s["purity_defects"] == 0, f"Round {r}: purity defects = {s['purity_defects']}"
        assert s["missing_file_count"] == 0, f"Round {r}: missing files = {s['missing_file_count']}"
        assert s["elf_count"] == 0, f"Round {r}: stray ELFs = {s['elf_count']}"

    tot = report["r5_to_r13_totals"]
    assert tot["lab_count"] == 90
    assert tot["passing_labs"] == 90
    assert tot["purity_defects"] == 0
    assert tot["missing_file_count"] == 0
    assert tot["elf_count"] == 0

    inv = report["full_repo_inventory"]
    assert inv["frontier_r1_r13_labs"] == 130, f"Expected 130 R1-R13 labs, got {inv['frontier_r1_r13_labs']}"
    assert inv["total_purity_defects_all_labs"] == 0
    assert inv["repo_stray_elf_count"] == 0

    print(sim.format_markdown_table(report))
    print(
        f"[PASS] Verified 90/90 Round 5-13 labs ({tot['total_theorems']} theorems) & "
        f"{inv['total_lean_labs']} full-repo Lean labs ({inv['total_theorems_all_labs']} theorems, "
        "0 defects, 0 ELFs)"
    )


def main() -> int:
    verify_own_lean_proofs()
    verify_r5_to_r13_and_repo()
    print("ALL META-VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
