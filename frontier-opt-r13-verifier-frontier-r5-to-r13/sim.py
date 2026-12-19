"""Independent Meta-Verifier & Full-Repository Auditor for Frontier Rounds 5-13 (90 Labs).

Scans `/working_dir/c_2864d5da31771b45/optimisation-overload`:
1. Discovers all `frontier-opt-r5-*` through `frontier-opt-r13-*` labs (9 rounds x 10 labs = 90 labs).
2. For each lab, checks required files (`proofs.lean`, `sim.py`, `verify.py`, `graveyard.md`,
   `README.md`, and `test_*.py`), strips Lean 4 comments (`--` and nested `/- ... -/`) accurately,
   verifies ZERO `sorry`, ZERO custom `axiom`, ZERO `import Mathlib`, counts theorems/lemmas,
   and checks ZERO stray ELF binaries (`\\x7fELF`).
3. Aggregates the full-repository inventory across ALL directories containing `proofs.lean`.
4. Prints a crisp Markdown round-by-round table and writes `audit_report.json`.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
REPORT_PATH = LAB_DIR / "audit_report.json"

REQUIRED_FILES = ("proofs.lean", "sim.py", "verify.py", "graveyard.md", "README.md")


def strip_lean_comments(src: str) -> str:
    """State-machine Lean 4 comment stripper handling `--`, nested `/- ... -/`, and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
            elif ch == '"':
                in_string = False
                i += 1
            else:
                i += 1
        else:
            if ch == '"':
                in_string = True
                out.append(ch)
                i += 1
            elif ch == "/" and nxt == "-":
                block_depth = 1
                i += 2
            elif ch == "-" and nxt == "-":
                # Skip until newline
                while i < n and src[i] != "\n":
                    i += 1
            else:
                out.append(ch)
                i += 1

    return "".join(out)


def audit_lean_file(lean_path: Path) -> Dict[str, Any]:
    """Audit a Lean 4 file for purity (0 sorry, 0 axiom, 0 Mathlib) and count theorems/lemmas."""
    src = lean_path.read_text(encoding="utf-8", errors="replace")
    stripped = strip_lean_comments(src)

    sorries = re.findall(r"\bsorry\b", stripped)
    axioms = re.findall(r"^\s*(?:private\s+|protected\s+)?axiom\b", stripped, flags=re.MULTILINE)
    mathlibs = re.findall(r"^\s*import\s+Mathlib\b", stripped, flags=re.MULTILINE)
    theorems = re.findall(
        r"^\s*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)",
        stripped,
        flags=re.MULTILINE,
    )
    defects = len(sorries) + len(axioms) + len(mathlibs)
    return {
        "theorem_count": len(theorems),
        "sorry_count": len(sorries),
        "axiom_count": len(axioms),
        "mathlib_count": len(mathlibs),
        "purity_defects": defects,
    }


def find_elf_binaries(directory: Path) -> List[str]:
    """Scan a directory recursively for stray ELF binaries (`\\x7fELF`)."""
    elfs: List[str] = []
    for p in directory.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        try:
            with p.open("rb") as f:
                magic = f.read(4)
            if magic == b"\x7fELF":
                elfs.append(str(p.relative_to(directory)))
        except OSError:
            continue
    return elfs


def audit_lab_directory(lab_path: Path) -> Dict[str, Any]:
    missing: List[str] = [f for f in REQUIRED_FILES if not (lab_path / f).exists()]
    test_files = list(lab_path.glob("test_*.py")) + list((lab_path / "tests").glob("test_*.py"))
    if not test_files:
        missing.append("test_*.py")

    lean_path = lab_path / "proofs.lean"
    if lean_path.exists():
        lean_info = audit_lean_file(lean_path)
    else:
        lean_info = {
            "theorem_count": 0,
            "sorry_count": 0,
            "axiom_count": 0,
            "mathlib_count": 0,
            "purity_defects": 0,
        }

    elfs = find_elf_binaries(lab_path)
    passed = (
        len(missing) == 0
        and lean_info["purity_defects"] == 0
        and len(elfs) == 0
        and lean_info["theorem_count"] >= 10
    )
    return {
        "lab": lab_path.name,
        "missing_files": missing,
        "test_files": [str(t.relative_to(lab_path)) for t in sorted(test_files)],
        "elf_binaries": elfs,
        **lean_info,
        "passed": passed,
    }


def run_repository_audit(repo_root: Path = REPO_ROOT, write_report: bool = True) -> Dict[str, Any]:
    rounds_summary: Dict[str, Dict[str, Any]] = {}
    r5_r13_labs: List[Dict[str, Any]] = []

    for r in range(5, 14):
        prefix = f"frontier-opt-r{r}-"
        dirs = sorted(
            p for p in repo_root.iterdir() if p.is_dir() and p.name.startswith(prefix)
        )
        lab_audits = [audit_lab_directory(d) for d in dirs]
        r5_r13_labs.extend(lab_audits)

        rounds_summary[f"R{r}"] = {
            "round": r,
            "lab_count": len(lab_audits),
            "passing_labs": sum(1 for a in lab_audits if a["passed"]),
            "total_theorems": sum(a["theorem_count"] for a in lab_audits),
            "min_theorems": min((a["theorem_count"] for a in lab_audits), default=0),
            "max_theorems": max((a["theorem_count"] for a in lab_audits), default=0),
            "purity_defects": sum(a["purity_defects"] for a in lab_audits),
            "missing_file_count": sum(len(a["missing_files"]) for a in lab_audits),
            "elf_count": sum(len(a["elf_binaries"]) for a in lab_audits),
        }

    r5_r13_totals = {
        "lab_count": len(r5_r13_labs),
        "passing_labs": sum(1 for a in r5_r13_labs if a["passed"]),
        "total_theorems": sum(a["theorem_count"] for a in r5_r13_labs),
        "min_theorems": min((a["theorem_count"] for a in r5_r13_labs), default=0),
        "max_theorems": max((a["theorem_count"] for a in r5_r13_labs), default=0),
        "purity_defects": sum(a["purity_defects"] for a in r5_r13_labs),
        "missing_file_count": sum(len(a["missing_files"]) for a in r5_r13_labs),
        "elf_count": sum(len(a["elf_binaries"]) for a in r5_r13_labs),
    }

    # Full repository inventory across ALL directories containing `proofs.lean`
    all_lean_dirs = sorted(
        p.parent
        for p in repo_root.glob("*/proofs.lean")
        if p.parent.is_dir()
    )
    repo_lean_audits = [audit_lean_file(d / "proofs.lean") for d in all_lean_dirs]
    repo_elfs = find_elf_binaries(repo_root)
    frontier_r1_r13_count = sum(
        1
        for p in repo_root.iterdir()
        if p.is_dir() and re.match(r"^frontier-opt-r([1-9]|1[0-3])-", p.name)
    )

    full_repo_inventory = {
        "total_lean_labs": len(all_lean_dirs),
        "frontier_r1_r13_labs": frontier_r1_r13_count,
        "total_theorems_all_labs": sum(a["theorem_count"] for a in repo_lean_audits),
        "total_purity_defects_all_labs": sum(a["purity_defects"] for a in repo_lean_audits),
        "total_sorry_all_labs": sum(a["sorry_count"] for a in repo_lean_audits),
        "total_axiom_all_labs": sum(a["axiom_count"] for a in repo_lean_audits),
        "total_mathlib_all_labs": sum(a["mathlib_count"] for a in repo_lean_audits),
        "repo_stray_elf_binaries": repo_elfs,
        "repo_stray_elf_count": len(repo_elfs),
    }

    report = {
        "repo_root": str(repo_root),
        "rounds_r5_to_r13": rounds_summary,
        "r5_to_r13_totals": r5_r13_totals,
        "full_repo_inventory": full_repo_inventory,
        "labs_r5_to_r13": r5_r13_labs,
    }

    if write_report:
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def format_markdown_table(report: Dict[str, Any]) -> str:
    lines = [
        "| Scope | Labs | Passing | Theorems | Min/Max | Purity Defects | Missing Files | Stray ELFs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in range(5, 14):
        s = report["rounds_r5_to_r13"][f"R{r}"]
        lines.append(
            f"| Round {r} | {s['lab_count']} | {s['passing_labs']}/{s['lab_count']} | "
            f"{s['total_theorems']} | {s['min_theorems']}/{s['max_theorems']} | "
            f"{s['purity_defects']} | {s['missing_file_count']} | {s['elf_count']} |"
        )
    tot = report["r5_to_r13_totals"]
    lines.append(
        f"| **Rounds 5–13 Total** | **{tot['lab_count']}** | **{tot['passing_labs']}/{tot['lab_count']}** | "
        f"**{tot['total_theorems']}** | **{tot['min_theorems']}/{tot['max_theorems']}** | "
        f"**{tot['purity_defects']}** | **{tot['missing_file_count']}** | **{tot['elf_count']}** |"
    )
    inv = report["full_repo_inventory"]
    lines.append(
        f"| **Full Repo (`proofs.lean`)** | **{inv['total_lean_labs']}** | — | "
        f"**{inv['total_theorems_all_labs']}** | — | "
        f"**{inv['total_purity_defects_all_labs']}** | — | **{inv['repo_stray_elf_count']}** |"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    rep = run_repository_audit(write_report=True)
    print("=== Frontier Rounds 5–13 & Full-Repository Meta-Verification ===")
    print(format_markdown_table(rep))
    failed = [a for a in rep["labs_r5_to_r13"] if not a["passed"]]
    if failed:
        print(f"\n[WARN] {len(failed)} labs with issues:")
        for f in failed:
            print(f"  {f['lab']}: missing={f['missing_files']} defects={f['purity_defects']} thms={f['theorem_count']} elfs={f['elf_binaries']}")
    else:
        print("\nALL 90 ROUND 5–13 LABS PASSED STATIC PURITY, STRUCTURE & HYGIENE AUDIT.")
