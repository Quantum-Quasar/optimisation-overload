#!/usr/bin/env python3
"""Independent Frontier Algorithmic Optimization Meta-Verifier (`frontier-opt-r4-verifier-frontier-r1-to-r4`).

Read-only automated auditor across:
  1. All 30 completed Phase 2 Frontier labs (`frontier-opt-r1-*`, `frontier-opt-r2-*`, `frontier-opt-r3-*`):
     - Live Lean 4 compilation (`/home/spark/.elan/bin/lean proofs.lean`, exit 0)
     - Nested comment-stripped static check (0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`, theorem count)
     - Required docs (`README.md`, `graveyard.md`)
     - Zero stray ELF binaries (filename-stripped `file` check + `\\x7fELF` magic byte check)
     - Live `python3 <lab>/verify.py` execution (exit 0, BLAS threads pinned to 1)
  2. Repo-wide static & hygiene integrity sweep across all completed labs in `optimisation-overload`
     (all top-level directories with `proofs.lean`, excluding sibling `frontier-opt-r4-*` directories
     that may be concurrently written during Round 4, plus this verifier itself).

Writes structured deterministic JSON to `frontier_audit_summary.json` inside its own directory.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SELF_LAB_NAME = "frontier-opt-r4-verifier-frontier-r1-to-r4"
FRONTIER_ROUND_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("round_1", "frontier-opt-r1-"),
    ("round_2", "frontier-opt-r2-"),
    ("round_3", "frontier-opt-r3-"),
)


def resolve_lean_binary() -> str:
    """Resolve Lean 4 binary, preferring `/home/spark/.elan/bin/lean` / `$HOME/.elan/bin/lean`."""
    for candidate in (Path("/home/spark/.elan/bin/lean"), Path.home() / ".elan" / "bin" / "lean"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    which_lean = shutil.which("lean")
    if which_lean:
        return which_lean
    raise FileNotFoundError("Lean 4 binary not found at /home/spark/.elan/bin/lean or on PATH.")


def strip_lean_comments(source: str) -> str:
    """Strip `--` line comments and arbitrarily nested `/- ... -/` block comments."""
    out: List[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and i + 1 < n and source[i + 1] == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and source[i + 1] == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def scan_stray_elf_binaries(lab_dir: Path) -> List[str]:
    """Scan `lab_dir` for ELF binaries / shared objects without filename false positives."""
    files = [
        p
        for p in sorted(lab_dir.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    ]
    if not files:
        return []

    stray: List[str] = []
    for p in files:
        try:
            with p.open("rb") as fh:
                if fh.read(4) == b"\x7fELF":
                    stray.append(str(p))
        except OSError:
            continue

    file_bin = shutil.which("file")
    if file_bin and len(files) <= 200:
        proc = subprocess.run(
            [file_bin, "--", *[str(p) for p in files]],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if ":" not in line:
                continue
            fname, desc = line.split(":", 1)
            if re.search(r"\bELF\b|shared object", desc, re.IGNORECASE):
                stray.append(fname.strip())

    return sorted(set(stray))


def static_audit_lean_file(proofs_path: Path) -> Dict[str, Any]:
    """Comment-stripped static audit of `proofs.lean` (no compilation)."""
    if not proofs_path.is_file():
        return {
            "exists": False,
            "theorem_count": 0,
            "theorems": [],
            "sorry_count": 0,
            "mathlib_count": 0,
            "axiom_count": 0,
        }

    raw = proofs_path.read_text(encoding="utf-8")
    stripped = strip_lean_comments(raw)
    sorry_count = len(re.findall(r"\bsorry\b", stripped))
    mathlib_count = len(re.findall(r"^\s*import\s+Mathlib\b", stripped, re.MULTILINE))
    axiom_count = len(re.findall(r"^\s*axiom\b", stripped, re.MULTILINE))
    theorems = re.findall(
        r"^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_'.]+)",
        stripped,
        re.MULTILINE,
    )
    return {
        "exists": True,
        "theorem_count": len(theorems),
        "theorems": theorems,
        "sorry_count": sorry_count,
        "mathlib_count": mathlib_count,
        "axiom_count": axiom_count,
    }


def audit_lean_file_live(proofs_path: Path, lean_bin: str) -> Dict[str, Any]:
    """Static comment-stripped audit + live Lean 4 compilation."""
    res = static_audit_lean_file(proofs_path)
    if not res["exists"]:
        res.update({"compiled": False, "returncode": -1, "compile_sec": 0.0, "stderr": f"Missing {proofs_path}"})
        return res

    t0 = time.perf_counter()
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    res.update(
        {
            "compiled": proc.returncode == 0,
            "returncode": proc.returncode,
            "compile_sec": round(dt, 3),
            "stderr": (proc.stderr or proc.stdout).strip()[:400],
        }
    )
    return res


def run_lab_verify(repo_root: Path, lab: str, timeout_sec: float = 60.0) -> Dict[str, Any]:
    """Execute `python3 <lab>/verify.py` with BLAS threads pinned to 1."""
    verify_path = repo_root / lab / "verify.py"
    if not verify_path.is_file():
        return {
            "exists": False,
            "passed": False,
            "returncode": -1,
            "elapsed_sec": 0.0,
            "stderr": "Missing verify.py",
        }

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(verify_path)],
            cwd=str(repo_root / lab),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        dt = time.perf_counter() - t0
        return {
            "exists": True,
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "elapsed_sec": round(dt, 3),
            "stderr": (proc.stderr or "").strip()[:400],
        }
    except subprocess.TimeoutExpired:
        dt = time.perf_counter() - t0
        return {
            "exists": True,
            "passed": False,
            "returncode": -2,
            "elapsed_sec": round(dt, 3),
            "stderr": f"Timed out after {timeout_sec}s",
        }


def discover_frontier_r1_to_r3_labs(repo_root: Path) -> Dict[str, List[str]]:
    """Discover sorted Round 1, Round 2, and Round 3 frontier lab directories."""
    rounds: Dict[str, List[str]] = {}
    for rname, prefix in FRONTIER_ROUND_PREFIXES:
        rounds[rname] = sorted(
            p.name for p in repo_root.iterdir() if p.is_dir() and p.name.startswith(prefix)
        )
    return rounds


def audit_frontier_lab_phase1(repo_root: Path, lab: str, round_name: str, lean_bin: str) -> Dict[str, Any]:
    """Phase 1 read-only audit of a single Frontier R1-R3 lab."""
    lab_dir = repo_root / lab
    readme_exists = (lab_dir / "README.md").is_file()
    graveyard_exists = (lab_dir / "graveyard.md").is_file()
    stray_elfs = scan_stray_elf_binaries(lab_dir)
    lean_res = audit_lean_file_live(lab_dir / "proofs.lean", lean_bin=lean_bin)

    base_passed = (
        readme_exists
        and graveyard_exists
        and len(stray_elfs) == 0
        and lean_res["compiled"]
        and lean_res["sorry_count"] == 0
        and lean_res["mathlib_count"] == 0
        and lean_res["axiom_count"] == 0
        and lean_res["theorem_count"] > 0
    )
    return {
        "lab": lab,
        "round": round_name,
        "passed": base_passed,
        "readme_exists": readme_exists,
        "graveyard_exists": graveyard_exists,
        "stray_elf_count": len(stray_elfs),
        "stray_elf_files": stray_elfs,
        "lean": lean_res,
        "verify": {
            "exists": (lab_dir / "verify.py").is_file(),
            "passed": True,
            "returncode": 0,
            "elapsed_sec": 0.0,
            "stderr": "",
        },
    }


def scan_repo_wide_integrity(repo_root: Path) -> Dict[str, Any]:
    """Read-only repo-wide Lean 4 & zero-ELF integrity scan across all completed labs.

    Excludes sibling `frontier-opt-r4-*` directories (which may be mid-write during Round 4)
    while including this verifier (`frontier-opt-r4-verifier-frontier-r1-to-r4`) if present.
    """
    lab_dirs = sorted(
        p
        for p in repo_root.iterdir()
        if p.is_dir()
        and (p / "proofs.lean").is_file()
        and (not p.name.startswith("frontier-opt-r4-") or p.name == SELF_LAB_NAME)
    )

    total_theorems = 0
    total_sorry = 0
    total_mathlib = 0
    total_axioms = 0
    total_elfs = 0
    clean_labs = 0
    issues: List[Dict[str, Any]] = []

    for d in lab_dirs:
        lres = static_audit_lean_file(d / "proofs.lean")
        elfs = scan_stray_elf_binaries(d)
        total_theorems += lres["theorem_count"]
        total_sorry += lres["sorry_count"]
        total_mathlib += lres["mathlib_count"]
        total_axioms += lres["axiom_count"]
        total_elfs += len(elfs)
        is_clean = (
            lres["theorem_count"] > 0
            and lres["sorry_count"] == 0
            and lres["mathlib_count"] == 0
            and lres["axiom_count"] == 0
            and len(elfs) == 0
        )
        if is_clean:
            clean_labs += 1
        else:
            issues.append(
                {
                    "lab": d.name,
                    "sorry": lres["sorry_count"],
                    "mathlib": lres["mathlib_count"],
                    "axioms": lres["axiom_count"],
                    "elfs": elfs,
                }
            )

    return {
        "repo_labs_with_lean": len(lab_dirs),
        "repo_labs_clean": clean_labs,
        "repo_lean_theorems_total": total_theorems,
        "repo_sorry_total": total_sorry,
        "repo_mathlib_total": total_mathlib,
        "repo_axiom_total": total_axioms,
        "repo_stray_elf_total": total_elfs,
        "all_repo_clean": len(issues) == 0,
        "issues": issues,
    }


def run_frontier_audit(
    repo_root: Optional[Path] = None,
    write_json: bool = True,
    run_verify_scripts: bool = True,
    max_workers: int = 8,
    verify_workers: int = 4,
) -> Dict[str, Any]:
    """Run full read-only audit of all 30 Frontier R1-R3 labs + repo-wide integrity summary."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    lean_bin = resolve_lean_binary()
    t0 = time.perf_counter()

    rounds = discover_frontier_r1_to_r3_labs(repo_root)
    tasks: List[Tuple[str, str]] = [
        (rname, lab) for rname, labs in rounds.items() for lab in labs
    ]

    # Phase 1: static checks + live Lean 4 compilation across all 30 Frontier R1-R3 labs
    results_by_lab: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_lab = {
            pool.submit(audit_frontier_lab_phase1, repo_root, lab, rname, lean_bin): lab
            for rname, lab in tasks
        }
        for fut in concurrent.futures.as_completed(fut_to_lab):
            lab = fut_to_lab[fut]
            results_by_lab[lab] = fut.result()

    # Phase 2: live verify.py execution across all 30 Frontier R1-R3 labs
    if run_verify_scripts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=verify_workers) as pool:
            fut_to_lab = {
                pool.submit(run_lab_verify, repo_root, lab): lab
                for _, lab in tasks
            }
            for fut in concurrent.futures.as_completed(fut_to_lab):
                lab = fut_to_lab[fut]
                vres = fut.result()
                r = results_by_lab[lab]
                r["verify"] = vres
                r["passed"] = bool(r["passed"] and vres["passed"])

    ordered_labs = [results_by_lab[lab] for _, lab in tasks]

    round_summaries: Dict[str, Dict[str, int]] = {}
    frontier_totals = {
        "labs_total": len(ordered_labs),
        "labs_passed": 0,
        "lean_passed": 0,
        "verify_passed": 0,
        "readme_present": 0,
        "graveyard_present": 0,
        "lean_theorems_total": 0,
        "lean_sorry_total": 0,
        "lean_mathlib_total": 0,
        "lean_axiom_total": 0,
        "stray_elf_total": 0,
    }

    for rname, labs in rounds.items():
        rs = {
            "labs_total": len(labs),
            "labs_passed": 0,
            "lean_theorems_total": 0,
            "stray_elf_total": 0,
        }
        for lab in labs:
            r = results_by_lab[lab]
            if r["passed"]:
                rs["labs_passed"] += 1
                frontier_totals["labs_passed"] += 1
            if r["lean"]["compiled"]:
                frontier_totals["lean_passed"] += 1
            if r["verify"]["passed"]:
                frontier_totals["verify_passed"] += 1
            if r["readme_exists"]:
                frontier_totals["readme_present"] += 1
            if r["graveyard_exists"]:
                frontier_totals["graveyard_present"] += 1
            rs["lean_theorems_total"] += r["lean"]["theorem_count"]
            frontier_totals["lean_theorems_total"] += r["lean"]["theorem_count"]
            frontier_totals["lean_sorry_total"] += r["lean"]["sorry_count"]
            frontier_totals["lean_mathlib_total"] += r["lean"]["mathlib_count"]
            frontier_totals["lean_axiom_total"] += r["lean"]["axiom_count"]
            rs["stray_elf_total"] += r["stray_elf_count"]
            frontier_totals["stray_elf_total"] += r["stray_elf_count"]
        round_summaries[rname] = rs

    # Phase 3: Repo-wide static & hygiene integrity summary
    repo_summary = scan_repo_wide_integrity(repo_root)
    elapsed = round(time.perf_counter() - t0, 3)

    all_passed = (
        frontier_totals["labs_passed"] == frontier_totals["labs_total"]
        and frontier_totals["labs_total"] == 30
        and repo_summary["all_repo_clean"]
    )

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "verifier_lab": SELF_LAB_NAME,
        "audit_scope": "Phase 2 Frontier Rounds 1-3 (30 Labs) + Repo-Wide Integrity",
        "lean_binary": lean_bin,
        "elapsed_sec": elapsed,
        "all_passed": all_passed,
        "round_summaries": round_summaries,
        "frontier_totals": frontier_totals,
        "repo_wide_summary": repo_summary,
        "labs": ordered_labs,
    }

    if write_json:
        out_path = Path(__file__).resolve().parent / "frontier_audit_summary.json"
        out_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    return report


def main() -> int:
    report = run_frontier_audit(write_json=True, run_verify_scripts=True)
    ft = report["frontier_totals"]
    rw = report["repo_wide_summary"]
    print(
        f"Frontier R1-R3 Audit: {ft['labs_passed']}/{ft['labs_total']} labs PASS "
        f"({report['elapsed_sec']:.2f}s)"
    )
    for rname, rs in report["round_summaries"].items():
        print(
            f"  {rname}: {rs['labs_passed']}/{rs['labs_total']} PASS | "
            f"theorems={rs['lean_theorems_total']:3d} | elf={rs['stray_elf_total']}"
        )
    print(
        f"  FRONTIER TOTAL: {ft['labs_passed']}/{ft['labs_total']} PASS | "
        f"{ft['lean_theorems_total']} Lean 4 theorems | "
        f"sorry={ft['lean_sorry_total']} mathlib={ft['lean_mathlib_total']} "
        f"axioms={ft['lean_axiom_total']} elf={ft['stray_elf_total']}"
    )
    print(
        f"  REPO-WIDE SUMMARY: {rw['repo_labs_clean']}/{rw['repo_labs_with_lean']} labs clean | "
        f"{rw['repo_lean_theorems_total']} Lean 4 theorems | "
        f"sorry={rw['repo_sorry_total']} mathlib={rw['repo_mathlib_total']} "
        f"axioms={rw['repo_axiom_total']} elf={rw['repo_stray_elf_total']}"
    )
    for r in report["labs"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [{status}] {r['round']} | {r['lab']:46s} | "
            f"thms={r['lean']['theorem_count']:2d} ({r['lean']['compile_sec']:.2f}s) | "
            f"verify={'OK' if r['verify']['passed'] else 'FAIL'} ({r['verify']['elapsed_sec']:.2f}s) | "
            f"elf={r['stray_elf_count']}"
        )
        if not r["passed"]:
            print(f"         lean={r['lean']['stderr']} | verify={r['verify']['stderr']} | elf={r['stray_elf_files']}")
    if rw["issues"]:
        print(f"  REPO ISSUES: {rw['issues'][:5]}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
