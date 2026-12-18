#!/usr/bin/env python3
"""Master Verification Audit for Waves 15-23 (Labs #64-#108) + 70-Module Lean 4.36.0 Corpus.

Wave 24 (7-Loop Extension 7/7 — FINAL Master Verification).

Deterministically audits:
  1. All 45 labs added in Waves 15-23 (Labs #64-#108 enumerated from `knowledge/INDEX.md`):
     - Canonical v1 `claim.json` schema completeness (45/45), total claims,
       PROMISING / MIXED / NOT_PROMISING breakdown.
     - `knowledge/ledgers/<slug>.md` SCHEMA.md v2 validity (45/45), structured
       graveyard `kind` entry counts, and pathway verdict counts.
     - Required documentation & test files (`README.md`, `PROOFS.md`,
       `proofs.lean`, `verify.py`, `tests/`).
     - Recursive stray compiled ELF binary (`\\x7fELF`) scan (asserting 0).
  2. Global Lean 4.36.0 corpus across all 70 committed `proofs.lean` modules
     (excluding `verifier-wave-15-to-23` itself):
     - Comment-stripped (`--` and nested `/- ... -/`) static check for
       declared `theorem`/`lemma` counts, 0 active `sorry`, 0 custom `axiom`,
       and 0 `Mathlib` imports.
     - Optional `--full-lean` flag runs live `/usr/bin/lean` typechecking on all
       45 Wave 15-23 `proofs.lean` modules (and `--all-70-lean` checks all 70).

Outputs:
  - `verifier-wave-15-to-23/verification_report.json`
  - `verifier-wave-15-to-23/SCORECARD.md`
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
INDEX_PATH = REPO_ROOT / "knowledge" / "INDEX.md"
REPORT_PATH = OUT_DIR / "verification_report.json"
SCORECARD_PATH = OUT_DIR / "SCORECARD.md"

SELF_SLUG = "verifier-wave-15-to-23"
AUDIT_DATE = "2026-12-18"
WAVE15_23_START_IDX = 64
WAVE15_23_END_IDX = 108
DEFAULT_TIMEOUT_SEC = 45
LEAN_BIN = "/usr/bin/lean" if Path("/usr/bin/lean").is_file() else (shutil.which("lean") or "lean")

CANONICAL_V1_KEYS = {
    "schema_version",
    "lab",
    "audit_section",
    "verify_command",
    "exactness_contract",
    "claims",
}

CLAIM_ITEM_KEYS = {"id", "pathway", "verdict", "metric", "regime"}


def parse_index_labs(index_path: Path) -> list[dict[str, Any]]:
    """Parse all committed labs from the master table in `knowledge/INDEX.md`."""
    text = index_path.read_text(encoding="utf-8")
    labs: list[dict[str, Any]] = []
    pattern = re.compile(
        r"^\|\s*(\d+)\s*\|\s*`([^/`]+)/`\s*\|\s*([^|]+?)\s*\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|$",
        re.M,
    )
    for m in pattern.finditer(text):
        idx = int(m.group(1))
        slug = m.group(2).strip()
        if slug == SELF_SLUG:
            continue
        audit_section = m.group(3).strip()
        ledger_rel = m.group(4).strip()
        index_status = m.group(6).strip()
        labs.append(
            {
                "index": idx,
                "slug": slug,
                "audit_section": audit_section,
                "ledger_rel": ledger_rel,
                "index_status": index_status,
                "wave_group": classify_wave_group(idx, index_status),
            }
        )
    labs.sort(key=lambda x: x["index"])
    return labs


def classify_wave_group(idx: int, index_status: str) -> str:
    """Assign each lab to its canonical wave cohort based on INDEX.md."""
    m = re.search(r"wave\s+(\d+)", index_status, re.I)
    if m:
        return f"Wave {int(m.group(1))}"
    s = index_status.lower()
    if "loop 2 + lean 4" in s:
        return "Wave 10"
    if idx <= 18:
        return "Waves 1-4"
    return "Other"


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 line comments (`-- ...`) and nested block comments (`/- ... -/`).

    Preserves string literals so comment markers inside strings are ignored.
    """
    out: list[str] = []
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
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_string = False
                i += 1
            else:
                i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def audit_lean_file(
    lean_path: Path,
    run_live: bool = False,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Statically audit a Lean 4 file and optionally run `/usr/bin/lean` live."""
    if not lean_path.is_file():
        return {
            "present": False,
            "static_passed": False,
            "live_checked": False,
            "exit_code": None,
            "timed_out": False,
            "runtime_sec": 0.0,
            "passed": False,
            "theorem_count": 0,
            "lemma_count": 0,
            "total_proofs": 0,
            "theorem_names": [],
            "sorry_count": 0,
            "axiom_count": 0,
            "mathlib_import_count": 0,
            "output_tail": [],
        }

    raw = lean_path.read_text(encoding="utf-8")
    stripped = strip_lean_comments(raw)

    theorems = re.findall(
        r"(?m)^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z_][A-Za-z0-9_']*)",
        stripped,
    )
    lemmas = re.findall(
        r"(?m)^\s*(?:private\s+|protected\s+)?lemma\s+([A-Za-z_][A-Za-z0-9_']*)",
        stripped,
    )
    sorries = re.findall(r"\bsorry\b", stripped)
    axioms = re.findall(
        r"(?m)^\s*(?:private\s+|protected\s+)?axiom\s+([A-Za-z_][A-Za-z0-9_']*)",
        stripped,
    )
    mathlib_imports = re.findall(r"(?m)^\s*import\s+Mathlib\b", stripped)

    static_passed = (
        len(sorries) == 0
        and len(axioms) == 0
        and len(mathlib_imports) == 0
        and (len(theorems) + len(lemmas)) > 0
    )

    exit_code: int | None = None
    timed_out = False
    runtime = 0.0
    tail: list[str] = []

    if run_live:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [LEAN_BIN, str(lean_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            runtime = round(time.perf_counter() - t0, 3)
            exit_code = proc.returncode
            tail = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()][-6:]
        except subprocess.TimeoutExpired:
            runtime = round(time.perf_counter() - t0, 3)
            timed_out = True
            tail = [f"TIMEOUT after {timeout_sec}s"]
        passed = static_passed and (not timed_out) and (exit_code == 0)
    else:
        passed = static_passed

    return {
        "present": True,
        "static_passed": static_passed,
        "live_checked": run_live,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "runtime_sec": runtime,
        "passed": passed,
        "theorem_count": len(theorems),
        "lemma_count": len(lemmas),
        "total_proofs": len(theorems) + len(lemmas),
        "theorem_names": theorems,
        "sorry_count": len(sorries),
        "axiom_count": len(axioms),
        "mathlib_import_count": len(mathlib_imports),
        "output_tail": tail,
    }


def find_stray_elf_binaries(lab_dir: Path) -> list[str]:
    """Scan a lab directory recursively for compiled ELF binaries via magic bytes."""
    found: list[str] = []
    if not lab_dir.is_dir():
        return found
    for path in sorted(lab_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as fh:
                if fh.read(4) == b"\x7fELF":
                    found.append(str(path.relative_to(REPO_ROOT)))
        except OSError:
            continue
    return found


def validate_claim_json(claim_path: Path, slug: str) -> dict[str, Any]:
    """Validate canonical v1 claim.json schema and count verdict breakdown."""
    res: dict[str, Any] = {
        "present": claim_path.is_file(),
        "valid_json": False,
        "canonical_v1_complete": False,
        "schema_version": None,
        "lab_matches_slug": False,
        "missing_canonical_v1_keys": sorted(CANONICAL_V1_KEYS),
        "claim_items_well_formed": False,
        "total_claims_count": 0,
        "promising_count": 0,
        "mixed_count": 0,
        "not_promising_count": 0,
        "flags": [],
    }
    if not claim_path.is_file():
        res["flags"].append("missing_claim_json")
        return res

    try:
        data = json.loads(claim_path.read_text(encoding="utf-8"))
    except Exception as exc:
        res["flags"].append(f"invalid_json:{type(exc).__name__}")
        return res

    if not isinstance(data, dict):
        res["flags"].append("claim_json_not_object")
        return res

    res["valid_json"] = True
    res["schema_version"] = data.get("schema_version")
    res["lab_matches_slug"] = data.get("lab") == slug

    missing_v1 = sorted(CANONICAL_V1_KEYS - set(data.keys()))
    res["missing_canonical_v1_keys"] = missing_v1

    claims_val = data.get("claims")
    well_formed = isinstance(claims_val, list) and len(claims_val) > 0
    prom_count = 0
    mixed_count = 0
    np_count = 0

    if isinstance(claims_val, list):
        for item in claims_val:
            if not isinstance(item, dict) or not CLAIM_ITEM_KEYS.issubset(item.keys()):
                well_formed = False
                continue
            v = str(item.get("verdict", "")).strip().upper().replace(" ", "_")
            if "NOT_PROMISING" in v:
                np_count += 1
            elif "MIXED" in v:
                mixed_count += 1
            elif "PROMISING" in v:
                prom_count += 1
            else:
                well_formed = False

    res["claim_items_well_formed"] = well_formed
    res["total_claims_count"] = len(claims_val) if isinstance(claims_val, list) else 0
    res["promising_count"] = prom_count
    res["mixed_count"] = mixed_count
    res["not_promising_count"] = np_count
    res["canonical_v1_complete"] = (
        len(missing_v1) == 0
        and str(data.get("schema_version")) == "1.0"
        and res["lab_matches_slug"]
        and well_formed
    )
    if not res["canonical_v1_complete"]:
        res["flags"].append("non_canonical_v1_claim_json")
    return res


def validate_ledger(ledger_path: Path) -> dict[str, Any]:
    """Validate knowledge/ledgers/<slug>.md against SCHEMA.md v2."""
    if not ledger_path.is_file():
        return {
            "present": False,
            "has_verdict_summary": False,
            "has_verdict_table": False,
            "verdict_table_rows": 0,
            "has_primitives": False,
            "has_structured_graveyard": False,
            "graveyard_kind_entries": 0,
            "table_promising": 0,
            "table_mixed": 0,
            "table_not_promising": 0,
            "promising_tags": 0,
            "mixed_tags": 0,
            "not_promising_tags": 0,
            "strict_schema_v2": False,
            "valid": False,
        }

    text = ledger_path.read_text(encoding="utf-8")
    has_summary = "## Pathway Verdict Summary" in text
    has_prim = "## Reusable Verified Primitives" in text
    has_grave = "## Structured Graveyard" in text

    table_verdict_rows = re.findall(
        r"(?m)^\|.+\[(?:PROMISING|MIXED|NOT PROMISING)\].*\|$",
        text,
    )
    has_table = len(table_verdict_rows) > 0 and (
        "| :---" in text or "|---" in text or "| ---" in text
    )

    table_prom = sum(1 for row in table_verdict_rows if "[PROMISING]" in row and "[NOT PROMISING]" not in row)
    table_mixed = sum(1 for row in table_verdict_rows if "[MIXED]" in row and "[NOT PROMISING]" not in row and "[PROMISING]" not in row)
    table_np = sum(1 for row in table_verdict_rows if "[NOT PROMISING]" in row)
    # Count rows that carry multiple verdict tags cleanly (each row classified by primary verdict if single, plus raw tag counts)
    prom_tags = len(re.findall(r"\[PROMISING\]", text))
    mixed_tags = len(re.findall(r"\[MIXED\]", text))
    np_tags = len(re.findall(r"\[NOT PROMISING\]", text))

    kind_entries = len(re.findall(r"\*\*`kind`:\*\*|\*\*kind:\*\*|`kind`:", text))
    strict_v2 = has_summary and has_table and has_prim and has_grave

    return {
        "present": True,
        "has_verdict_summary": has_summary,
        "has_verdict_table": has_table,
        "verdict_table_rows": len(table_verdict_rows),
        "has_primitives": has_prim,
        "has_structured_graveyard": has_grave,
        "graveyard_kind_entries": kind_entries,
        "table_promising": table_prom,
        "table_mixed": table_mixed,
        "table_not_promising": table_np,
        "promising_tags": prom_tags,
        "mixed_tags": mixed_tags,
        "not_promising_tags": np_tags,
        "strict_schema_v2": strict_v2,
        "valid": strict_v2,
    }


def audit_wave15_23_lab(
    entry: dict[str, Any],
    run_live_lean: bool = False,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run all audit checks for a single Wave 15-23 lab."""
    slug = entry["slug"]
    lab_dir = REPO_ROOT / slug
    ledger_path = REPO_ROOT / "knowledge" / "ledgers" / f"{slug}.md"

    claim_res = validate_claim_json(lab_dir / "claim.json", slug)
    ledger_res = validate_ledger(ledger_path)
    readme_exists = (lab_dir / "README.md").is_file()
    proofs_md_exists = (lab_dir / "PROOFS.md").is_file()
    verify_py_exists = (lab_dir / "verify.py").is_file()
    pytest_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in (list(lab_dir.rglob("test_*.py")) + list(lab_dir.rglob("*_test.py")))
    )
    elf_binaries = find_stray_elf_binaries(lab_dir)
    lean_res = audit_lean_file(lab_dir / "proofs.lean", run_live=run_live_lean, timeout_sec=timeout_sec)

    flags: list[str] = list(claim_res["flags"])
    if not readme_exists:
        flags.append("missing_readme")
    if not proofs_md_exists:
        flags.append("missing_proofs_md")
    if not verify_py_exists:
        flags.append("missing_verify_py")
    if not pytest_files:
        flags.append("missing_pytest_files")
    if not ledger_res["strict_schema_v2"]:
        flags.append("invalid_ledger_schema_v2")
    if elf_binaries:
        flags.append(f"stray_elf_binaries:{len(elf_binaries)}")
    if not lean_res["passed"]:
        flags.append(f"lean_failed:rc={lean_res['exit_code']}")

    overall_pass = (
        claim_res["canonical_v1_complete"]
        and ledger_res["strict_schema_v2"]
        and readme_exists
        and proofs_md_exists
        and verify_py_exists
        and len(pytest_files) > 0
        and len(elf_binaries) == 0
        and lean_res["passed"]
    )

    return {
        "index": entry["index"],
        "wave_group": entry["wave_group"],
        "lab": slug,
        "audit_section": entry["audit_section"],
        "index_status": entry["index_status"],
        "status": "PASS" if overall_pass else "FAIL",
        "files": {
            "readme_exists": readme_exists,
            "proofs_md_exists": proofs_md_exists,
            "proofs_lean_exists": lean_res["present"],
            "verify_py_exists": verify_py_exists,
            "pytest_file_count": len(pytest_files),
        },
        "claim_json": claim_res,
        "ledger": ledger_res,
        "lean": lean_res,
        "stray_elf_binaries": elf_binaries,
        "flags": flags,
    }


def audit_global_lean_corpus(
    all_index_labs: list[dict[str, Any]],
    wave15_23_results_by_slug: dict[str, dict[str, Any]],
    run_all_70_live: bool = False,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Audit all 70 committed `proofs.lean` modules across the entire repository."""
    index_by_slug = {e["slug"]: e for e in all_index_labs}
    lean_paths = sorted(
        p
        for p in REPO_ROOT.glob("*/proofs.lean")
        if p.parent.name != SELF_SLUG and p.parent.name in index_by_slug
    )

    modules: list[dict[str, Any]] = []
    for lp in lean_paths:
        slug = lp.parent.name
        entry = index_by_slug.get(slug, {"index": -1, "wave_group": "Other"})
        if slug in wave15_23_results_by_slug and not run_all_70_live:
            lr = wave15_23_results_by_slug[slug]["lean"]
        else:
            lr = audit_lean_file(lp, run_live=run_all_70_live, timeout_sec=timeout_sec)

        modules.append(
            {
                "index": entry["index"],
                "wave_group": entry["wave_group"],
                "lab": slug,
                "path": str(lp.relative_to(REPO_ROOT)),
                "static_passed": lr["static_passed"],
                "live_checked": lr["live_checked"],
                "exit_code": lr["exit_code"],
                "passed": lr["passed"],
                "theorem_count": lr["theorem_count"],
                "lemma_count": lr["lemma_count"],
                "total_proofs": lr["total_proofs"],
                "sorry_count": lr["sorry_count"],
                "axiom_count": lr["axiom_count"],
                "mathlib_import_count": lr["mathlib_import_count"],
                "runtime_sec": lr["runtime_sec"],
            }
        )

    modules.sort(key=lambda m: (m["index"] if m["index"] >= 0 else 9999, m["lab"]))

    by_wave: dict[str, dict[str, int]] = {}
    for m in modules:
        wg = m["wave_group"]
        if wg not in by_wave:
            by_wave[wg] = {
                "modules": 0,
                "static_passed": 0,
                "live_checked": 0,
                "live_passed": 0,
                "theorems": 0,
                "lemmas": 0,
                "total_proofs": 0,
                "sorries": 0,
                "axioms": 0,
                "mathlib_imports": 0,
            }
        w = by_wave[wg]
        w["modules"] += 1
        w["static_passed"] += int(bool(m["static_passed"]))
        w["live_checked"] += int(bool(m["live_checked"]))
        w["live_passed"] += int(bool(m["live_checked"] and m["passed"]))
        w["theorems"] += m["theorem_count"]
        w["lemmas"] += m["lemma_count"]
        w["total_proofs"] += m["total_proofs"]
        w["sorries"] += m["sorry_count"]
        w["axioms"] += m["axiom_count"]
        w["mathlib_imports"] += m["mathlib_import_count"]

    return {
        "total_modules": len(modules),
        "static_passed_modules": sum(1 for m in modules if m["static_passed"]),
        "live_checked_modules": sum(1 for m in modules if m["live_checked"]),
        "live_passed_modules": sum(1 for m in modules if m["live_checked"] and m["passed"]),
        "total_theorems": sum(m["theorem_count"] for m in modules),
        "total_lemmas": sum(m["lemma_count"] for m in modules),
        "total_proofs": sum(m["total_proofs"] for m in modules),
        "total_sorries": sum(m["sorry_count"] for m in modules),
        "total_custom_axioms": sum(m["axiom_count"] for m in modules),
        "total_mathlib_imports": sum(m["mathlib_import_count"] for m in modules),
        "by_wave": by_wave,
        "modules": modules,
    }


def build_report(
    run_full_lean: bool = False,
    run_all_70_live: bool = False,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    workers: int = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the deterministic Wave 15-23 master audit and return the full report dict."""
    all_labs = parse_index_labs(INDEX_PATH)
    wave15_23_entries = [
        e for e in all_labs if WAVE15_23_START_IDX <= e["index"] <= WAVE15_23_END_IDX
    ]
    assert len(all_labs) == 108, f"Expected 108 labs in INDEX.md, found {len(all_labs)}"
    assert len(wave15_23_entries) == 45, (
        f"Expected 45 labs (#64-#108) in INDEX.md, found {len(wave15_23_entries)}"
    )

    lean_ver_proc = subprocess.run([LEAN_BIN, "--version"], capture_output=True, text=True)
    lean_version = (
        lean_ver_proc.stdout.strip().splitlines()[0] if lean_ver_proc.returncode == 0 else "unknown"
    )
    py_ver = (
        subprocess.run(["python3", "--version"], capture_output=True, text=True)
        .stdout.strip()
        .replace("Python ", "")
    )
    pt_ver_proc = subprocess.run(["pytest", "--version"], capture_output=True, text=True)
    pt_ver = pt_ver_proc.stdout.strip().splitlines()[0] if pt_ver_proc.returncode == 0 else "unknown"

    mode = "all_70_live_lean" if run_all_70_live else ("full_45_live_lean" if run_full_lean else "static_lean")
    if verbose:
        print(
            f"Running Wave 24 Master Verification Audit across 45 Wave 15-23 labs (#64-#108) "
            f"+ 70-module Lean 4.36.0 corpus (mode={mode}, workers={workers})..."
        )

    t0 = time.perf_counter()
    results_by_idx: dict[int, dict[str, Any]] = {}
    live_wave15_23 = run_full_lean or run_all_70_live

    if workers <= 1:
        for entry in wave15_23_entries:
            res = audit_wave15_23_lab(entry, run_live_lean=live_wave15_23, timeout_sec=timeout_sec)
            results_by_idx[res["index"]] = res
            if verbose:
                lr = res["lean"]
                l_tag = (
                    f"lean=LIVE({lr['theorem_count']}t+{lr['lemma_count']}l,{lr['runtime_sec']:.1f}s)"
                    if lr["live_checked"]
                    else f"lean=STATIC({lr['theorem_count']}t+{lr['lemma_count']}l)"
                )
                print(
                    f"  [#{res['index']:03d}] [{res['status']:4s}] {res['lab']:36s} "
                    f"{l_tag:26s} claims={res['claim_json']['total_claims_count']:2d}/"
                    f"{res['claim_json']['not_promising_count']}np "
                    f"grave={res['ledger']['graveyard_kind_entries']} elf={len(res['stray_elf_binaries'])}"
                )
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(audit_wave15_23_lab, entry, live_wave15_23, timeout_sec): entry
                for entry in wave15_23_entries
            }
            for fut in as_completed(futs):
                res = fut.result()
                results_by_idx[res["index"]] = res
                if verbose:
                    print(
                        f"  [#{res['index']:03d}] [{res['status']:4s}] {res['lab']:36s} "
                        f"lean={res['lean']['theorem_count']}t+{res['lean']['lemma_count']}l "
                        f"({res['lean']['runtime_sec']:.1f}s)"
                    )

    results = [results_by_idx[e["index"]] for e in wave15_23_entries]
    results_by_slug = {r["lab"]: r for r in results}

    global_lean = audit_global_lean_corpus(
        all_labs,
        results_by_slug,
        run_all_70_live=run_all_70_live,
        timeout_sec=timeout_sec,
    )
    total_runtime = round(time.perf_counter() - t0, 3)

    by_wave: dict[str, dict[str, Any]] = {}
    for w_num in range(15, 24):
        wg = f"Wave {w_num}"
        w_res = [r for r in results if r["wave_group"] == wg]
        by_wave[wg] = {
            "total": len(w_res),
            "passed": sum(1 for r in w_res if r["status"] == "PASS"),
            "failed": sum(1 for r in w_res if r["status"] != "PASS"),
            "canonical_v1_claims": sum(1 for r in w_res if r["claim_json"]["canonical_v1_complete"]),
            "total_claims": sum(r["claim_json"]["total_claims_count"] for r in w_res),
            "promising_claims": sum(r["claim_json"]["promising_count"] for r in w_res),
            "mixed_claims": sum(r["claim_json"]["mixed_count"] for r in w_res),
            "not_promising_claims": sum(r["claim_json"]["not_promising_count"] for r in w_res),
            "valid_ledgers": sum(1 for r in w_res if r["ledger"]["strict_schema_v2"]),
            "verdict_table_rows": sum(r["ledger"]["verdict_table_rows"] for r in w_res),
            "graveyard_kind_entries": sum(r["ledger"]["graveyard_kind_entries"] for r in w_res),
            "lean_present": sum(1 for r in w_res if r["lean"]["present"]),
            "lean_passed": sum(1 for r in w_res if r["lean"]["passed"]),
            "lean_live_checked": sum(1 for r in w_res if r["lean"]["live_checked"]),
            "lean_theorems": sum(r["lean"]["theorem_count"] for r in w_res),
            "lean_lemmas": sum(r["lean"]["lemma_count"] for r in w_res),
            "lean_total_proofs": sum(r["lean"]["total_proofs"] for r in w_res),
            "lean_sorries": sum(r["lean"]["sorry_count"] for r in w_res),
            "lean_axioms": sum(r["lean"]["axiom_count"] for r in w_res),
            "stray_elf_count": sum(len(r["stray_elf_binaries"]) for r in w_res),
        }

    overall_passed = sum(1 for r in results if r["status"] == "PASS")
    overall_failed = len(results) - overall_passed
    all_elfs = [e for r in results for e in r["stray_elf_binaries"]]

    summary: dict[str, Any] = {
        "repo_total_indexed_labs": len(all_labs),
        "wave15_23_total_labs": len(results),
        "overall_passed": overall_passed,
        "overall_failed": overall_failed,
        "overall_pass_rate_pct": round(100.0 * overall_passed / len(results), 2),
        "failed_labs": [r["lab"] for r in results if r["status"] != "PASS"],
        "canonical_v1_claim_count": sum(1 for r in results if r["claim_json"]["canonical_v1_complete"]),
        "total_claims_count": sum(r["claim_json"]["total_claims_count"] for r in results),
        "total_promising_claims": sum(r["claim_json"]["promising_count"] for r in results),
        "total_mixed_claims": sum(r["claim_json"]["mixed_count"] for r in results),
        "total_not_promising_claims": sum(r["claim_json"]["not_promising_count"] for r in results),
        "valid_schema_v2_ledger_count": sum(1 for r in results if r["ledger"]["strict_schema_v2"]),
        "total_ledger_verdict_rows": sum(r["ledger"]["verdict_table_rows"] for r in results),
        "total_ledger_graveyard_entries": sum(r["ledger"]["graveyard_kind_entries"] for r in results),
        "total_ledger_promising_tags": sum(r["ledger"]["promising_tags"] for r in results),
        "total_ledger_mixed_tags": sum(r["ledger"]["mixed_tags"] for r in results),
        "total_ledger_not_promising_tags": sum(r["ledger"]["not_promising_tags"] for r in results),
        "readme_count": sum(1 for r in results if r["files"]["readme_exists"]),
        "proofs_md_count": sum(1 for r in results if r["files"]["proofs_md_exists"]),
        "proofs_lean_count": sum(1 for r in results if r["files"]["proofs_lean_exists"]),
        "verify_py_count": sum(1 for r in results if r["files"]["verify_py_exists"]),
        "pytest_present_count": sum(1 for r in results if r["files"]["pytest_file_count"] > 0),
        "wave15_23_lean_passed": sum(1 for r in results if r["lean"]["passed"]),
        "wave15_23_lean_live_checked": sum(1 for r in results if r["lean"]["live_checked"]),
        "wave15_23_lean_theorems": sum(r["lean"]["theorem_count"] for r in results),
        "wave15_23_lean_lemmas": sum(r["lean"]["lemma_count"] for r in results),
        "wave15_23_lean_total_proofs": sum(r["lean"]["total_proofs"] for r in results),
        "wave15_23_lean_sorries": sum(r["lean"]["sorry_count"] for r in results),
        "wave15_23_lean_custom_axioms": sum(r["lean"]["axiom_count"] for r in results),
        "wave15_23_lean_mathlib_imports": sum(r["lean"]["mathlib_import_count"] for r in results),
        "stray_elf_binary_count": len(all_elfs),
        "stray_elf_binaries": all_elfs,
        "by_wave": by_wave,
    }

    return {
        "verifier": SELF_SLUG,
        "wave": "Wave 24 (7-Loop Extension 7/7 — FINAL Master Verification)",
        "date": AUDIT_DATE,
        "mode": mode,
        "lean_version": lean_version,
        "python_version": py_ver,
        "pytest_version": pt_ver,
        "timeout_sec_per_step": timeout_sec,
        "workers": workers,
        "total_runtime_sec": total_runtime,
        "summary": summary,
        "global_lean_corpus": global_lean,
        "labs": results,
    }


def write_scorecard(report: dict[str, Any], path: Path) -> None:
    """Generate human-readable `verifier-wave-15-to-23/SCORECARD.md`."""
    s = report["summary"]
    gl = report["global_lean_corpus"]
    live_note = (
        f"**{s['wave15_23_lean_live_checked']}/45 live `/usr/bin/lean` exit 0**"
        if s["wave15_23_lean_live_checked"] == 45
        else f"static check ({s['wave15_23_lean_live_checked']}/45 live)"
    )

    lines: list[str] = [
        "# Master Verification Scorecard — Waves 15–23 (Labs #64–#108) & 70-Module Lean 4.36.0 Corpus",
        "",
        f"- **Audit Date:** {report['date']}",
        f"- **Verifier:** `{report['verifier']}` ({report['wave']})",
        f"- **Toolchain:** {report['lean_version']} | Python {report['python_version']} | {report['pytest_version']}",
        f"- **Audit Mode:** `{report['mode']}` | **Runtime:** `{report['total_runtime_sec']:.2f}s` (timeout: `{report['timeout_sec_per_step']}s`, workers: `{report['workers']}`)",
        "",
        "## Headline Metrics (Waves 15–23 Cohort + Global Lean 4.36.0 Corpus)",
        "",
        "| Metric | Result |",
        "| :--- | :--- |",
        f"| **Repository Indexed Labs** | **{s['repo_total_indexed_labs']}** total (`58` Waves 1–13 + `5` Wave 14 + **`45` Waves 15–23**) |",
        f"| **Wave 15–23 Overall Audit Status** | **{s['overall_passed']} / {s['wave15_23_total_labs']} PASS ({s['overall_pass_rate_pct']:.1f}%)** |",
        f"| **Canonical v1 `claim.json` (Waves 15–23)** | **{s['canonical_v1_claim_count']} / 45** — **{s['total_claims_count']}** total claims (**{s['total_promising_claims']}** `PROMISING`, **{s['total_mixed_claims']}** `MIXED`, **{s['total_not_promising_claims']}** `NOT_PROMISING`) |",
        f"| **SCHEMA.md v2 Ledgers (Waves 15–23)** | **{s['valid_schema_v2_ledger_count']} / 45** — **{s['total_ledger_verdict_rows']}** pathway verdict rows, **{s['total_ledger_graveyard_entries']}** structured graveyard `kind` entries (`[PROMISING]`: {s['total_ledger_promising_tags']}, `[MIXED]`: {s['total_ledger_mixed_tags']}, `[NOT PROMISING]`: {s['total_ledger_not_promising_tags']}) |",
        f"| **Documentation & Test Coverage (Waves 15–23)** | `README.md`: **{s['readme_count']}/45** | `PROOFS.md`: **{s['proofs_md_count']}/45** | `proofs.lean`: **{s['proofs_lean_count']}/45** | `verify.py`: **{s['verify_py_count']}/45** | `tests/`: **{s['pytest_present_count']}/45** |",
        f"| **Wave 15–23 Lean 4.36.0 Proofs** | **{s['wave15_23_lean_passed']} / 45 PASS** ({live_note}) — **{s['wave15_23_lean_theorems']} theorems** + **{s['wave15_23_lean_lemmas']} lemmas** (**{s['wave15_23_lean_total_proofs']}** proofs), **{s['wave15_23_lean_sorries']} `sorry`**, **{s['wave15_23_lean_custom_axioms']} custom `axiom`**, **{s['wave15_23_lean_mathlib_imports']} Mathlib imports** |",
        f"| **Global Repo Lean 4.36.0 Corpus (All 70 Modules)** | **{gl['static_passed_modules']} / {gl['total_modules']} PASS** — **{gl['total_theorems']} theorems** + **{gl['total_lemmas']} lemmas** (**{gl['total_proofs']}** proofs), **{gl['total_sorries']} active `sorry`**, **{gl['total_custom_axioms']} custom `axiom`**, **{gl['total_mathlib_imports']} Mathlib imports** |",
        f"| **Stray Compiled ELF Binaries (`\\x7fELF`)** | **{s['stray_elf_binary_count']}** across all 45 Wave 15–23 directories |",
        "",
        "## Wave-by-Wave Rollup (Waves 15–23)",
        "",
        "| Wave | Labs | PASS | Canonical v1 Claims (Total / NP) | Ledger Verdicts / Graveyard | Lean 4 PASS (Live) | Theorems (+Lemmas) | `sorry` / `axiom` | Stray ELFs |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]

    for w_num in range(15, 24):
        wg = f"Wave {w_num}"
        w = s["by_wave"][wg]
        lines.append(
            f"| {wg} | {w['total']} | {w['passed']}/{w['total']} | "
            f"{w['canonical_v1_claims']}/5 ({w['total_claims']} / {w['not_promising_claims']}) | "
            f"{w['verdict_table_rows']} / {w['graveyard_kind_entries']} | "
            f"{w['lean_passed']}/5 ({w['lean_live_checked']}) | "
            f"{w['lean_theorems']} (+{w['lean_lemmas']}) | "
            f"{w['lean_sorries']} / {w['lean_axioms']} | {w['stray_elf_count']} |"
        )

    lines.extend(
        [
            "",
            "## Global Lean 4.36.0 Corpus Breakdown (All 70 Committed Modules, Waves 10–23)",
            "",
            "| Wave | Modules | Static PASS | Theorems | Lemmas | Total Proofs | `sorry` | Custom `axiom` | Mathlib |",
            "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for w_num in range(10, 24):
        wg = f"Wave {w_num}"
        if wg not in gl["by_wave"]:
            continue
        gw = gl["by_wave"][wg]
        lines.append(
            f"| {wg} | {gw['modules']} | {gw['static_passed']}/{gw['modules']} | "
            f"{gw['theorems']} | {gw['lemmas']} | {gw['total_proofs']} | "
            f"{gw['sorries']} | {gw['axioms']} | {gw['mathlib_imports']} |"
        )

    lines.extend(
        [
            "",
            "## Full 45-Lab Scorecard (Waves 15–23, Labs #64–#108)",
            "",
            "| # | Wave | Lab | Status | `claim.json` (Tot/P/M/NP) | Ledger (Rows/Grave) | Docs (R/P/L/V) | Lean 4 (Thms+Lem) | Lean Runtime (s) | ELF |",
            "| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for r in report["labs"]:
        c = r["claim_json"]
        lg = r["ledger"]
        f = r["files"]
        lr = r["lean"]
        docs = "/".join(
            [
                "Y" if f["readme_exists"] else "N",
                "Y" if f["proofs_md_exists"] else "N",
                "Y" if f["proofs_lean_exists"] else "N",
                "Y" if f["verify_py_exists"] else "N",
            ]
        )
        lean_mode = "LIVE" if lr["live_checked"] else "STAT"
        lean_cell = (
            f"{'PASS' if lr['passed'] else 'FAIL'} {lean_mode} ({lr['theorem_count']}t+{lr['lemma_count']}l)"
        )
        rt_cell = f"{lr['runtime_sec']:.2f}" if lr["live_checked"] else "—"
        lines.append(
            f"| {r['index']} | {r['wave_group']} | `{r['lab']}` | **{r['status']}** | "
            f"v1 ({c['total_claims_count']}/{c['promising_count']}/{c['mixed_count']}/{c['not_promising_count']}) | "
            f"v2 ({lg['verdict_table_rows']}/{lg['graveyard_kind_entries']}) | "
            f"{docs} | {lean_cell} | {rt_cell} | {len(r['stray_elf_binaries'])} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Master Verification Audit for Waves 15-23 (Labs #64-#108) + 70-module Lean corpus."
    )
    parser.add_argument(
        "--full-lean",
        action="store_true",
        help="Run live /usr/bin/lean typechecking on all 45 Wave 15-23 proofs.lean files.",
    )
    parser.add_argument(
        "--all-70-lean",
        action="store_true",
        help="Run live /usr/bin/lean typechecking on all 70 committed proofs.lean files.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SEC,
        help="Per-file Lean timeout in seconds (default: 45).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel worker threads for live Lean verification (default: 2).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run audit without overwriting verification_report.json or SCORECARD.md.",
    )
    args = parser.parse_args()

    report = build_report(
        run_full_lean=args.full_lean,
        run_all_70_live=args.all_70_lean,
        timeout_sec=args.timeout,
        workers=max(1, args.workers),
        verbose=True,
    )

    if not args.no_write:
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        write_scorecard(report, SCORECARD_PATH)

    s = report["summary"]
    gl = report["global_lean_corpus"]
    print("\n=== WAVE 15-23 MASTER AUDIT SUMMARY ===")
    print(f"Labs audited (Waves 15-23): {s['overall_passed']}/{s['wave15_23_total_labs']} PASS ({s['overall_pass_rate_pct']:.1f}%)")
    print(
        f"Canonical v1 claim.json:    {s['canonical_v1_claim_count']}/45 "
        f"({s['total_claims_count']} claims: {s['total_promising_claims']} PROMISING, "
        f"{s['total_mixed_claims']} MIXED, {s['total_not_promising_claims']} NOT_PROMISING)"
    )
    print(
        f"SCHEMA.md v2 ledgers:       {s['valid_schema_v2_ledger_count']}/45 "
        f"({s['total_ledger_verdict_rows']} verdict rows, {s['total_ledger_graveyard_entries']} graveyard kind entries)"
    )
    print(
        f"Wave 15-23 Lean 4.36.0:     {s['wave15_23_lean_passed']}/45 PASS "
        f"(live={s['wave15_23_lean_live_checked']}/45, {s['wave15_23_lean_theorems']}t + "
        f"{s['wave15_23_lean_lemmas']}l = {s['wave15_23_lean_total_proofs']}, "
        f"{s['wave15_23_lean_sorries']} sorry, {s['wave15_23_lean_custom_axioms']} axiom)"
    )
    print(
        f"Global 70-module Lean 4:    {gl['static_passed_modules']}/{gl['total_modules']} PASS "
        f"({gl['total_theorems']}t + {gl['total_lemmas']}l = {gl['total_proofs']}, "
        f"{gl['total_sorries']} sorry, {gl['total_custom_axioms']} axiom, {gl['total_mathlib_imports']} Mathlib)"
    )
    print(f"Stray ELF binaries:         {s['stray_elf_binary_count']}")
    print(f"Total runtime:              {report['total_runtime_sec']:.2f}s")

    return 0 if (s["overall_failed"] == 0 and s["stray_elf_binary_count"] == 0 and gl["static_passed_modules"] == gl["total_modules"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
