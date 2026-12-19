#!/usr/bin/env python3
"""Deterministic independent verification audit for all 15 Wave 17-19 labs (Wave 20).

Audits all 15 research labs across Waves 17, 18, and 19:
  - Wave 17 (5 labs): fp8-fp4-attention-bwd-stability, moe-dynamic-capacity-elastic-ep,
                      speculative-kv-cache-eviction, ring-allreduce-optical-reconfig,
                      verifier-wave-15-to-16
  - Wave 18 (5 labs): triton-cutlass-autotune-pareto, cuda-graph-dynamic-shape-bucketing-optbucket,
                      zero-copy-prefix-radix-cache, heterogeneous-gpu-pipeline-sched,
                      continuous-batching-preemption-opt
  - Wave 19 (5 labs): dpo-grpo-memory-ref-free, verifiable-process-reward-pruning,
                      self-speculative-layer-skipping, diffusion-llm-parallel-decoding,
                      synthetic-curriculum-difficulty-sched

Per-lab checks:
  1. Canonical v1 `claim.json` schema validation (per `contribution.md`).
  2. Required files (`README.md`, `verify.py`, `proofs.lean`, `tests/`,
     `knowledge/ledgers/<lab>.md` with required `knowledge/SCHEMA.md` sections).
  3. Zero stray ELF binaries: runs `file` and inspects the description AFTER stripping
     the `<filename>:` prefix (preventing false positives on paths like `self-speculative-*`),
     cross-checked against `\x7fELF` magic bytes.
  4. Lean 4 compilation via `$HOME/.elan/bin/lean` (exit 0) in parallel, with comment-stripped
     verification of 0 `sorry`, 0 `import Mathlib`, and 0 custom `axiom`s.
  5. Exact counts of claims (`PROMISING` / `MIXED` / `NOT_PROMISING`), Lean 4 theorems,
     and structured graveyard entries (`- **\`kind\`:** ...`).

Writes deterministic machine-readable audit report to `verifier-wave-17-to-19/wave_17_19_audit.json`.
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

WAVE_17_LABS: Tuple[str, ...] = (
    "fp8-fp4-attention-bwd-stability",
    "moe-dynamic-capacity-elastic-ep",
    "speculative-kv-cache-eviction",
    "ring-allreduce-optical-reconfig",
    "verifier-wave-15-to-16",
)

WAVE_18_LABS: Tuple[str, ...] = (
    "triton-cutlass-autotune-pareto",
    "cuda-graph-dynamic-shape-bucketing-optbucket",
    "zero-copy-prefix-radix-cache",
    "heterogeneous-gpu-pipeline-sched",
    "continuous-batching-preemption-opt",
)

WAVE_19_LABS: Tuple[str, ...] = (
    "dpo-grpo-memory-ref-free",
    "verifiable-process-reward-pruning",
    "self-speculative-layer-skipping",
    "diffusion-llm-parallel-decoding",
    "synthetic-curriculum-difficulty-sched",
)

WAVE_MAP: Dict[str, Tuple[str, ...]] = {
    "wave_17": WAVE_17_LABS,
    "wave_18": WAVE_18_LABS,
    "wave_19": WAVE_19_LABS,
}

ALL_W17_19_LABS: Tuple[str, ...] = WAVE_17_LABS + WAVE_18_LABS + WAVE_19_LABS

VALID_VERDICTS = frozenset({"PROMISING", "MIXED", "NOT_PROMISING"})
VALID_GRAVEYARD_KINDS = frozenset(
    {
        "counterexample",
        "false_step",
        "gap",
        "known_barrier",
        "hardware_wall",
        "regime_inversion",
        "overhead_exceeds_gain",
        "other",
    }
)

REQUIRED_CLAIM_TOP_KEYS = (
    "schema_version",
    "lab",
    "audit_section",
    "verify_command",
    "exactness_contract",
    "claims",
)

REQUIRED_CLAIM_ENTRY_KEYS = ("id", "pathway", "verdict", "metric", "regime")

REQUIRED_LEDGER_HEADINGS = (
    "## Pathway Verdict Summary",
    "## Reusable Verified Primitives",
    "## Structured Graveyard / Failure Reports",
)


def resolve_lean_binary() -> str:
    """Resolve Lean 4 binary, preferring `$HOME/.elan/bin/lean`."""
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.is_file() and os.access(elan_lean, os.X_OK):
        return str(elan_lean)
    which_lean = shutil.which("lean")
    if which_lean:
        return which_lean
    raise FileNotFoundError(f"Lean 4 binary not found at {elan_lean} or on PATH.")


def strip_lean_comments(source: str) -> str:
    """Strip `--` line comments and nested `/- ... -/` block comments from Lean 4 source.

    Preserves string literals and newlines so line-anchored regexes remain accurate.
    """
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

        # Normal code state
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


def validate_claim_json(claim_path: Path, expected_lab: str) -> Dict[str, Any]:
    """Validate canonical v1 `claim.json` schema and count verdicts."""
    errors: List[str] = []
    verdict_counts = {"PROMISING": 0, "MIXED": 0, "NOT_PROMISING": 0}
    claims_count = 0

    if not claim_path.is_file():
        return {
            "valid": False,
            "errors": [f"Missing {claim_path}"],
            "claims_total": 0,
            "verdict_counts": verdict_counts,
        }

    try:
        data = json.loads(claim_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "valid": False,
            "errors": [f"JSON parse error: {exc}"],
            "claims_total": 0,
            "verdict_counts": verdict_counts,
        }

    if not isinstance(data, dict):
        errors.append("Root JSON value must be an object")
    else:
        for k in REQUIRED_CLAIM_TOP_KEYS:
            if k not in data:
                errors.append(f"Missing top-level key '{k}'")
        if data.get("schema_version") != "1.0":
            errors.append(f"Expected schema_version '1.0', got {data.get('schema_version')!r}")
        if data.get("lab") != expected_lab:
            errors.append(f"Expected lab '{expected_lab}', got {data.get('lab')!r}")
        for str_key in ("audit_section", "verify_command", "exactness_contract"):
            val = data.get(str_key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Key '{str_key}' must be a non-empty string")

        claims = data.get("claims")
        if not isinstance(claims, list) or len(claims) == 0:
            errors.append("'claims' must be a non-empty list")
        else:
            claims_count = len(claims)
            seen_ids = set()
            for idx, entry in enumerate(claims):
                if not isinstance(entry, dict):
                    errors.append(f"Claim[{idx}] is not an object")
                    continue
                for ek in REQUIRED_CLAIM_ENTRY_KEYS:
                    val = entry.get(ek)
                    if not isinstance(val, str) or not val.strip():
                        errors.append(f"Claim[{idx}] missing/empty '{ek}'")
                cid = entry.get("id")
                if isinstance(cid, str):
                    if cid in seen_ids:
                        errors.append(f"Duplicate claim id '{cid}'")
                    seen_ids.add(cid)
                verdict = entry.get("verdict")
                if verdict not in VALID_VERDICTS:
                    errors.append(f"Claim[{idx}] invalid verdict {verdict!r}")
                else:
                    verdict_counts[verdict] += 1

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "claims_total": claims_count,
        "verdict_counts": verdict_counts,
    }


def validate_ledger(ledger_path: Path) -> Dict[str, Any]:
    """Validate `knowledge/ledgers/<lab>.md` against `knowledge/SCHEMA.md` and count graveyard entries."""
    errors: List[str] = []
    if not ledger_path.is_file():
        return {"valid": False, "errors": [f"Missing ledger {ledger_path}"], "graveyard_count": 0}

    text = ledger_path.read_text(encoding="utf-8")
    for heading in REQUIRED_LEDGER_HEADINGS:
        if heading not in text:
            errors.append(f"Missing required heading '{heading}'")

    # Count structured graveyard entries in the graveyard section
    gy_idx = text.find("## Structured Graveyard / Failure Reports")
    graveyard_count = 0
    if gy_idx != -1:
        gy_section = text[gy_idx:]
        next_h2 = re.search(r"\n##\s+", gy_section[5:])
        if next_h2:
            gy_section = gy_section[: 5 + next_h2.start()]
        # Match `- **`kind`:**` or `- **kind:**` or `- `kind`:`
        kinds = re.findall(
            r"^\s*[-*]\s+(?:\*\*`?kind`?:?\*\*|`?kind`?:)\s*`?([a-z_]+)`?",
            gy_section,
            re.MULTILINE,
        )
        graveyard_count = len(kinds)
        for k in kinds:
            if k not in VALID_GRAVEYARD_KINDS:
                errors.append(f"Invalid graveyard kind '{k}'")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "graveyard_count": graveyard_count,
    }


def scan_stray_elf_binaries(lab_dir: Path) -> List[str]:
    """Check all files in `lab_dir` for ELF binaries / shared objects.

    Uses `file` and strips the `<filename>:` prefix before inspecting for `ELF` or `shared object`,
    preventing false positives on filenames containing 'elf' (e.g. `self-speculative-layer-skipping`).
    Cross-checks `\x7fELF` magic header bytes.
    """
    files = [
        p
        for p in sorted(lab_dir.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    ]
    if not files:
        return []

    stray: List[str] = []
    file_bin = shutil.which("file")
    if file_bin:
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
    else:
        for p in files:
            try:
                with p.open("rb") as fh:
                    if fh.read(4) == b"\x7fELF":
                        stray.append(str(p))
            except OSError:
                continue

    # Belt-and-suspenders magic-byte check
    for p in files:
        try:
            with p.open("rb") as fh:
                if fh.read(4) == b"\x7fELF" and str(p) not in stray:
                    stray.append(str(p))
        except OSError:
            continue

    return sorted(set(stray))


def audit_lean_file(proofs_path: Path, lean_bin: str) -> Dict[str, Any]:
    """Static comment-stripped audit + live Lean 4 compilation of `proofs.lean`."""
    if not proofs_path.is_file():
        return {
            "exists": False,
            "compiled": False,
            "returncode": -1,
            "theorem_count": 0,
            "theorems": [],
            "sorry_count": 0,
            "mathlib_count": 0,
            "axiom_count": 0,
            "compile_sec": 0.0,
            "stderr": f"Missing {proofs_path}",
        }

    raw = proofs_path.read_text(encoding="utf-8")
    stripped = strip_lean_comments(raw)

    sorry_count = len(re.findall(r"\bsorry\b", stripped))
    mathlib_count = len(re.findall(r"^\s*import\s+Mathlib\b", stripped, re.MULTILINE))
    axiom_count = len(re.findall(r"^\s*axiom\b", stripped, re.MULTILINE))
    theorems = re.findall(r"^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_'.]+)", stripped, re.MULTILINE)

    t0 = time.perf_counter()
    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0

    return {
        "exists": True,
        "compiled": proc.returncode == 0,
        "returncode": proc.returncode,
        "theorem_count": len(theorems),
        "theorems": theorems,
        "sorry_count": sorry_count,
        "mathlib_count": mathlib_count,
        "axiom_count": axiom_count,
        "compile_sec": round(dt, 3),
        "stderr": (proc.stderr or proc.stdout).strip()[:500],
    }


def audit_single_lab(repo_root: Path, lab: str, wave: str, lean_bin: str) -> Dict[str, Any]:
    """Audit a single research lab end-to-end."""
    lab_dir = repo_root / lab
    ledger_path = repo_root / "knowledge" / "ledgers" / f"{lab}.md"

    req_files = {
        "README.md": (lab_dir / "README.md").is_file(),
        "verify.py": (lab_dir / "verify.py").is_file(),
        "proofs.lean": (lab_dir / "proofs.lean").is_file(),
        "claim.json": (lab_dir / "claim.json").is_file(),
        "tests_dir": (lab_dir / "tests").is_dir()
        and any((lab_dir / "tests").glob("test_*.py")),
        "ledger_md": ledger_path.is_file(),
    }
    files_valid = all(req_files.values())

    claim_res = validate_claim_json(lab_dir / "claim.json", expected_lab=lab)
    ledger_res = validate_ledger(ledger_path)
    stray_elfs = scan_stray_elf_binaries(lab_dir) if lab_dir.is_dir() else []
    lean_res = audit_lean_file(lab_dir / "proofs.lean", lean_bin=lean_bin)

    passed = (
        files_valid
        and claim_res["valid"]
        and ledger_res["valid"]
        and len(stray_elfs) == 0
        and lean_res["compiled"]
        and lean_res["sorry_count"] == 0
        and lean_res["mathlib_count"] == 0
        and lean_res["axiom_count"] == 0
        and lean_res["theorem_count"] > 0
    )

    return {
        "lab": lab,
        "wave": wave,
        "passed": passed,
        "files_valid": files_valid,
        "required_files": req_files,
        "claim_schema_valid": claim_res["valid"],
        "claim_schema_errors": claim_res["errors"],
        "claims_total": claim_res["claims_total"],
        "verdict_counts": claim_res["verdict_counts"],
        "ledger_valid": ledger_res["valid"],
        "ledger_errors": ledger_res["errors"],
        "graveyard_count": ledger_res["graveyard_count"],
        "stray_elf_count": len(stray_elfs),
        "stray_elf_files": stray_elfs,
        "lean": lean_res,
    }


def run_wave_17_19_audit(
    repo_root: Optional[Path] = None,
    write_json: bool = True,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Run deterministic parallel audit of all 15 Wave 17-19 labs."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    lean_bin = resolve_lean_binary()
    t0 = time.perf_counter()

    tasks: List[Tuple[str, str]] = []
    for wave_name, labs in WAVE_MAP.items():
        for lab in labs:
            tasks.append((wave_name, lab))

    results_by_lab: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_lab = {
            pool.submit(audit_single_lab, repo_root, lab, wave_name, lean_bin): lab
            for wave_name, lab in tasks
        }
        for fut in concurrent.futures.as_completed(fut_to_lab):
            lab = fut_to_lab[fut]
            results_by_lab[lab] = fut.result()

    # Deterministic canonical ordering
    ordered_labs = [results_by_lab[lab] for _, lab in tasks]

    # Per-wave and grand-total rollups
    wave_summaries: Dict[str, Dict[str, int]] = {}
    grand = {
        "labs_total": len(ordered_labs),
        "labs_passed": 0,
        "claims_total": 0,
        "PROMISING": 0,
        "MIXED": 0,
        "NOT_PROMISING": 0,
        "lean_theorems_total": 0,
        "lean_sorry_total": 0,
        "lean_mathlib_total": 0,
        "lean_axiom_total": 0,
        "stray_elf_total": 0,
        "graveyard_total": 0,
    }

    for wave_name, labs in WAVE_MAP.items():
        ws = {
            "labs_total": len(labs),
            "labs_passed": 0,
            "claims_total": 0,
            "PROMISING": 0,
            "MIXED": 0,
            "NOT_PROMISING": 0,
            "lean_theorems_total": 0,
            "graveyard_total": 0,
            "stray_elf_total": 0,
        }
        for lab in labs:
            r = results_by_lab[lab]
            if r["passed"]:
                ws["labs_passed"] += 1
                grand["labs_passed"] += 1
            ws["claims_total"] += r["claims_total"]
            grand["claims_total"] += r["claims_total"]
            for v in ("PROMISING", "MIXED", "NOT_PROMISING"):
                ws[v] += r["verdict_counts"][v]
                grand[v] += r["verdict_counts"][v]
            ws["lean_theorems_total"] += r["lean"]["theorem_count"]
            grand["lean_theorems_total"] += r["lean"]["theorem_count"]
            grand["lean_sorry_total"] += r["lean"]["sorry_count"]
            grand["lean_mathlib_total"] += r["lean"]["mathlib_count"]
            grand["lean_axiom_total"] += r["lean"]["axiom_count"]
            ws["graveyard_total"] += r["graveyard_count"]
            grand["graveyard_total"] += r["graveyard_count"]
            ws["stray_elf_total"] += r["stray_elf_count"]
            grand["stray_elf_total"] += r["stray_elf_count"]
        wave_summaries[wave_name] = ws

    elapsed = round(time.perf_counter() - t0, 3)

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "verifier_lab": "verifier-wave-17-to-19",
        "audit_scope": "Waves 17-19 (15 Labs)",
        "lean_binary": lean_bin,
        "elapsed_sec": elapsed,
        "all_passed": grand["labs_passed"] == grand["labs_total"],
        "wave_summaries": wave_summaries,
        "grand_totals": grand,
        "labs": ordered_labs,
    }

    if write_json:
        out_path = Path(__file__).resolve().parent / "wave_17_19_audit.json"
        out_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    return report


def main() -> int:
    report = run_wave_17_19_audit(write_json=True)
    gt = report["grand_totals"]
    print(
        f"Wave 17-19 Audit: {gt['labs_passed']}/{gt['labs_total']} labs PASS "
        f"({report['elapsed_sec']:.2f}s)"
    )
    for wn, ws in report["wave_summaries"].items():
        print(
            f"  {wn}: {ws['labs_passed']}/{ws['labs_total']} PASS | "
            f"claims={ws['claims_total']} (P={ws['PROMISING']}, M={ws['MIXED']}, NP={ws['NOT_PROMISING']}) | "
            f"theorems={ws['lean_theorems_total']} | graveyard={ws['graveyard_total']} | elf={ws['stray_elf_total']}"
        )
    print(
        f"  GRAND TOTAL: {gt['claims_total']} claims "
        f"(PROMISING={gt['PROMISING']}, MIXED={gt['MIXED']}, NOT_PROMISING={gt['NOT_PROMISING']}), "
        f"{gt['lean_theorems_total']} Lean 4 theorems, {gt['graveyard_total']} graveyard entries, "
        f"{gt['stray_elf_total']} stray ELFs"
    )
    for r in report["labs"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [{status}] {r['wave']} | {r['lab']:38s} | "
            f"claims={r['claims_total']:2d} (P={r['verdict_counts']['PROMISING']},M={r['verdict_counts']['MIXED']},NP={r['verdict_counts']['NOT_PROMISING']}) | "
            f"lean={r['lean']['theorem_count']:2d} thms ({r['lean']['compile_sec']:.2f}s) | "
            f"gy={r['graveyard_count']:2d} | elf={r['stray_elf_count']}"
        )
        if not r["passed"]:
            print(f"         errors: files={r['required_files']} claim={r['claim_schema_errors']} ledger={r['ledger_errors']} lean_rc={r['lean']['returncode']} sorry={r['lean']['sorry_count']} mathlib={r['lean']['mathlib_count']} ax={r['lean']['axiom_count']} elf={r['stray_elf_files']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
