#!/usr/bin/env python3
"""Deterministic independent verification audit for Wave 15-16 labs (Wave 17).

Audits all 10 Wave 15-16 research labs in `optimisation-overload`:
  - Wave 15: hybrid-microscale-fp4-e5m2, blackwell-tmem-megakernel-parity,
             subquad-blocksparse-crossover, soap-t24-scale-invariance,
             byzantine-geo-wan-diloco
  - Wave 16: cxl-kv-survival-prefetch, lean4-ieee754-fp-bounds-dyadic,
             online-crc-agent-drift, async-rlvr-importance-clip,
             unified-multimodal-blt-mimi

Checks per lab:
  1. Canonical v1 `claim.json` schema validation (per `contribution.md`).
  2. Required files (`README.md`, `verify.py`, `proofs.lean`, `tests/`,
     `knowledge/ledgers/<lab>.md` with required `knowledge/SCHEMA.md` sections).
  3. Zero stray ELF binaries (`\x7fELF` header scan).
  4. Lean 4 compilation via `$HOME/.elan/bin/lean` (exit code 0) with comment-stripped
     verification of 0 `sorry`, 0 `import Mathlib`, and 0 custom `axiom`s.
  5. Exact counts of claims (`PROMISING` / `MIXED` / `NOT_PROMISING`), Lean 4
     theorems, and structured graveyard entries.

Writes machine-readable summary to `verifier-wave-15-to-16/wave_15_16_audit.json`.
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

WAVE_15_LABS: Tuple[str, ...] = (
    "hybrid-microscale-fp4-e5m2",
    "blackwell-tmem-megakernel-parity",
    "subquad-blocksparse-crossover",
    "soap-t24-scale-invariance",
    "byzantine-geo-wan-diloco",
)

WAVE_16_LABS: Tuple[str, ...] = (
    "cxl-kv-survival-prefetch",
    "lean4-ieee754-fp-bounds-dyadic",
    "online-crc-agent-drift",
    "async-rlvr-importance-clip",
    "unified-multimodal-blt-mimi",
)

ALL_W15_16_LABS: Tuple[str, ...] = WAVE_15_LABS + WAVE_16_LABS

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
    raise FileNotFoundError(
        f"Lean 4 binary not found at {elan_lean} or on PATH."
    )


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
            if source[i : i + 2] == "/-":
                block_depth += 1
                i += 2
            elif source[i : i + 2] == "-/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif source[i : i + 2] == "/-":
            block_depth = 1
            i += 2
        elif source[i : i + 2] == "--":
            while i < n and source[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def analyze_lean_source(source: str) -> Dict[str, Any]:
    """Statically analyze comment-stripped Lean 4 source for theorems and hygiene."""
    stripped = strip_lean_comments(source)
    theorem_names = re.findall(
        r"^\s*(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+)?(?:noncomputable\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_'\.]+)",
        stripped,
        re.MULTILINE,
    )
    sorry_matches = re.findall(r"\bsorry\b", stripped)
    mathlib_matches = re.findall(r"^\s*import\s+Mathlib(?:\.|\b)", stripped, re.MULTILINE)
    axiom_matches = re.findall(
        r"^\s*(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+)?axiom\s+([A-Za-z0-9_'\.]+)",
        stripped,
        re.MULTILINE,
    )
    return {
        "theorem_count": len(theorem_names),
        "theorem_names": theorem_names,
        "sorry_count": len(sorry_matches),
        "mathlib_import_count": len(mathlib_matches),
        "custom_axiom_count": len(axiom_matches),
        "custom_axioms": axiom_matches,
    }


def check_lean_file(lean_path: Path, lean_bin: str, timeout_s: float = 30.0) -> Dict[str, Any]:
    """Compile a Lean 4 file and verify zero sorry, zero Mathlib, zero custom axioms."""
    if not lean_path.is_file():
        return {
            "exists": False,
            "compile_pass": False,
            "returncode": -1,
            "elapsed_s": 0.0,
            "theorem_count": 0,
            "theorem_names": [],
            "sorry_count": 0,
            "mathlib_import_count": 0,
            "custom_axiom_count": 0,
            "custom_axioms": [],
            "hygiene_pass": False,
            "pass": False,
            "stderr": f"Missing file: {lean_path}",
        }

    source = lean_path.read_text(encoding="utf-8")
    static = analyze_lean_source(source)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [lean_bin, str(lean_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        rc = proc.returncode
        stderr = proc.stderr.strip()
    except subprocess.TimeoutExpired:
        rc = 124
        stderr = f"Timed out after {timeout_s:.1f}s"
    elapsed = round(time.perf_counter() - t0, 4)

    compile_pass = rc == 0
    hygiene_pass = (
        static["sorry_count"] == 0
        and static["mathlib_import_count"] == 0
        and static["custom_axiom_count"] == 0
        and static["theorem_count"] > 0
    )
    return {
        "exists": True,
        "compile_pass": compile_pass,
        "returncode": rc,
        "elapsed_s": elapsed,
        "theorem_count": static["theorem_count"],
        "theorem_names": static["theorem_names"],
        "sorry_count": static["sorry_count"],
        "mathlib_import_count": static["mathlib_import_count"],
        "custom_axiom_count": static["custom_axiom_count"],
        "custom_axioms": static["custom_axioms"],
        "hygiene_pass": hygiene_pass,
        "pass": compile_pass and hygiene_pass,
        "stderr": stderr,
    }


def validate_claim_json(claim_path: Path, expected_lab: str) -> Dict[str, Any]:
    """Validate `claim.json` against canonical v1 schema in `contribution.md`."""
    errors: List[str] = []
    verdict_counts = {"PROMISING": 0, "MIXED": 0, "NOT_PROMISING": 0}
    total_claims = 0
    audit_section = ""

    if not claim_path.is_file():
        return {
            "exists": False,
            "valid": False,
            "errors": [f"Missing {claim_path}"],
            "audit_section": "",
            "total_claims": 0,
            "verdict_counts": verdict_counts,
        }

    try:
        data = json.loads(claim_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "exists": True,
            "valid": False,
            "errors": [f"Invalid JSON: {exc}"],
            "audit_section": "",
            "total_claims": 0,
            "verdict_counts": verdict_counts,
        }

    if not isinstance(data, dict):
        errors.append("Root JSON value must be an object.")
    else:
        for key in REQUIRED_CLAIM_TOP_KEYS:
            if key not in data:
                errors.append(f"Missing top-level key: {key}")

        if data.get("schema_version") != "1.0":
            errors.append(
                f"Expected schema_version == '1.0', got {data.get('schema_version')!r}"
            )
        if data.get("lab") != expected_lab:
            errors.append(
                f"Expected lab == {expected_lab!r}, got {data.get('lab')!r}"
            )
        for str_key in ("audit_section", "verify_command", "exactness_contract"):
            val = data.get(str_key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Key {str_key!r} must be a non-empty string.")
        audit_section = str(data.get("audit_section", ""))

        claims = data.get("claims")
        if not isinstance(claims, list) or len(claims) == 0:
            errors.append("Key 'claims' must be a non-empty list.")
        else:
            seen_ids = set()
            for idx, entry in enumerate(claims):
                if not isinstance(entry, dict):
                    errors.append(f"claims[{idx}] must be an object.")
                    continue
                for ek in REQUIRED_CLAIM_ENTRY_KEYS:
                    val = entry.get(ek)
                    if not isinstance(val, str) or not val.strip():
                        errors.append(f"claims[{idx}].{ek} must be a non-empty string.")
                cid = entry.get("id")
                if isinstance(cid, str):
                    if cid in seen_ids:
                        errors.append(f"Duplicate claim id: {cid!r}")
                    seen_ids.add(cid)
                verdict = entry.get("verdict")
                if verdict not in VALID_VERDICTS:
                    errors.append(
                        f"claims[{idx}].verdict {verdict!r} not in {sorted(VALID_VERDICTS)}"
                    )
                else:
                    verdict_counts[verdict] += 1
                    total_claims += 1

    return {
        "exists": True,
        "valid": len(errors) == 0,
        "errors": errors,
        "audit_section": audit_section,
        "total_claims": total_claims,
        "verdict_counts": verdict_counts,
    }


def scan_stray_elf_binaries(lab_dir: Path) -> List[str]:
    """Recursively scan `lab_dir` for any regular file starting with ELF magic bytes."""
    elfs: List[str] = []
    if not lab_dir.is_dir():
        return elfs
    for root, dirs, files in os.walk(lab_dir):
        dirs.sort()
        for fname in sorted(files):
            fpath = Path(root) / fname
            if fpath.is_file() and not fpath.is_symlink():
                try:
                    with fpath.open("rb") as fh:
                        if fh.read(4) == b"\x7fELF":
                            elfs.append(str(fpath.relative_to(lab_dir)))
                except OSError:
                    continue
    return elfs


def validate_ledger(ledger_path: Path) -> Dict[str, Any]:
    """Validate `knowledge/ledgers/<lab>.md` against `knowledge/SCHEMA.md` and count graveyard entries."""
    errors: List[str] = []
    if not ledger_path.is_file():
        return {
            "exists": False,
            "valid": False,
            "errors": [f"Missing ledger: {ledger_path}"],
            "graveyard_count": 0,
            "graveyard_kinds": [],
        }

    text = ledger_path.read_text(encoding="utf-8")
    for heading in REQUIRED_LEDGER_HEADINGS:
        if heading not in text:
            errors.append(f"Missing required ledger heading: {heading}")

    # Extract Structured Graveyard section up to next level-2 heading
    m = re.search(r"##\s+Structured Graveyard[^\n]*\n(.*?)(?=\n##\s+|\Z)", text, re.DOTALL)
    gy_section = m.group(1) if m else ""
    kinds = re.findall(r"\*\*`kind`:?\*\*:?\s*`([a-z_]+)`", gy_section)
    if not kinds:
        kinds = re.findall(r"`kind`:?\s*`([a-z_]+)`", gy_section)

    invalid_kinds = [k for k in kinds if k not in VALID_GRAVEYARD_KINDS]
    if invalid_kinds:
        errors.append(f"Invalid graveyard kinds: {invalid_kinds}")
    if len(kinds) == 0:
        errors.append("Expected at least 1 structured graveyard entry with `kind`.")

    return {
        "exists": True,
        "valid": len(errors) == 0,
        "errors": errors,
        "graveyard_count": len(kinds),
        "graveyard_kinds": kinds,
    }


def check_required_files(repo_root: Path, lab: str) -> Dict[str, Any]:
    """Check required lab files: README.md, verify.py, proofs.lean, tests/, ledger."""
    lab_dir = repo_root / lab
    tests_dir = lab_dir / "tests"
    test_files = (
        sorted(p.name for p in tests_dir.glob("test_*.py"))
        if tests_dir.is_dir()
        else []
    )
    checks = {
        "README.md": (lab_dir / "README.md").is_file(),
        "verify.py": (lab_dir / "verify.py").is_file(),
        "proofs.lean": (lab_dir / "proofs.lean").is_file(),
        "claim.json": (lab_dir / "claim.json").is_file(),
        "tests_dir": tests_dir.is_dir() and len(test_files) > 0,
        "ledger": (repo_root / "knowledge" / "ledgers" / f"{lab}.md").is_file(),
    }
    missing = [k for k, ok in checks.items() if not ok]
    return {
        "checks": checks,
        "test_files": test_files,
        "missing": missing,
        "pass": len(missing) == 0,
    }


def audit_single_lab(
    repo_root: Path, lab: str, wave: int, lean_bin: str
) -> Dict[str, Any]:
    """Run all deterministic audit gates for a single lab."""
    lab_dir = repo_root / lab
    req_files = check_required_files(repo_root, lab)
    claim_res = validate_claim_json(lab_dir / "claim.json", lab)
    ledger_res = validate_ledger(repo_root / "knowledge" / "ledgers" / f"{lab}.md")
    elf_binaries = scan_stray_elf_binaries(lab_dir)
    lean_res = check_lean_file(lab_dir / "proofs.lean", lean_bin)

    lab_pass = (
        req_files["pass"]
        and claim_res["valid"]
        and ledger_res["valid"]
        and len(elf_binaries) == 0
        and lean_res["pass"]
    )
    return {
        "lab": lab,
        "wave": wave,
        "pass": lab_pass,
        "required_files": req_files,
        "claim_json": claim_res,
        "ledger": ledger_res,
        "stray_elf_binaries": elf_binaries,
        "lean4": lean_res,
    }


def run_wave_15_16_audit(
    repo_root: Optional[Path] = None,
    output_json: Optional[Path] = None,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Run the full independent audit across all 10 Wave 15-16 labs."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent
    lean_bin = resolve_lean_binary()

    t0 = time.perf_counter()
    lab_specs = [(lab, 15) for lab in WAVE_15_LABS] + [(lab, 16) for lab in WAVE_16_LABS]

    results_by_lab: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_lab = {
            pool.submit(audit_single_lab, repo_root, lab, wave, lean_bin): lab
            for lab, wave in lab_specs
        }
        for fut in concurrent.futures.as_completed(fut_to_lab):
            res = fut.result()
            results_by_lab[res["lab"]] = res

    ordered_results = [results_by_lab[lab] for lab in ALL_W15_16_LABS]
    total_elapsed = round(time.perf_counter() - t0, 4)

    def summarize_subset(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        verdicts = {"PROMISING": 0, "MIXED": 0, "NOT_PROMISING": 0}
        for it in items:
            vc = it["claim_json"]["verdict_counts"]
            for k in verdicts:
                verdicts[k] += vc[k]
        return {
            "labs_total": len(items),
            "labs_passed": sum(1 for it in items if it["pass"]),
            "claim_json_valid": sum(1 for it in items if it["claim_json"]["valid"]),
            "required_files_passed": sum(1 for it in items if it["required_files"]["pass"]),
            "ledgers_valid": sum(1 for it in items if it["ledger"]["valid"]),
            "lean_passed": sum(1 for it in items if it["lean4"]["pass"]),
            "total_stray_elf_binaries": sum(len(it["stray_elf_binaries"]) for it in items),
            "total_lean_theorems": sum(it["lean4"]["theorem_count"] for it in items),
            "total_lean_sorries": sum(it["lean4"]["sorry_count"] for it in items),
            "total_lean_mathlib_imports": sum(
                it["lean4"]["mathlib_import_count"] for it in items
            ),
            "total_lean_custom_axioms": sum(
                it["lean4"]["custom_axiom_count"] for it in items
            ),
            "total_claims": sum(verdicts.values()),
            "claims_by_verdict": verdicts,
            "total_graveyard_entries": sum(it["ledger"]["graveyard_count"] for it in items),
        }

    w15_items = [r for r in ordered_results if r["wave"] == 15]
    w16_items = [r for r in ordered_results if r["wave"] == 16]
    overall = summarize_subset(ordered_results)

    lean_ver_proc = subprocess.run([lean_bin, "--version"], capture_output=True, text=True)
    lean_version = lean_ver_proc.stdout.strip() if lean_ver_proc.returncode == 0 else "unknown"

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "verifier_lab": "verifier-wave-15-to-16",
        "wave": 17,
        "audited_waves": [15, 16],
        "lean_version": lean_version,
        "elapsed_s": total_elapsed,
        "all_passed": overall["labs_passed"] == overall["labs_total"],
        "summary": overall,
        "wave_breakdown": {
            "wave_15": summarize_subset(w15_items),
            "wave_16": summarize_subset(w16_items),
        },
        "composition_guardrails": [
            {
                "id": "C19",
                "pair": "HybMicro-FP4 x SupportLock-SOAP-T24",
                "status": "SYNERGY_WITH_GUARDRAIL",
                "mechanism": (
                    "HybMicro-FP4 cuts backward gradient underflow 65.4x (30.40% -> 0.47%) "
                    "using FP8-E5M2 B=16 + online 2D-WHT + unbiased SR, while SupportLock-SOAP-T24 "
                    "uses Block-1024 Kronecker preconditioning + DD-T24 support locking. "
                    "Guardrail: never feed deterministic RTNE FP4 gradients (100% bias below 0.25*scale) "
                    "or unregularized eps=0 Kronecker blocks into SOAP eigen-refreshes, and keep Kronecker "
                    "factors in FP32/BF16 with eps>=1e-6 while gating T24 flip rate <= 2.60%/step."
                ),
            },
            {
                "id": "C20",
                "pair": "TMEM-Fuse-Mega x TC-RoPE-BlockFMM",
                "status": "SYNERGY_WITH_GUARDRAIL",
                "mechanism": (
                    "TMEM-Fuse-Mega eliminates Hopper Collision C1 on Blackwell via 2-stage TMEM "
                    "offload (224 KB <= 256 KB) + asymmetric setmaxnreg (312 equiv regs/thread) + "
                    "AdaSplit-KV, while TC-RoPE-BlockFMM achieves L*=889 B200 crossover using 64x64/128x64 "
                    "WGMMA tiles. Guardrail: never fuse a 3rd TMEM accumulator stage (336 KB > 256 KB "
                    "causes 28-reg RF spill) or unaligned 16x16 micro-blocks (93.75% WGMMA padding waste), "
                    "and disable sparse pruning on flat-spectrum attention (H/ln(L) >= 0.99) or L <= 256."
                ),
            },
            {
                "id": "C21",
                "pair": "ByzGuard-DelayDiLoCo x disconnect_prob",
                "status": "DESTRUCTIVE_COLLISION_WITHOUT_QUORUM_GATE",
                "mechanism": (
                    "ByzGuard-DelayDiLoCo tolerates nominal f/n=0.25 Byzantine workers with tau=4 "
                    "staleness (loss 0.0451, byz_rep=0.000, 89.1% WAN hiding). However, under "
                    "disconnect_prob=0.20 random worker drops, intermittent honest dropouts shrink "
                    "active quorum m_act so effective f_act/m_act spikes >= 0.50, flipping the "
                    "round-3 anchor (byz_rep=1.000). Guardrail: enforce active quorum gate "
                    "m_act > 2*f_max + margin before updating reputation EMAs."
                ),
            },
            {
                "id": "C22",
                "pair": "ClipIS-AsyncRLVR x Online-ACD-CRC",
                "status": "SYNERGY_WITH_GUARDRAIL",
                "mechanism": (
                    "ClipIS-AsyncRLVR stabilizes tau=4..8 async rollouts (0.898-0.930 Pass@1) via "
                    "dual-clipped IS (eps_hi in [0.12, 0.25]) + ESS staleness gating, while "
                    "Online-ACD-CRC bounds agentic drift risk (E[R]<=0.0522, 6.3x-7.8x lower peak "
                    "risk vs Periodic-500). Guardrail: high async RLVR policy lag or delayed verifier "
                    "feedback (delay >= 50 steps) breaks Online-ACD-CRC bursty peak risk (0.090 -> "
                    "0.250..0.535); bind draft/verifier sync cadence k <= 2 and feedback delay < 50."
                ),
            },
        ],
        "labs": ordered_results,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(report, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )

    return report


def main() -> int:
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    out_path = here / "wave_15_16_audit.json"
    report = run_wave_15_16_audit(repo_root=repo_root, output_json=out_path)
    s = report["summary"]
    print(
        f"Wave 15-16 Independent Audit: {s['labs_passed']}/{s['labs_total']} PASS "
        f"in {report['elapsed_s']:.2f}s"
    )
    print(
        f"  Claims: {s['total_claims']} total "
        f"(PROMISING={s['claims_by_verdict']['PROMISING']}, "
        f"MIXED={s['claims_by_verdict']['MIXED']}, "
        f"NOT_PROMISING={s['claims_by_verdict']['NOT_PROMISING']})"
    )
    print(
        f"  Lean 4: {s['lean_passed']}/{s['labs_total']} PASS | "
        f"{s['total_lean_theorems']} theorems | "
        f"{s['total_lean_sorries']} sorry | "
        f"{s['total_lean_mathlib_imports']} Mathlib | "
        f"{s['total_lean_custom_axioms']} custom axioms"
    )
    print(
        f"  Ledgers: {s['ledgers_valid']}/{s['labs_total']} valid | "
        f"{s['total_graveyard_entries']} graveyard entries | "
        f"{s['total_stray_elf_binaries']} stray ELF binaries"
    )
    print(f"  Saved report -> {out_path}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
