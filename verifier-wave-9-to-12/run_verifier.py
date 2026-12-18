#!/usr/bin/env python3
"""Independent Verification Harness for Waves 9-12 (19 Labs + 15 Lean 4.36.0 Proof Files).

For each of the 19 target labs in Waves 9-12:
  1. Validates claim.json against canonical v1 schema (contribution.md) and tracks
     strict canonical v1 vs Wave-9 legacy dialect + graveyard coverage.
  2. Validates knowledge/ledgers/<slug>.md exists and contains structured verdict
     sections and graveyard entries.
  3. Runs `python3 <slug>/verify.py` in an isolated subprocess with timeout guard.
  4. Runs `pytest -q <slug>/tests` (or `pytest -q <slug>`) in an isolated subprocess.
  5. For all 15 Wave 10-12 labs with `proofs.lean`: runs `/usr/bin/lean <slug>/proofs.lean`,
     verifies exit code 0, strips `--` and nested `/- ... -/` comments, counts declared
     theorems/lemmas, and verifies 0 active `sorry` and 0 custom `axiom` tokens.
  6. Scans all 19 lab directories for stray compiled ELF binaries (`\x7fELF` + `file`).

Writes machine-readable results to `verifier-wave-9-to-12/verification_report.json`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "verification_report.json"

DEFAULT_TIMEOUT_SEC = 90
LEAN_BIN = "/usr/bin/lean" if Path("/usr/bin/lean").is_file() else (shutil.which("lean") or "lean")

TARGET_LABS: list[dict[str, Any]] = [
    # Wave 9 (4 labs)
    {"wave": 9, "slug": "tool-graph-parallel-sched", "expect_lean": False},
    {"wave": 9, "slug": "neural-pde-operator-lab", "expect_lean": False},
    {"wave": 9, "slug": "fsm-cfg-constrained-overhead", "expect_lean": False},
    {"wave": 9, "slug": "multi-agent-routing-cascades", "expect_lean": False},
    # Wave 10 (5 Loop-2 + Lean 4 labs)
    {"wave": 10, "slug": "diloco-demo-comms", "expect_lean": True},
    {"wave": 10, "slug": "dvfs-energy-pareto", "expect_lean": True},
    {"wave": 10, "slug": "rabitq-seismic-retrieval", "expect_lean": True},
    {"wave": 10, "slug": "vlm-token-pruning-lab", "expect_lean": True},
    {"wave": 10, "slug": "mla-nsa-attention-lab", "expect_lean": True},
    # Wave 11 (5 Systems + Lean 4 labs)
    {"wave": 11, "slug": "cuda-persistent-warp-spec", "expect_lean": True},
    {"wave": 11, "slug": "kv-tiering-cxl-nvme", "expect_lean": True},
    {"wave": 11, "slug": "zero-fsdp-comm-overlap", "expect_lean": True},
    {"wave": 11, "slug": "lora-multi-tenant-serving", "expect_lean": True},
    {"wave": 11, "slug": "quantized-comm-collectives", "expect_lean": True},
    # Wave 12 (5 Math/Algo + Lean 4 labs)
    {"wave": 12, "slug": "fast-matmul-practical-crossover", "expect_lean": True},
    {"wave": 12, "slug": "subquadratic-kernel-attn", "expect_lean": True},
    {"wave": 12, "slug": "optimal-transport-routing", "expect_lean": True},
    {"wave": 12, "slug": "second-order-kfac-shampoo", "expect_lean": True},
    {"wave": 12, "slug": "sparse-training-rigl-24", "expect_lean": True},
]

# Canonical v1 schema keys per contribution.md Section 3
CANONICAL_V1_KEYS = {
    "schema_version",
    "lab",
    "audit_section",
    "verify_command",
    "exactness_contract",
    "claims",
}


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 line comments (`-- ...`) and nested block comments (`/- ... -/`).

    Preserves string literals so comment tokens inside strings do not confuse stripping.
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


def audit_lean_file(lean_path: Path, timeout_sec: int) -> dict[str, Any]:
    """Run Lean 4 typechecker and statically audit theorem count, sorry, and custom axioms."""
    if not lean_path.is_file():
        return {
            "present": False,
            "exit_code": None,
            "runtime_sec": 0.0,
            "passed": False,
            "theorem_count": 0,
            "lemma_count": 0,
            "total_proofs": 0,
            "sorry_count": 0,
            "axiom_count": 0,
            "error": "missing_proofs_lean",
        }

    raw = lean_path.read_text(encoding="utf-8")
    stripped = strip_lean_comments(raw)

    theorems = re.findall(r"(?m)^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z_][A-Za-z0-9_']*)", stripped)
    lemmas = re.findall(r"(?m)^\s*(?:private\s+|protected\s+)?lemma\s+([A-Za-z_][A-Za-z0-9_']*)", stripped)
    sorries = re.findall(r"\bsorry\b", stripped)
    axioms = re.findall(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\s+([A-Za-z_][A-Za-z0-9_']*)", stripped)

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
        exit_code: int | None = proc.returncode
        timed_out = False
        stderr_tail = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()][-6:]
    except subprocess.TimeoutExpired:
        runtime = round(time.perf_counter() - t0, 3)
        exit_code = None
        timed_out = True
        stderr_tail = [f"TIMEOUT after {timeout_sec}s"]

    passed = (
        not timed_out
        and exit_code == 0
        and len(sorries) == 0
        and len(axioms) == 0
        and (len(theorems) + len(lemmas)) > 0
    )
    return {
        "present": True,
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
        "output_tail": stderr_tail,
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
    """Validate claim.json against canonical v1 schema (contribution.md) + graveyard coverage."""
    res: dict[str, Any] = {
        "present": claim_path.is_file(),
        "valid_json": False,
        "canonical_v1_complete": False,
        "semantically_complete": False,
        "schema_dialect": "missing",
        "missing_canonical_v1_keys": sorted(CANONICAL_V1_KEYS),
        "total_claims_count": 0,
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
    keys = set(data.keys())
    missing_v1 = sorted(CANONICAL_V1_KEYS - keys)
    res["missing_canonical_v1_keys"] = missing_v1
    res["canonical_v1_complete"] = len(missing_v1) == 0

    declared_id = data.get("lab") or data.get("problem_slug")
    if declared_id and declared_id != slug:
        res["flags"].append(f"lab_id_mismatch:{declared_id}!={slug}")

    has_cmd = bool(data.get("verify_command") or data.get("verification_command") or data.get("verification_commands"))
    has_claims = bool(data.get("claims") or data.get("verified_claims") or data.get("verified_metrics"))
    res["semantically_complete"] = bool(declared_id) and has_cmd and has_claims

    claims_list = data.get("claims")
    np_count = 0
    if isinstance(claims_list, list):
        res["total_claims_count"] = len(claims_list)
        for item in claims_list:
            if isinstance(item, dict):
                v = str(item.get("verdict", "")).strip().upper().replace(" ", "_")
                if v == "NOT_PROMISING":
                    np_count += 1
    elif isinstance(data.get("verified_claims"), dict):
        vc = data["verified_claims"]
        res["total_claims_count"] = len(vc)
        np_count += sum(1 for k in vc if "dead_end" in k.lower() or "falsified" in k.lower() or "failure" in k.lower())
    elif isinstance(data.get("verified_metrics"), dict):
        res["total_claims_count"] = len(data["verified_metrics"])

    if isinstance(data.get("not_promising"), list):
        np_count = max(np_count, len(data["not_promising"]))
    if isinstance(data.get("dead_ends_falsified"), list):
        np_count = max(np_count, len(data["dead_ends_falsified"]))

    res["not_promising_count"] = np_count

    if res["canonical_v1_complete"]:
        res["schema_dialect"] = "canonical_v1"
        if np_count == 0:
            res["flags"].append("no_not_promising_entries_in_claim_json")
    else:
        res["schema_dialect"] = "wave9_legacy_variant"
        res["flags"].append(f"legacy_claim_dialect_missing:{','.join(missing_v1)}")

    return res


def validate_ledger(ledger_path: Path) -> dict[str, Any]:
    """Validate knowledge/ledgers/<slug>.md exists and follows knowledge/SCHEMA.md."""
    if not ledger_path.is_file():
        return {
            "present": False,
            "has_verdict_summary": False,
            "has_primitives": False,
            "has_graveyard": False,
            "graveyard_kind_entries": 0,
            "not_promising_tags": 0,
            "valid": False,
        }
    text = ledger_path.read_text(encoding="utf-8")
    has_summary = "## Pathway Verdict Summary" in text
    has_prim = "## Reusable Verified Primitives" in text
    has_grave = "## Structured Graveyard" in text
    kind_entries = len(re.findall(r"\*\*`kind`:\*\*|\*\*kind:\*\*|`kind`:", text))
    np_tags = len(re.findall(r"\[NOT PROMISING\]", text))
    valid = has_summary and has_prim and has_grave and kind_entries > 0
    return {
        "present": True,
        "has_verdict_summary": has_summary,
        "has_primitives": has_prim,
        "has_graveyard": has_grave,
        "graveyard_kind_entries": kind_entries,
        "not_promising_tags": np_tags,
        "valid": valid,
    }


def run_subprocess(cmd: list[str], cwd: Path, timeout_sec: int, lab_dir: Path) -> dict[str, Any]:
    """Execute a subprocess with clean PYTHONPATH and timeout guard."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{lab_dir}:{REPO_ROOT}:{existing_pp}" if existing_pp else f"{lab_dir}:{REPO_ROOT}"

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
        runtime = round(time.perf_counter() - t0, 3)
        combined = proc.stdout + "\n" + proc.stderr
        tail = [ln for ln in combined.splitlines() if ln.strip()][-6:]
        return {
            "cmd": " ".join(cmd),
            "exit_code": proc.returncode,
            "timed_out": False,
            "runtime_sec": runtime,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "output_tail": tail,
        }
    except subprocess.TimeoutExpired as exc:
        runtime = round(time.perf_counter() - t0, 3)
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        tail = [ln for ln in (out + "\n" + err).splitlines() if ln.strip()][-6:]
        return {
            "cmd": " ".join(cmd),
            "exit_code": None,
            "timed_out": True,
            "runtime_sec": runtime,
            "stdout": out,
            "stderr": err,
            "output_tail": tail,
        }


def parse_pytest_counts(stdout: str, stderr: str) -> dict[str, int]:
    combined = stdout + "\n" + stderr
    m_pass = re.findall(r"(\d+)\s+passed", combined)
    m_fail = re.findall(r"(\d+)\s+failed", combined)
    m_err = re.findall(r"(\d+)\s+error", combined)
    return {
        "passed": int(m_pass[-1]) if m_pass else 0,
        "failed": int(m_fail[-1]) if m_fail else 0,
        "errors": int(m_err[-1]) if m_err else 0,
    }


def verify_single_lab(entry: dict[str, Any], timeout_sec: int) -> dict[str, Any]:
    slug = entry["slug"]
    wave = entry["wave"]
    expect_lean = entry["expect_lean"]
    lab_dir = REPO_ROOT / slug
    ledger_path = REPO_ROOT / "knowledge" / "ledgers" / f"{slug}.md"

    claim_audit = validate_claim_json(lab_dir / "claim.json", slug)
    ledger_audit = validate_ledger(ledger_path)
    elf_binaries = find_stray_elf_binaries(lab_dir)

    verify_py = lab_dir / "verify.py"
    if verify_py.is_file():
        v_run = run_subprocess(["python3", f"{slug}/verify.py"], REPO_ROOT, timeout_sec, lab_dir)
        verify_res = {
            "present": True,
            "exit_code": v_run["exit_code"],
            "timed_out": v_run["timed_out"],
            "runtime_sec": v_run["runtime_sec"],
            "passed": (not v_run["timed_out"]) and v_run["exit_code"] == 0,
            "output_tail": v_run["output_tail"],
        }
    else:
        verify_res = {
            "present": False,
            "exit_code": None,
            "timed_out": False,
            "runtime_sec": 0.0,
            "passed": False,
            "output_tail": ["missing verify.py"],
        }

    tests_target = lab_dir / "tests" if (lab_dir / "tests").is_dir() else lab_dir
    rel_target = str(tests_target.relative_to(REPO_ROOT))
    p_run = run_subprocess(["pytest", "-q", rel_target], REPO_ROOT, timeout_sec, lab_dir)
    p_counts = parse_pytest_counts(p_run["stdout"], p_run["stderr"])
    pytest_res = {
        "target": rel_target,
        "exit_code": p_run["exit_code"],
        "timed_out": p_run["timed_out"],
        "runtime_sec": p_run["runtime_sec"],
        "passed_count": p_counts["passed"],
        "failed_count": p_counts["failed"],
        "error_count": p_counts["errors"],
        "passed": (not p_run["timed_out"]) and p_run["exit_code"] == 0 and p_counts["passed"] > 0,
        "output_tail": p_run["output_tail"],
    }

    lean_path = lab_dir / "proofs.lean"
    if expect_lean or lean_path.is_file():
        lean_res = audit_lean_file(lean_path, timeout_sec)
    else:
        lean_res = {
            "present": False,
            "expected": False,
            "passed": True,
            "theorem_count": 0,
            "lemma_count": 0,
            "total_proofs": 0,
            "sorry_count": 0,
            "axiom_count": 0,
            "runtime_sec": 0.0,
        }

    total_lab_runtime = round(
        verify_res["runtime_sec"] + pytest_res["runtime_sec"] + lean_res.get("runtime_sec", 0.0),
        3,
    )

    flags: list[str] = list(claim_audit["flags"])
    if not ledger_audit["valid"]:
        flags.append("invalid_or_missing_ledger")
    if elf_binaries:
        flags.append(f"stray_elf_binaries:{len(elf_binaries)}")
    if not verify_res["passed"]:
        flags.append(f"verify_py_failed:rc={verify_res['exit_code']}")
    if not pytest_res["passed"]:
        flags.append(f"pytest_failed:rc={pytest_res['exit_code']}")
    if expect_lean and not lean_res["passed"]:
        flags.append(f"lean_failed:rc={lean_res.get('exit_code')}")

    overall_pass = (
        verify_res["passed"]
        and pytest_res["passed"]
        and (lean_res["passed"] if expect_lean else True)
        and claim_audit["valid_json"]
        and claim_audit["semantically_complete"]
        and ledger_audit["valid"]
        and len(elf_binaries) == 0
    )

    return {
        "wave": wave,
        "lab": slug,
        "expect_lean": expect_lean,
        "status": "PASS" if overall_pass else "FAIL",
        "total_runtime_sec": total_lab_runtime,
        "claim_json": claim_audit,
        "ledger": ledger_audit,
        "verify_py": verify_res,
        "pytest": pytest_res,
        "lean": lean_res,
        "stray_elf_binaries": elf_binaries,
        "flags": flags,
    }


def main() -> int:
    timeout_sec = int(os.environ.get("VERIFY_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
    lean_ver_proc = subprocess.run([LEAN_BIN, "--version"], capture_output=True, text=True)
    lean_version = lean_ver_proc.stdout.strip().splitlines()[0] if lean_ver_proc.returncode == 0 else "unknown"

    print(
        f"Running Wave 13 independent verification sweep across {len(TARGET_LABS)} labs "
        f"(Waves 9-12, timeout={timeout_sec}s/step, {lean_version})..."
    )
    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []

    for entry in TARGET_LABS:
        res = verify_single_lab(entry, timeout_sec=timeout_sec)
        results.append(res)
        lean_tag = (
            f"lean={res['lean']['theorem_count']}thm/{res['lean']['sorry_count']}sorry"
            if res["expect_lean"]
            else "lean=N/A"
        )
        print(
            f"  [W{res['wave']:02d}] [{res['status']:4s}] {res['lab']:32s} "
            f"verify={res['verify_py']['runtime_sec']:5.2f}s "
            f"pytest={res['pytest']['passed_count']:2d}p({res['pytest']['runtime_sec']:4.2f}s) "
            f"{lean_tag:16s} grave={res['ledger']['graveyard_kind_entries']} "
            f"schema={res['claim_json']['schema_dialect']}"
        )

    total_runtime = round(time.perf_counter() - t_all, 3)

    passed_labs = [r for r in results if r["status"] == "PASS"]
    failed_labs = [r for r in results if r["status"] != "PASS"]
    lean_labs = [r for r in results if r["expect_lean"]]
    lean_passed = [r for r in lean_labs if r["lean"]["passed"]]

    total_theorems = sum(r["lean"]["theorem_count"] for r in lean_labs)
    total_lemmas = sum(r["lean"]["lemma_count"] for r in lean_labs)
    total_sorries = sum(r["lean"]["sorry_count"] for r in lean_labs)
    total_axioms = sum(r["lean"]["axiom_count"] for r in lean_labs)
    total_pytest_passed = sum(r["pytest"]["passed_count"] for r in results)
    total_pytest_failed = sum(r["pytest"]["failed_count"] for r in results)
    total_ledger_graveyard = sum(r["ledger"]["graveyard_kind_entries"] for r in results)
    total_claim_not_promising = sum(r["claim_json"]["not_promising_count"] for r in results)
    all_elfs = [e for r in results for e in r["stray_elf_binaries"]]
    canonical_v1_labs = [r["lab"] for r in results if r["claim_json"]["canonical_v1_complete"]]
    legacy_dialect_labs = [r["lab"] for r in results if not r["claim_json"]["canonical_v1_complete"]]

    by_wave: dict[str, Any] = {}
    for w in (9, 10, 11, 12):
        w_res = [r for r in results if r["wave"] == w]
        by_wave[f"wave_{w}"] = {
            "total": len(w_res),
            "passed": sum(1 for r in w_res if r["status"] == "PASS"),
            "failed": sum(1 for r in w_res if r["status"] != "PASS"),
            "pytest_passed": sum(r["pytest"]["passed_count"] for r in w_res),
            "lean_files_passed": sum(1 for r in w_res if r["expect_lean"] and r["lean"]["passed"]),
            "lean_theorems": sum(r["lean"]["theorem_count"] for r in w_res if r["expect_lean"]),
            "ledger_graveyard_entries": sum(r["ledger"]["graveyard_kind_entries"] for r in w_res),
            "runtime_sec": round(sum(r["total_runtime_sec"] for r in w_res), 3),
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "date": "2026-12-18",
        "verifier": "verifier-wave-9-to-12",
        "scope": "Waves 9-12 (19 labs total; 15 Lean 4.36.0 proof files across Waves 10-12)",
        "lean_version": lean_version,
        "repo_root": str(REPO_ROOT),
        "timeout_sec_per_step": timeout_sec,
        "total_runtime_sec": total_runtime,
        "summary": {
            "total_labs": len(TARGET_LABS),
            "passed": len(passed_labs),
            "failed": len(failed_labs),
            "pass_rate_pct": round(100.0 * len(passed_labs) / len(TARGET_LABS), 2),
            "failed_labs": [r["lab"] for r in failed_labs],
            "verify_py_passed_count": sum(1 for r in results if r["verify_py"]["passed"]),
            "pytest_suites_passed_count": sum(1 for r in results if r["pytest"]["passed"]),
            "total_pytest_tests_passed": total_pytest_passed,
            "total_pytest_tests_failed": total_pytest_failed,
            "lean_files_expected": len(lean_labs),
            "lean_files_passed": len(lean_passed),
            "total_lean_theorems": total_theorems,
            "total_lean_lemmas": total_lemmas,
            "total_lean_proofs": total_theorems + total_lemmas,
            "total_lean_sorries": total_sorries,
            "total_lean_custom_axioms": total_axioms,
            "canonical_v1_claim_count": len(canonical_v1_labs),
            "legacy_dialect_claim_count": len(legacy_dialect_labs),
            "legacy_dialect_claim_labs": legacy_dialect_labs,
            "semantically_complete_claim_count": sum(1 for r in results if r["claim_json"]["semantically_complete"]),
            "valid_ledger_count": sum(1 for r in results if r["ledger"]["valid"]),
            "total_ledger_graveyard_entries": total_ledger_graveyard,
            "total_claim_not_promising_entries": total_claim_not_promising,
            "stray_elf_binary_count": len(all_elfs),
            "stray_elf_binaries": all_elfs,
            "by_wave": by_wave,
        },
        "labs": results,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSummary: {len(passed_labs)}/{len(TARGET_LABS)} PASS ({report['summary']['pass_rate_pct']:.1f}%), "
        f"{len(failed_labs)} FAIL in {total_runtime:.2f}s | "
        f"pytest: {total_pytest_passed} passed, {total_pytest_failed} failed | "
        f"Lean 4: {len(lean_passed)}/{len(lean_labs)} PASS, {total_theorems} theorems, "
        f"{total_lemmas} lemmas, {total_sorries} sorry, {total_axioms} custom axioms | "
        f"Graveyard: {total_ledger_graveyard} ledger entries ({total_claim_not_promising} in claim.json) | "
        f"Stray ELFs: {len(all_elfs)}"
    )
    print(f"Wrote {REPORT_PATH}")
    return 0 if len(failed_labs) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
