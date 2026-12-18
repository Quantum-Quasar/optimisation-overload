#!/usr/bin/env python3
"""Independent Verification Harness for Waves 4-8 (Labs #14-38).

Validates claim.json schema completeness, required files (README.md, claim.json,
verify.py, knowledge/ledgers/<slug>.md), stray ELF binaries, and executes each
lab's verification contract in isolated subprocesses with a per-lab timeout.

Writes results to verifier-wave-5-to-8/verification_report.json.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "verification_report.json"

DEFAULT_TIMEOUT_SEC = 90

TARGET_LABS: list[dict[str, Any]] = [
    # Wave 4 (Labs #14-18)
    {"lab_number": 14, "wave": 4, "slug": "diloco-demo-comms"},
    {"lab_number": 15, "wave": 4, "slug": "dvfs-energy-pareto"},
    {"lab_number": 16, "wave": 4, "slug": "rabitq-seismic-retrieval"},
    {"lab_number": 17, "wave": 4, "slug": "vlm-token-pruning-lab"},
    {"lab_number": 18, "wave": 4, "slug": "cross-problem-verifier"},
    # Wave 5 (Labs #19-23)
    {"lab_number": 19, "wave": 5, "slug": "mla-nsa-attention-lab"},
    {"lab_number": 20, "wave": 5, "slug": "disaggregated-pd-routing"},
    {"lab_number": 21, "wave": 5, "slug": "ssm-hybrid-state-routing"},
    {"lab_number": 22, "wave": 5, "slug": "moe-ep-alltoall-overlap"},
    {"lab_number": 23, "wave": 5, "slug": "speculative-tree-medusa-eagle"},
    # Wave 6 (Labs #24-28)
    {"lab_number": 24, "wave": 6, "slug": "ttc-budget-forcing-lab"},
    {"lab_number": 25, "wave": 6, "slug": "latent-reasoning-coconut"},
    {"lab_number": 26, "wave": 6, "slug": "async-checkpoint-recovery"},
    {"lab_number": 27, "wave": 6, "slug": "activation-checkpointing-dp"},
    {"lab_number": 28, "wave": 6, "slug": "context-parallel-ring-attn"},
    # Wave 7 (Labs #29-33)
    {"lab_number": 29, "wave": 7, "slug": "byte-latent-tokenizer-lab"},
    {"lab_number": 30, "wave": 7, "slug": "distill-onpolicy-logit-lab"},
    {"lab_number": 31, "wave": 7, "slug": "data-mixing-scaling-laws"},
    {"lab_number": 32, "wave": 7, "slug": "diffusion-caching-step-distill"},
    {"lab_number": 33, "wave": 7, "slug": "speech-codec-streaming-lab"},
    # Wave 8 (Labs #34-38)
    {"lab_number": 34, "wave": 8, "slug": "tmac-lut-gemv-kernel"},
    {"lab_number": 35, "wave": 8, "slug": "structured-linear-monarch"},
    {"lab_number": 36, "wave": 8, "slug": "fp8-fp4-microscaling-formats"},
    {"lab_number": 37, "wave": 8, "slug": "wafer-sram-dataflow-sim"},
    {"lab_number": 38, "wave": 8, "slug": "randomized-sketching-svd"},
]

CANONICAL_CLAIM_KEYS = {
    "schema_version",
    "lab",
    "verification_command",
    "exactness_contract",
    "verified_claims",
}


def find_stray_elf_binaries(lab_dir: Path) -> list[str]:
    """Scan a lab directory recursively for ELF binaries (magic \\x7fELF)."""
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


def validate_claim_schema(claim_path: Path, slug: str) -> dict[str, Any]:
    """Validate claim.json against canonical schema and semantic equivalents."""
    result: dict[str, Any] = {
        "valid_json": False,
        "canonical_complete": False,
        "semantically_complete": False,
        "missing_canonical_keys": sorted(CANONICAL_CLAIM_KEYS),
        "schema_dialect": "missing",
        "claim_data": None,
        "flags": [],
    }
    if not claim_path.is_file():
        result["flags"].append("missing_claim_json")
        return result

    try:
        data = json.loads(claim_path.read_text(encoding="utf-8"))
    except Exception as exc:
        result["flags"].append(f"claim_json_parse_error:{type(exc).__name__}")
        return result

    if not isinstance(data, dict):
        result["flags"].append("claim_json_not_object")
        return result

    result["valid_json"] = True
    result["claim_data"] = data
    keys = set(data.keys())
    missing_canonical = sorted(CANONICAL_CLAIM_KEYS - keys)
    result["missing_canonical_keys"] = missing_canonical
    result["canonical_complete"] = len(missing_canonical) == 0

    has_id = bool(data.get("lab") or data.get("problem_slug"))
    has_cmd = any(
        data.get(k)
        for k in (
            "verification_command",
            "verification_commands",
            "reproduce_verify_command",
            "reproduction_commands",
        )
    )
    has_claims = bool(
        data.get("verified_claims")
        or data.get("verified_metrics")
        or data.get("pareto_dominance_claims")
    )
    result["semantically_complete"] = has_id and has_cmd and has_claims

    if result["canonical_complete"]:
        result["schema_dialect"] = "canonical_v1"
    elif "schema_version" in keys and "problem_slug" in keys:
        result["schema_dialect"] = "canonical_problem_slug_variant"
        result["flags"].append(f"claim_schema_missing_canonical:{','.join(missing_canonical)}")
    else:
        result["schema_dialect"] = "legacy_variant"
        result["flags"].append(f"claim_schema_missing_canonical:{','.join(missing_canonical)}")

    declared_id = data.get("lab") or data.get("problem_slug")
    if declared_id and declared_id != slug:
        result["flags"].append(f"claim_id_mismatch:{declared_id}!={slug}")

    return result


def resolve_execution_plan(slug: str, lab_dir: Path, claim_data: dict[str, Any] | None) -> tuple[list[tuple[str, Path]], str, list[str]]:
    """Return a list of (command_str, cwd) steps, discovery source, and notes.

    Avoids recursive Waves 1-3 re-execution for cross-problem-verifier.
    """
    notes: list[str] = []

    if slug == "cross-problem-verifier":
        notes.append("non_recursive_contract_check:skipped_run_verification_py_to_avoid_rerunning_waves_1_to_3")
        return (
            [("python3 composition_audit.py", lab_dir)],
            "non_recursive_contract",
            notes,
        )

    def normalize_cmd(raw_cmd: str) -> list[tuple[str, Path]]:
        steps: list[tuple[str, Path]] = []
        for part in [p.strip() for p in raw_cmd.split("&&") if p.strip()]:
            m_cd = re.match(r"^cd\s+([^\s]+)\s*$", part)
            if m_cd:
                continue
            if f"{slug}/" in part:
                steps.append((part, REPO_ROOT))
            else:
                steps.append((part, lab_dir))
        return steps

    if isinstance(claim_data, dict):
        vcmd = claim_data.get("verification_command")
        if isinstance(vcmd, str) and vcmd.strip():
            return (normalize_cmd(vcmd), "claim.json:verification_command", notes)

        rcmd = claim_data.get("reproduce_verify_command")
        if isinstance(rcmd, str) and rcmd.strip():
            return (normalize_cmd(rcmd), "claim.json:reproduce_verify_command", notes)

        for key in ("verification_commands", "reproduction_commands"):
            val = claim_data.get(key)
            if isinstance(val, dict):
                chosen: list[tuple[str, Path]] = []
                for subk in ("verify", "unit_and_parity_tests", "tests"):
                    if isinstance(val.get(subk), str) and val[subk].strip():
                        chosen.extend(normalize_cmd(val[subk]))
                if chosen:
                    return (chosen, f"claim.json:{key}", notes)
            elif isinstance(val, list) and val:
                first = val[0]
                if isinstance(first, str) and first.strip():
                    return (normalize_cmd(first), f"claim.json:{key}[0]", notes)

    if (lab_dir / "verify.py").is_file():
        return ([("python3 verify.py", lab_dir)], "fallback:verify.py", notes)

    return ([], "not_found", notes)


def parse_summary_metrics(stdout: str, stderr: str) -> dict[str, Any]:
    """Extract structured test/parity summary indicators from command output."""
    combined = stdout + "\n" + stderr
    metrics: dict[str, Any] = {}

    m_pytest = re.findall(r"(\d+)\s+passed(?:,\s+(\d+)\s+failed)?", combined)
    if m_pytest:
        metrics["pytest_passed"] = sum(int(p) for p, _ in m_pytest)
        metrics["pytest_failed"] = sum(int(f or 0) for _, f in m_pytest)

    pass_tags = re.findall(r"\[PASS\]", combined)
    if pass_tags:
        metrics["pass_tag_count"] = len(pass_tags)

    fail_tags = re.findall(r"\[FAIL\]", combined)
    if fail_tags:
        metrics["fail_tag_count"] = len(fail_tags)

    m_gates = re.findall(r"(\d+)/(\d+)\s+(?:PASS|passed|checks?\s+passed|gates?\s+passed)", combined, re.I)
    if m_gates:
        metrics["gate_fractions"] = [f"{a}/{b}" for a, b in m_gates[-4:]]

    return metrics


def run_single_lab(entry: dict[str, Any], timeout_sec: int) -> dict[str, Any]:
    slug = entry["slug"]
    lab_dir = REPO_ROOT / slug
    ledger_path = REPO_ROOT / "knowledge" / "ledgers" / f"{slug}.md"

    files_check = {
        "dir_present": lab_dir.is_dir(),
        "readme_present": (lab_dir / "README.md").is_file(),
        "claim_json_present": (lab_dir / "claim.json").is_file(),
        "verify_py_present": (lab_dir / "verify.py").is_file(),
        "ledger_present": ledger_path.is_file(),
    }
    elf_binaries = find_stray_elf_binaries(lab_dir)
    schema = validate_claim_schema(lab_dir / "claim.json", slug)

    flags: list[str] = list(schema["flags"])
    if not files_check["readme_present"]:
        flags.append("missing_readme")
    if not files_check["verify_py_present"] and slug != "cross-problem-verifier":
        flags.append("no_verify_py_uses_alt_test_entrypoint")
    if not files_check["ledger_present"]:
        flags.append("missing_ledger")
    if elf_binaries:
        flags.append(f"stray_elf_binaries:{len(elf_binaries)}")

    steps, source, plan_notes = resolve_execution_plan(slug, lab_dir, schema["claim_data"])
    flags.extend(plan_notes)

    if not steps:
        return {
            "lab_number": entry["lab_number"],
            "wave": entry["wave"],
            "lab": slug,
            "status": "NO_COMMAND",
            "exit_code": None,
            "runtime_sec": 0.0,
            "discovery_source": source,
            "commands": [],
            "files": files_check,
            "claim_schema": {k: v for k, v in schema.items() if k != "claim_data"},
            "stray_elf_binaries": elf_binaries,
            "parsed_metrics": {},
            "flags": flags + ["no_verification_command_found"],
            "output_tail": [],
        }

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{lab_dir}:{REPO_ROOT}:{existing_pp}" if existing_pp else f"{lab_dir}:{REPO_ROOT}"

    t0 = time.perf_counter()
    timed_out = False
    exit_code: int | None = 0
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    per_step: list[dict[str, Any]] = []

    for cmd_str, cwd in steps:
        remaining = max(1.0, timeout_sec - (time.perf_counter() - t0))
        st0 = time.perf_counter()
        try:
            proc = subprocess.run(
                shlex.split(cmd_str),
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=remaining,
                env=env,
            )
            stdout_parts.append(proc.stdout)
            stderr_parts.append(proc.stderr)
            exit_code = proc.returncode
            per_step.append(
                {
                    "cmd": cmd_str,
                    "cwd": str(cwd.relative_to(REPO_ROOT)) if cwd != REPO_ROOT else ".",
                    "exit_code": proc.returncode,
                    "runtime_sec": round(time.perf_counter() - st0, 3),
                }
            )
            if proc.returncode != 0:
                break
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout_parts.append(out)
            stderr_parts.append(err)
            per_step.append(
                {
                    "cmd": cmd_str,
                    "cwd": str(cwd.relative_to(REPO_ROOT)) if cwd != REPO_ROOT else ".",
                    "exit_code": None,
                    "timed_out": True,
                    "runtime_sec": round(time.perf_counter() - st0, 3),
                }
            )
            break

    runtime = round(time.perf_counter() - t0, 3)
    stdout = "\n".join(stdout_parts)
    stderr = "\n".join(stderr_parts)
    metrics = parse_summary_metrics(stdout, stderr)

    if timed_out:
        status = "TIMEOUT"
        flags.append(f"exceeded_{timeout_sec}s_timeout")
    elif exit_code == 0:
        if metrics.get("fail_tag_count", 0) > 0 or metrics.get("pytest_failed", 0) > 0:
            status = "FAIL"
            flags.append("zero_exit_but_failure_marker_in_output")
        else:
            status = "PASS"
    else:
        status = "FAIL"
        flags.append(f"nonzero_exit_{exit_code}")

    if slug == "cross-problem-verifier" and status == "PASS":
        prev_report = lab_dir / "verification_report.json"
        if prev_report.is_file():
            try:
                prev_data = json.loads(prev_report.read_text(encoding="utf-8"))
                prev_sum = prev_data.get("summary", {})
                metrics["wave1_to_3_recorded_pass"] = f"{prev_sum.get('passed')}/{prev_sum.get('total_labs')}"
            except Exception:
                flags.append("cross_problem_verifier_report_unreadable")
        else:
            flags.append("cross_problem_verifier_missing_verification_report")

    tail_lines = [ln for ln in (stdout + "\n" + stderr).splitlines() if ln.strip()][-8:]
    return {
        "lab_number": entry["lab_number"],
        "wave": entry["wave"],
        "lab": slug,
        "status": status,
        "exit_code": exit_code,
        "runtime_sec": runtime,
        "discovery_source": source,
        "commands": [c for c, _ in steps],
        "per_step_runs": per_step,
        "files": files_check,
        "claim_schema": {k: v for k, v in schema.items() if k != "claim_data"},
        "stray_elf_binaries": elf_binaries,
        "parsed_metrics": metrics,
        "flags": flags,
        "output_tail": tail_lines,
    }


def main() -> int:
    timeout_sec = int(os.environ.get("VERIFY_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
    print(f"Running independent verification sweep across {len(TARGET_LABS)} labs (Waves 4-8, Labs #14-38, timeout={timeout_sec}s/lab)...")
    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []

    for entry in TARGET_LABS:
        res = run_single_lab(entry, timeout_sec=timeout_sec)
        results.append(res)
        flag_str = f" flags={res['flags']}" if res["flags"] else ""
        print(
            f"  [W{res['wave']} #{res['lab_number']:02d}] [{res['status']:7s}] "
            f"{res['lab']:32s} ({res['runtime_sec']:6.2f}s){flag_str}"
        )

    total_runtime = round(time.perf_counter() - t_all, 3)
    passed = [r for r in results if r["status"] == "PASS"]
    failed = [r for r in results if r["status"] == "FAIL"]
    timed_out = [r for r in results if r["status"] == "TIMEOUT"]
    other = [r for r in results if r["status"] not in ("PASS", "FAIL", "TIMEOUT")]

    all_elfs = [e for r in results for e in r["stray_elf_binaries"]]
    missing_readme = [r["lab"] for r in results if not r["files"]["readme_present"]]
    missing_claim = [r["lab"] for r in results if not r["files"]["claim_json_present"]]
    missing_verify_py = [r["lab"] for r in results if not r["files"]["verify_py_present"]]
    missing_ledger = [r["lab"] for r in results if not r["files"]["ledger_present"]]
    canonical_claims = [r["lab"] for r in results if r["claim_schema"]["canonical_complete"]]
    non_canonical_claims = [r["lab"] for r in results if not r["claim_schema"]["canonical_complete"]]
    semantically_complete_claims = [r["lab"] for r in results if r["claim_schema"]["semantically_complete"]]

    by_wave: dict[str, dict[str, Any]] = {}
    for w in sorted({e["wave"] for e in TARGET_LABS}):
        w_res = [r for r in results if r["wave"] == w]
        by_wave[f"wave_{w}"] = {
            "total": len(w_res),
            "passed": sum(1 for r in w_res if r["status"] == "PASS"),
            "failed": sum(1 for r in w_res if r["status"] == "FAIL"),
            "timeout": sum(1 for r in w_res if r["status"] == "TIMEOUT"),
            "runtime_sec": round(sum(r["runtime_sec"] for r in w_res), 3),
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "date": "2026-12-18",
        "verifier": "verifier-wave-5-to-8",
        "scope": "Waves 4-8 (Labs #14-38, 25 labs total; cross-problem-verifier verified non-recursively)",
        "repo_root": str(REPO_ROOT),
        "timeout_sec_per_lab": timeout_sec,
        "total_runtime_sec": total_runtime,
        "summary": {
            "total_labs": len(TARGET_LABS),
            "passed": len(passed),
            "failed": len(failed),
            "timeout": len(timed_out),
            "other": len(other),
            "pass_rate_pct": round(100.0 * len(passed) / len(TARGET_LABS), 2),
            "failed_labs": [r["lab"] for r in failed],
            "timeout_labs": [r["lab"] for r in timed_out],
            "missing_readme_count": len(missing_readme),
            "missing_claim_json_count": len(missing_claim),
            "missing_verify_py_count": len(missing_verify_py),
            "missing_verify_py_labs": missing_verify_py,
            "missing_ledger_count": len(missing_ledger),
            "stray_elf_binary_count": len(all_elfs),
            "stray_elf_binaries": all_elfs,
            "canonical_claim_schema_count": len(canonical_claims),
            "non_canonical_claim_schema_count": len(non_canonical_claims),
            "non_canonical_claim_schema_labs": non_canonical_claims,
            "semantically_complete_claim_count": len(semantically_complete_claims),
            "by_wave": by_wave,
        },
        "labs": results,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSummary: {len(passed)}/{len(TARGET_LABS)} PASS ({report['summary']['pass_rate_pct']:.1f}%), "
        f"{len(failed)} FAIL, {len(timed_out)} TIMEOUT in {total_runtime:.2f}s."
    )
    print(
        f"Files: README {len(TARGET_LABS)-len(missing_readme)}/25 | claim.json {len(TARGET_LABS)-len(missing_claim)}/25 "
        f"(canonical {len(canonical_claims)}/25, semantic {len(semantically_complete_claims)}/25) | "
        f"verify.py {len(TARGET_LABS)-len(missing_verify_py)}/25 | ledgers {len(TARGET_LABS)-len(missing_ledger)}/25 | "
        f"stray ELFs: {len(all_elfs)}"
    )
    print(f"Wrote {REPORT_PATH}")
    return 0 if (len(failed) == 0 and len(timed_out) == 0 and len(other) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
