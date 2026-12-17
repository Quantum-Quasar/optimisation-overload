#!/usr/bin/env python3
"""Independent verification contract runner for the 13 completed labs in optimisation-overload.

Discovers and executes each lab's verification contract (claim.json or fallback test discovery)
with per-command timeouts, validates claim.json schemas and ledger presence, flags any failures
or discrepancies, and emits cross-problem-verifier/verification_report.json.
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
OUT_PATH = Path(__file__).resolve().parent / "verification_report.json"

COMPLETED_LABS: list[str] = [
    "engram-cpu-benchmark",
    "fused-topp-xgrammar",
    "gemmini-subarray-dequant",
    "hybrid-wand-bounds",
    "mxfp4-hadamard-training",
    "muon-vs-adamw-opt",
    "kv-eviction-quant-lab",
    "trellis-rate-distortion",
    "mpk-megakernel-sched",
    "agentic-cache-speculation",
    "dualpipe-zbv-scheduler",
    "video-sparse-attn-lab",
    "rlvr-rollout-scheduling",
]

REQUIRED_CLAIM_KEYS = {
    "schema_version",
    "lab",
    "verification_command",
    "exactness_contract",
    "verified_claims",
}

DEFAULT_TIMEOUT_SEC = 120


def discover_commands(lab_dir: Path) -> tuple[list[str], str, list[str]]:
    """Discover verification command(s) for a lab.

    Returns (commands_list, discovery_source, schema_flags).
    """
    schema_flags: list[str] = []
    claim_path = lab_dir / "claim.json"
    if claim_path.exists():
        try:
            data = json.loads(claim_path.read_text(encoding="utf-8"))
            missing_keys = sorted(REQUIRED_CLAIM_KEYS - set(data.keys()))
            if missing_keys:
                schema_flags.append(f"claim_json_missing_keys:{','.join(missing_keys)}")
            cmds = data.get("verification_commands")
            if isinstance(cmds, list) and cmds and all(isinstance(c, str) and c.strip() for c in cmds):
                return ([c.strip() for c in cmds], "claim.json", schema_flags)
            cmd = data.get("verification_command") or data.get("verify_cmd")
            if isinstance(cmd, str) and cmd.strip():
                return ([cmd.strip()], "claim.json", schema_flags)
        except Exception as exc:
            schema_flags.append(f"claim_json_parse_error:{type(exc).__name__}")

    makefile = lab_dir / "Makefile"
    if makefile.exists() and re.search(r"^test\s*:", makefile.read_text(encoding="utf-8"), re.M):
        return (["make test"], "Makefile", schema_flags)

    tests_dir = lab_dir / "tests"
    if tests_dir.is_dir():
        test_files = sorted(tests_dir.glob("test_*.py"))
        if test_files:
            rel = f"tests/{test_files[0].name}"
            return ([f"python3 -m pytest -q {rel}"], "pytest:tests/", schema_flags)

    root_tests = sorted(lab_dir.glob("test_*.py"))
    if root_tests:
        target = root_tests[0].name
        txt = root_tests[0].read_text(encoding="utf-8", errors="ignore")
        if "import pytest" in txt or (lab_dir / ".pytest_cache").exists():
            return ([f"python3 -m pytest -q {target}"], "pytest:root", schema_flags)
        return ([f"python3 {target}"], "python:root_test", schema_flags)

    verify_scripts = sorted(lab_dir.glob("verify_and_bench*.py"))
    if verify_scripts:
        return ([f"python3 {p.name}" for p in verify_scripts], "python:verify_and_bench", schema_flags)

    return ([], "not_found", schema_flags)


def parse_summary_metrics(stdout: str, stderr: str) -> dict[str, Any]:
    """Extract structured test counts and key parity lines from output."""
    combined = stdout + "\n" + stderr
    metrics: dict[str, Any] = {}

    m_pytest = re.search(r"(\d+)\s+passed(?:,\s+(\d+)\s+failed)?", combined)
    if m_pytest:
        metrics["pytest_passed"] = int(m_pytest.group(1))
        metrics["pytest_failed"] = int(m_pytest.group(2) or 0)

    pass_lines = re.findall(r"\[PASS\][^\n]*", combined)
    if pass_lines:
        metrics["pass_tag_count"] = len(pass_lines)

    fail_lines = re.findall(r"\[FAIL\][^\n]*", combined)
    if fail_lines:
        metrics["fail_tag_count"] = len(fail_lines)

    m_gates = re.findall(r"(\d+)/(\d+)\s+(?:PASS|passed|gates?\s+passed)", combined, re.I)
    if m_gates:
        metrics["gate_fractions"] = [f"{a}/{b}" for a, b in m_gates[-4:]]

    m_mismatch = re.findall(r"(\d+)\s+mismatch(?:es)?", combined, re.I)
    if m_mismatch:
        metrics["mismatches_reported"] = [int(x) for x in m_mismatch[-4:]]

    m_tvd = re.findall(r"TVD\s*[=:]\s*([0-9.eE+-]+)", combined)
    if m_tvd:
        metrics["tvd_reported"] = [float(x) for x in m_tvd[-4:]]

    return metrics


def check_saved_artifacts(lab_dir: Path) -> dict[str, Any]:
    """Check presence of claim.json, ledger, and machine-readable JSON/CSV results."""
    slug = lab_dir.name
    ledger_path = REPO_ROOT / "knowledge" / "ledgers" / f"{slug}.md"
    claim_path = lab_dir / "claim.json"
    result_files = sorted(
        [p.name for p in lab_dir.glob("*.json") if p.name != "claim.json"]
        + [p.name for p in lab_dir.glob("*.csv")]
        + (
            [f"results/{p.name}" for p in (lab_dir / "results").glob("*") if p.is_file()]
            if (lab_dir / "results").is_dir()
            else []
        )
    )
    claim_backfilled = False
    if claim_path.exists():
        try:
            claim_backfilled = json.loads(claim_path.read_text(encoding="utf-8")).get("backfilled_by") == "cross-problem-verifier"
        except Exception:
            pass
    return {
        "claim_json_present": claim_path.exists(),
        "claim_json_backfilled": claim_backfilled,
        "ledger_present": ledger_path.exists(),
        "result_files": result_files,
    }


def run_lab(slug: str, timeout_sec: int = DEFAULT_TIMEOUT_SEC) -> dict[str, Any]:
    lab_dir = REPO_ROOT / slug
    artifacts = check_saved_artifacts(lab_dir)
    if not lab_dir.is_dir():
        return {
            "lab": slug,
            "status": "MISSING_DIR",
            "commands": [],
            "runtime_sec": 0.0,
            "exit_code": None,
            **artifacts,
            "flags": ["lab_directory_not_found"],
        }

    commands, source, schema_flags = discover_commands(lab_dir)
    if not commands:
        return {
            "lab": slug,
            "status": "NO_TEST_FOUND",
            "commands": [],
            "discovery_source": source,
            "runtime_sec": 0.0,
            "exit_code": None,
            **artifacts,
            "flags": schema_flags + ["no_verification_script_discovered"],
        }

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{lab_dir}:{existing_pp}" if existing_pp else str(lab_dir)

    t0 = time.perf_counter()
    timed_out = False
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    exit_code: int | None = 0
    per_cmd_runtimes: list[dict[str, Any]] = []

    for cmd in commands:
        ct0 = time.perf_counter()
        try:
            proc = subprocess.run(
                shlex.split(cmd),
                cwd=str(lab_dir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
            )
            stdout_parts.append(proc.stdout)
            stderr_parts.append(proc.stderr)
            exit_code = proc.returncode
            per_cmd_runtimes.append(
                {"cmd": cmd, "exit_code": proc.returncode, "runtime_sec": round(time.perf_counter() - ct0, 3)}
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
            per_cmd_runtimes.append(
                {"cmd": cmd, "exit_code": None, "timed_out": True, "runtime_sec": round(time.perf_counter() - ct0, 3)}
            )
            break

    runtime = round(time.perf_counter() - t0, 3)
    stdout = "\n".join(stdout_parts)
    stderr = "\n".join(stderr_parts)

    metrics = parse_summary_metrics(stdout, stderr)
    flags: list[str] = list(schema_flags)
    if not artifacts["claim_json_present"]:
        flags.append("missing_claim_json")
    if not artifacts["ledger_present"]:
        flags.append("missing_ledger")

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

    # Flag hardware-dependent caveats explicitly rather than hiding them
    if slug == "fused-topp-xgrammar":
        flags.append("cpu_only_env_triton_gpu_pending")
    elif slug == "gemmini-subarray-dequant":
        flags.append("rtl_post_pnr_synthesis_pending")
    if slug == "hybrid-wand-bounds" and runtime > 75.0:
        flags.append("heavy_python_grid_79_95s_on_2vcpu_kvm")

    tail_lines = [ln for ln in (stdout + "\n" + stderr).splitlines() if ln.strip()][-10:]
    return {
        "lab": slug,
        "status": status,
        "commands": commands,
        "per_command_runs": per_cmd_runtimes,
        "discovery_source": source,
        "runtime_sec": runtime,
        "exit_code": exit_code,
        **artifacts,
        "parsed_metrics": metrics,
        "flags": flags,
        "output_tail": tail_lines,
    }


def main() -> int:
    timeout_sec = int(os.environ.get("VERIFY_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
    results: list[dict[str, Any]] = []
    print(f"Running independent verification across {len(COMPLETED_LABS)} completed labs (timeout={timeout_sec}s/cmd)...")
    t_all = time.perf_counter()
    for slug in COMPLETED_LABS:
        res = run_lab(slug, timeout_sec=timeout_sec)
        results.append(res)
        flag_str = f" flags={res['flags']}" if res["flags"] else ""
        cmd_disp = " && ".join(res["commands"])
        print(f"  [{res['status']:7s}] {slug:28s} ({res['runtime_sec']:6.2f}s) cmd=`{cmd_disp}`{flag_str}")

    total_time = round(time.perf_counter() - t_all, 3)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] != "PASS")
    missing_claims = [r["lab"] for r in results if not r["claim_json_present"]]
    missing_ledgers = [r["lab"] for r in results if not r["ledger_present"]]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "date": "2026-12-18",
        "repo_root": str(REPO_ROOT),
        "timeout_sec_per_command": timeout_sec,
        "total_runtime_sec": total_time,
        "pre_backfill_audit_findings": {
            "missing_claim_json_before_backfill": 13,
            "missing_ledgers_before_backfill": [
                "engram-cpu-benchmark",
                "fused-topp-xgrammar",
                "gemmini-subarray-dequant",
            ],
            "note": "All 13 completed labs lacked claim.json contracts prior to Wave 4 verification; all 13 claim.json files and 3 Wave-1 ledgers were backfilled by cross-problem-verifier.",
        },
        "summary": {
            "total_labs": len(COMPLETED_LABS),
            "passed": passed,
            "failed_or_timeout": failed,
            "missing_claim_json_count": len(missing_claims),
            "missing_claim_json_labs": missing_claims,
            "missing_ledger_count": len(missing_ledgers),
            "missing_ledger_labs": missing_ledgers,
        },
        "labs": results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSummary: {passed}/{len(COMPLETED_LABS)} PASS, {failed} FAIL/TIMEOUT in {total_time:.2f}s.")
    print(f"Missing claim.json: {len(missing_claims)} | Missing ledgers: {len(missing_ledgers)}")
    print(f"Wrote {OUT_PATH}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
