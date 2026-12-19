#!/usr/bin/env python3
"""Independent Meta-Verifier for Waves 29-32 (`verifier-wave-29-to-32`, Wave 33).

Read-only live audit of all 20 research labs across Waves 29-32:
  - Wave 29 (5 labs): vlm-dynamic-highres-tile-budget, video-3d-rope-spatiotemporal-patch,
                      diffusion-dit-tea-cache-reuse, audio-rvq-streaming-latency-jitter,
                      verifier-wave-25-to-28
  - Wave 30 (5 labs): muon-newton-schulz-ortho-stability, adamw-8bit-blockwise-quant-state,
                      wsd-warmup-stable-decay-lr-sched, mup-maximal-update-param-transfer,
                      chinchilla-inference-aware-overtrain
  - Wave 31 (5 labs): async-inmemory-rdma-checkpoint-zero-stall, straggler-mitigation-tail-sync-allreduce,
                      gpu-thermal-throttling-clock-governor, nvlink-link-degradation-reroute-collectives,
                      deterministic-fp-reduction-reproducibility
  - Wave 32 (5 labs): rag-hybrid-bm25-dense-rrf-calibration, hnsw-diskann-quantized-graph-recall,
                      agent-tool-speculation-rollback-cost, structured-json-fsm-batch-mask-cache,
                      multi-turn-kv-prefix-eviction-fairness

Per-lab checks (strictly read-only on audited labs):
  1. Required docs: `README.md` and `graveyard.md`.
  2. Zero stray ELF binaries: filename-stripped `file` description check + `\\x7fELF` magic byte check.
  3. Live Lean 4 compilation (`/home/spark/.elan/bin/lean proofs.lean`, exit 0) + nested comment-stripped
     static check for 0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`s, and exact theorem count.
  4. Live execution of `python3 <lab>/verify.py` on all 19 non-meta labs (with BLAS threads pinned to 1)
     and structured validation of `verifier-wave-25-to-28/audit_report.json` on the nested meta-verifier.

Writes structured deterministic JSON to `verifier-wave-29-to-32/audit_report.json`.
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

WAVE_29_LABS: Tuple[str, ...] = (
    "vlm-dynamic-highres-tile-budget",
    "video-3d-rope-spatiotemporal-patch",
    "diffusion-dit-tea-cache-reuse",
    "audio-rvq-streaming-latency-jitter",
    "verifier-wave-25-to-28",
)

WAVE_30_LABS: Tuple[str, ...] = (
    "muon-newton-schulz-ortho-stability",
    "adamw-8bit-blockwise-quant-state",
    "wsd-warmup-stable-decay-lr-sched",
    "mup-maximal-update-param-transfer",
    "chinchilla-inference-aware-overtrain",
)

WAVE_31_LABS: Tuple[str, ...] = (
    "async-inmemory-rdma-checkpoint-zero-stall",
    "straggler-mitigation-tail-sync-allreduce",
    "gpu-thermal-throttling-clock-governor",
    "nvlink-link-degradation-reroute-collectives",
    "deterministic-fp-reduction-reproducibility",
)

WAVE_32_LABS: Tuple[str, ...] = (
    "rag-hybrid-bm25-dense-rrf-calibration",
    "hnsw-diskann-quantized-graph-recall",
    "agent-tool-speculation-rollback-cost",
    "structured-json-fsm-batch-mask-cache",
    "multi-turn-kv-prefix-eviction-fairness",
)

WAVE_MAP: Dict[str, Tuple[str, ...]] = {
    "wave_29": WAVE_29_LABS,
    "wave_30": WAVE_30_LABS,
    "wave_31": WAVE_31_LABS,
    "wave_32": WAVE_32_LABS,
}

ALL_W29_32_LABS: Tuple[str, ...] = (
    WAVE_29_LABS + WAVE_30_LABS + WAVE_31_LABS + WAVE_32_LABS
)

META_VERIFIER_LABS = frozenset({"verifier-wave-25-to-28"})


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
    """Strip `--` line comments and nested `/- ... -/` block comments from Lean 4 source."""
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
    """Check all files in `lab_dir` for ELF binaries / shared objects.

    Strips `<filename>:` before checking `file` output so filenames containing 'elf'
    never trigger false positives, and cross-checks `\\x7fELF` magic bytes.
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

    for p in files:
        try:
            with p.open("rb") as fh:
                if fh.read(4) == b"\x7fELF" and str(p) not in stray:
                    stray.append(str(p))
        except OSError:
            continue

    return sorted(set(stray))


def audit_lean_file(proofs_path: Path, lean_bin: str) -> Dict[str, Any]:
    """Comment-stripped static audit + live Lean 4 compilation of `proofs.lean`."""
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
    theorems = re.findall(
        r"^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_'.]+)",
        stripped,
        re.MULTILINE,
    )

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
        "stderr": (proc.stderr or proc.stdout).strip()[:400],
    }


def validate_nested_meta_report(lab_dir: Path) -> Dict[str, Any]:
    """Validate `verifier-wave-25-to-28/audit_report.json` without recursively re-running 20 labs."""
    report_path = lab_dir / "audit_report.json"
    t0 = time.perf_counter()
    if not report_path.is_file():
        return {
            "mode": "audit_report_json",
            "exists": False,
            "passed": False,
            "returncode": -1,
            "elapsed_sec": 0.0,
            "stderr": f"Missing {report_path}",
        }
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        gt = data.get("grand_totals", {})
        ok = (
            data.get("all_passed") is True
            and gt.get("labs_total") == 20
            and gt.get("labs_passed") == 20
            and gt.get("lean_sorry_total") == 0
            and gt.get("lean_mathlib_total") == 0
            and gt.get("lean_axiom_total") == 0
            and gt.get("stray_elf_total") == 0
            and gt.get("lean_theorems_total", 0) > 0
        )
        dt = time.perf_counter() - t0
        return {
            "mode": "audit_report_json",
            "exists": True,
            "passed": ok,
            "returncode": 0 if ok else 1,
            "elapsed_sec": round(dt, 4),
            "stderr": "" if ok else "Nested audit_report.json failed integrity check",
        }
    except Exception as exc:
        return {
            "mode": "audit_report_json",
            "exists": True,
            "passed": False,
            "returncode": -1,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "stderr": f"JSON parse error: {exc}",
        }


def run_lab_verify(repo_root: Path, lab: str, timeout_sec: float = 60.0) -> Dict[str, Any]:
    """Run `python3 <lab>/verify.py` (or check `audit_report.json` for nested meta-verifier)."""
    lab_dir = repo_root / lab
    if lab in META_VERIFIER_LABS:
        return validate_nested_meta_report(lab_dir)

    verify_path = lab_dir / "verify.py"
    if not verify_path.is_file():
        return {
            "mode": "verify_py",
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
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        dt = time.perf_counter() - t0
        return {
            "mode": "verify_py",
            "exists": True,
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "elapsed_sec": round(dt, 3),
            "stderr": (proc.stderr or "").strip()[:400],
        }
    except subprocess.TimeoutExpired:
        dt = time.perf_counter() - t0
        return {
            "mode": "verify_py",
            "exists": True,
            "passed": False,
            "returncode": -2,
            "elapsed_sec": round(dt, 3),
            "stderr": f"Timed out after {timeout_sec}s",
        }


def audit_single_lab_static_and_lean(
    repo_root: Path, lab: str, wave: str, lean_bin: str
) -> Dict[str, Any]:
    """Phase 1 read-only audit: docs, zero-ELF scan, and Lean 4 compilation."""
    lab_dir = repo_root / lab
    readme_exists = (lab_dir / "README.md").is_file()
    graveyard_exists = (lab_dir / "graveyard.md").is_file()
    stray_elfs = scan_stray_elf_binaries(lab_dir) if lab_dir.is_dir() else []
    lean_res = audit_lean_file(lab_dir / "proofs.lean", lean_bin=lean_bin)

    base_passed = (
        lab_dir.is_dir()
        and readme_exists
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
        "wave": wave,
        "passed": base_passed,
        "readme_exists": readme_exists,
        "graveyard_exists": graveyard_exists,
        "stray_elf_count": len(stray_elfs),
        "stray_elf_files": stray_elfs,
        "lean": lean_res,
        "verify": {
            "mode": "audit_report_json" if lab in META_VERIFIER_LABS else "verify_py",
            "exists": (lab_dir / "verify.py").is_file(),
            "passed": True,
            "returncode": 0,
            "elapsed_sec": 0.0,
            "stderr": "",
        },
    }


def run_wave_29_32_audit(
    repo_root: Optional[Path] = None,
    write_json: bool = True,
    run_verify_scripts: bool = True,
    max_workers: int = 8,
    verify_workers: int = 4,
) -> Dict[str, Any]:
    """Run deterministic two-phase read-only audit of all 20 Wave 29-32 labs."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    lean_bin = resolve_lean_binary()
    t0 = time.perf_counter()

    tasks: List[Tuple[str, str]] = [
        (wave_name, lab) for wave_name, labs in WAVE_MAP.items() for lab in labs
    ]

    # Phase 1: static checks + Lean 4 compilation
    results_by_lab: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_lab = {
            pool.submit(audit_single_lab_static_and_lean, repo_root, lab, wave_name, lean_bin): lab
            for wave_name, lab in tasks
        }
        for fut in concurrent.futures.as_completed(fut_to_lab):
            lab = fut_to_lab[fut]
            results_by_lab[lab] = fut.result()

    # Phase 2: live verify.py on non-meta labs + audit_report.json check on nested meta-verifier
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

    wave_summaries: Dict[str, Dict[str, int]] = {}
    grand = {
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

    for wave_name, labs in WAVE_MAP.items():
        ws = {
            "labs_total": len(labs),
            "labs_passed": 0,
            "lean_theorems_total": 0,
            "stray_elf_total": 0,
        }
        for lab in labs:
            r = results_by_lab[lab]
            if r["passed"]:
                ws["labs_passed"] += 1
                grand["labs_passed"] += 1
            if r["lean"]["compiled"]:
                grand["lean_passed"] += 1
            if r["verify"]["passed"]:
                grand["verify_passed"] += 1
            if r["readme_exists"]:
                grand["readme_present"] += 1
            if r["graveyard_exists"]:
                grand["graveyard_present"] += 1
            ws["lean_theorems_total"] += r["lean"]["theorem_count"]
            grand["lean_theorems_total"] += r["lean"]["theorem_count"]
            grand["lean_sorry_total"] += r["lean"]["sorry_count"]
            grand["lean_mathlib_total"] += r["lean"]["mathlib_count"]
            grand["lean_axiom_total"] += r["lean"]["axiom_count"]
            ws["stray_elf_total"] += r["stray_elf_count"]
            grand["stray_elf_total"] += r["stray_elf_count"]
        wave_summaries[wave_name] = ws

    elapsed = round(time.perf_counter() - t0, 3)

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "verifier_lab": "verifier-wave-29-to-32",
        "audit_scope": "Waves 29-32 (20 Labs)",
        "lean_binary": lean_bin,
        "elapsed_sec": elapsed,
        "all_passed": grand["labs_passed"] == grand["labs_total"],
        "wave_summaries": wave_summaries,
        "grand_totals": grand,
        "labs": ordered_labs,
    }

    if write_json:
        out_path = Path(__file__).resolve().parent / "audit_report.json"
        out_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    return report


def main() -> int:
    report = run_wave_29_32_audit(write_json=True, run_verify_scripts=True)
    gt = report["grand_totals"]
    print(
        f"Wave 29-32 Audit: {gt['labs_passed']}/{gt['labs_total']} labs PASS "
        f"({report['elapsed_sec']:.2f}s)"
    )
    for wn, ws in report["wave_summaries"].items():
        print(
            f"  {wn}: {ws['labs_passed']}/{ws['labs_total']} PASS | "
            f"theorems={ws['lean_theorems_total']:2d} | elf={ws['stray_elf_total']}"
        )
    print(
        f"  GRAND TOTAL: {gt['labs_passed']}/{gt['labs_total']} PASS | "
        f"{gt['lean_theorems_total']} Lean 4 theorems | "
        f"sorry={gt['lean_sorry_total']} mathlib={gt['lean_mathlib_total']} "
        f"axioms={gt['lean_axiom_total']} elf={gt['stray_elf_total']}"
    )
    for r in report["labs"]:
        status = "PASS" if r["passed"] else "FAIL"
        vtag = "JSON" if r["verify"]["mode"] == "audit_report_json" else "PY"
        print(
            f"  [{status}] {r['wave']} | {r['lab']:44s} | "
            f"thms={r['lean']['theorem_count']:2d} ({r['lean']['compile_sec']:.2f}s) | "
            f"verify[{vtag}]={'OK' if r['verify']['passed'] else 'FAIL'} ({r['verify']['elapsed_sec']:.2f}s) | "
            f"elf={r['stray_elf_count']}"
        )
        if not r["passed"]:
            print(f"         lean={r['lean']['stderr']} | verify={r['verify']['stderr']} | elf={r['stray_elf_files']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
