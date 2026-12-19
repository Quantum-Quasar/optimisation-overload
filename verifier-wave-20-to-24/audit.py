#!/usr/bin/env python3
"""Independent Meta-Verifier for Waves 20-24 (`verifier-wave-20-to-24`, Wave 25).

Read-only live audit of all 25 research labs across Waves 20-24:
  - Wave 20 (5 labs): kv-cache-lowrank-eigen-compress, vector-quant-codebook-decode,
                      dynamic-moe-expert-pruning-merge, bitnet-158-training-dynamics,
                      verifier-wave-17-to-19
  - Wave 21 (5 labs): carbon-aware-geo-training-sched, silent-data-corruption-checksum,
                      spot-preemptible-elastic-train, multi-tenant-slo-gpu-mig-mps,
                      pim-hbm-gemv-offload
  - Wave 22 (5 labs): flashattention-fp8-block-quant-sched, ring-attention-load-balance-causal,
                      sliding-window-sink-hybrid-attn, linear-attention-chunkwise-state-decay,
                      sparse-prefill-dynamic-block-mask
  - Wave 23 (5 labs): fsdp2-dtensor-comm-overlap-sched, tensor-sequence-parallel-ring-overlap,
                      pipeline-bubble-zero-memory-balance, alltoall-nvlink-ib-hierarchical-ep,
                      gradient-compression-error-feedback-fp4
  - Wave 24 (5 labs): nvfp4-dual-scale-hadamard-gemm, smoothquant-awq-activation-salience,
                      mixed-precision-hessian-bit-alloc, kv-cache-per-channel-asymmetric-int2,
                      stochastic-rounding-fp8-master-free

Per-lab checks (strictly read-only on audited labs):
  1. Required docs: `README.md` and graveyard documentation (`graveyard.md` or `knowledge/ledgers/<lab>.md`).
  2. Zero stray ELF binaries: filename-stripped `file` description check + `\x7fELF` magic byte check.
  3. Live Lean 4 compilation (`/home/spark/.elan/bin/lean proofs.lean`, exit 0) + nested comment-stripped
     static check for 0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`s, and exact theorem count.
  4. Live execution of `python3 <lab>/verify.py` (exit 0).

Writes structured deterministic JSON to `verifier-wave-20-to-24/audit_report.json`.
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

WAVE_20_LABS: Tuple[str, ...] = (
    "kv-cache-lowrank-eigen-compress",
    "vector-quant-codebook-decode",
    "dynamic-moe-expert-pruning-merge",
    "bitnet-158-training-dynamics",
    "verifier-wave-17-to-19",
)

WAVE_21_LABS: Tuple[str, ...] = (
    "carbon-aware-geo-training-sched",
    "silent-data-corruption-checksum",
    "spot-preemptible-elastic-train",
    "multi-tenant-slo-gpu-mig-mps",
    "pim-hbm-gemv-offload",
)

WAVE_22_LABS: Tuple[str, ...] = (
    "flashattention-fp8-block-quant-sched",
    "ring-attention-load-balance-causal",
    "sliding-window-sink-hybrid-attn",
    "linear-attention-chunkwise-state-decay",
    "sparse-prefill-dynamic-block-mask",
)

WAVE_23_LABS: Tuple[str, ...] = (
    "fsdp2-dtensor-comm-overlap-sched",
    "tensor-sequence-parallel-ring-overlap",
    "pipeline-bubble-zero-memory-balance",
    "alltoall-nvlink-ib-hierarchical-ep",
    "gradient-compression-error-feedback-fp4",
)

WAVE_24_LABS: Tuple[str, ...] = (
    "nvfp4-dual-scale-hadamard-gemm",
    "smoothquant-awq-activation-salience",
    "mixed-precision-hessian-bit-alloc",
    "kv-cache-per-channel-asymmetric-int2",
    "stochastic-rounding-fp8-master-free",
)

WAVE_MAP: Dict[str, Tuple[str, ...]] = {
    "wave_20": WAVE_20_LABS,
    "wave_21": WAVE_21_LABS,
    "wave_22": WAVE_22_LABS,
    "wave_23": WAVE_23_LABS,
    "wave_24": WAVE_24_LABS,
}

ALL_W20_24_LABS: Tuple[str, ...] = (
    WAVE_20_LABS + WAVE_21_LABS + WAVE_22_LABS + WAVE_23_LABS + WAVE_24_LABS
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
    never trigger false positives, and cross-checks `\x7fELF` magic bytes.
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


def run_lab_verify(repo_root: Path, verify_path: Path, timeout_sec: float = 55.0) -> Dict[str, Any]:
    """Run `python3 <lab>/verify.py` read-only with PYTHONDONTWRITEBYTECODE=1."""
    if not verify_path.is_file():
        return {"exists": False, "passed": False, "returncode": -1, "elapsed_sec": 0.0, "stderr": "Missing verify.py"}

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


def audit_single_lab(
    repo_root: Path,
    lab: str,
    wave: str,
    lean_bin: str,
    run_verify_scripts: bool = True,
) -> Dict[str, Any]:
    """Read-only end-to-end audit of a single Wave 20-24 lab."""
    lab_dir = repo_root / lab
    readme_exists = (lab_dir / "README.md").is_file()
    gy_local = lab_dir / "graveyard.md"
    gy_ledger = repo_root / "knowledge" / "ledgers" / f"{lab}.md"
    if gy_local.is_file():
        graveyard_source = f"{lab}/graveyard.md"
        graveyard_exists = True
    elif gy_ledger.is_file():
        graveyard_source = f"knowledge/ledgers/{lab}.md"
        graveyard_exists = True
    else:
        graveyard_source = None
        graveyard_exists = False

    stray_elfs = scan_stray_elf_binaries(lab_dir) if lab_dir.is_dir() else []
    lean_res = audit_lean_file(lab_dir / "proofs.lean", lean_bin=lean_bin)

    if run_verify_scripts:
        verify_res = run_lab_verify(repo_root, lab_dir / "verify.py")
    else:
        verify_res = {
            "exists": (lab_dir / "verify.py").is_file(),
            "passed": (lab_dir / "verify.py").is_file(),
            "returncode": 0 if (lab_dir / "verify.py").is_file() else -1,
            "elapsed_sec": 0.0,
            "stderr": "",
        }

    passed = (
        lab_dir.is_dir()
        and readme_exists
        and graveyard_exists
        and len(stray_elfs) == 0
        and lean_res["compiled"]
        and lean_res["sorry_count"] == 0
        and lean_res["mathlib_count"] == 0
        and lean_res["axiom_count"] == 0
        and lean_res["theorem_count"] > 0
        and verify_res["passed"]
    )

    return {
        "lab": lab,
        "wave": wave,
        "passed": passed,
        "readme_exists": readme_exists,
        "graveyard_exists": graveyard_exists,
        "graveyard_source": graveyard_source,
        "stray_elf_count": len(stray_elfs),
        "stray_elf_files": stray_elfs,
        "lean": lean_res,
        "verify": verify_res,
    }


def run_wave_20_24_audit(
    repo_root: Optional[Path] = None,
    write_json: bool = True,
    run_verify_scripts: bool = True,
    max_workers: int = 8,
    verify_workers: int = 4,
) -> Dict[str, Any]:
    """Run deterministic two-phase read-only audit of all 25 Wave 20-24 labs.

    Phase 1 runs static doc/ELF scans and Lean 4 compilation across `max_workers` threads.
    Phase 2 runs `verify.py` scripts across `verify_workers` threads with BLAS threads pinned
    to 1 so internal `<20s` wall-clock assertions never suffer CPU oversubscription.
    """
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
            pool.submit(audit_single_lab, repo_root, lab, wave_name, lean_bin, False): lab
            for wave_name, lab in tasks
        }
        for fut in concurrent.futures.as_completed(fut_to_lab):
            lab = fut_to_lab[fut]
            results_by_lab[lab] = fut.result()

    # Phase 2: live verify.py execution under throttled concurrency
    if run_verify_scripts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=verify_workers) as pool:
            fut_to_lab = {
                pool.submit(run_lab_verify, repo_root, repo_root / lab / "verify.py"): lab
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
        "verifier_lab": "verifier-wave-20-to-24",
        "audit_scope": "Waves 20-24 (25 Labs)",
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
    report = run_wave_20_24_audit(write_json=True, run_verify_scripts=True)
    gt = report["grand_totals"]
    print(
        f"Wave 20-24 Audit: {gt['labs_passed']}/{gt['labs_total']} labs PASS "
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
        print(
            f"  [{status}] {r['wave']} | {r['lab']:40s} | "
            f"thms={r['lean']['theorem_count']:2d} ({r['lean']['compile_sec']:.2f}s) | "
            f"verify={'OK' if r['verify']['passed'] else 'FAIL'} ({r['verify']['elapsed_sec']:.2f}s) | "
            f"gy={'OK' if r['graveyard_exists'] else 'MISS'} | elf={r['stray_elf_count']}"
        )
        if not r["passed"]:
            print(f"         lean={r['lean']['stderr']} | verify={r['verify']['stderr']} | elf={r['stray_elf_files']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
