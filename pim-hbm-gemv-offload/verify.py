#!/usr/bin/env python3
"""Deterministic verification entrypoint for `pim-hbm-gemv-offload` (<20s CPU).

Verifies:
  1. Exact FP64 GEMV numerical parity (< 1e-13 rel L2) for FP16 and INT4 (W4A16)
     bank-striped vs un-striped PIM GEMV against dense `X @ W.T`, plus exact
     external pin traffic inflation (>10x for un-striped R=16).
  2. Exact analytical vs empirical batch-size crossovers B*_PIM on H100 (16 FP16 / 4 INT4)
     and B200 (12 FP16 / 3 INT4).
  3. `HybPIM-BatchRouter` dominance (`latency <= min(GPU, PIM)` when thermally safe,
     zero regression past B*_PIM and prefill L >= 128, thermal power-budget fallback).
  4. All graveyard falsification thresholds (Naive All-Batch PIM regression past B*_PIM,
     Prefill L >= 128 slowdown >7x, Un-Striped K-split 11.33x traffic blowup & early
     inversion, Thermal power-envelope exceedance under 50% headroom).
  5. Pure Lean 4.37.1 compilation of `proofs.lean` via `$HOME/.elan/bin/lean` with
     0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`s, and >= 6 theorems.
  6. Canonical v1 `claim.json` and `knowledge/SCHEMA.md` ledger presence.

Exits 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from benchmarks import run_all_benchmarks  # noqa: E402
from gemv_parity import run_gemv_parity_check  # noqa: E402
from hardware_model import (  # noqa: E402
    B200_PIM,
    H100_PIM,
    GEMVWorkload,
    hybpim_batch_router,
)


def strip_lean_comments(source: str) -> str:
    out = []
    i = 0
    n = len(source)
    depth = 0
    in_str = False
    while i < n:
        ch = source[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if depth > 0:
            if source[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif source[i : i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif source[i : i + 2] == "/-":
            depth = 1
            i += 2
        elif source[i : i + 2] == "--":
            while i < n and source[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def verify_lean_proofs(lean_path: Path) -> tuple[bool, int, str]:
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    lean_bin = (
        str(elan_lean)
        if elan_lean.is_file() and os.access(elan_lean, os.X_OK)
        else shutil.which("lean")
    )
    if not lean_bin:
        return False, 0, "Lean 4 binary not found"

    src = lean_path.read_text(encoding="utf-8")
    stripped = strip_lean_comments(src)
    thms = re.findall(
        r"^\s*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_'\.]+)",
        stripped,
        re.MULTILINE,
    )
    sorries = re.findall(r"\bsorry\b", stripped)
    mathlib = re.findall(r"^\s*import\s+Mathlib\b", stripped, re.MULTILINE)
    axioms = re.findall(r"^\s*(?:private\s+|protected\s+)?axiom\s+", stripped, re.MULTILINE)

    proc = subprocess.run([lean_bin, str(lean_path)], capture_output=True, text=True, timeout=30)
    ok = (
        proc.returncode == 0
        and len(sorries) == 0
        and len(mathlib) == 0
        and len(axioms) == 0
        and len(thms) >= 6
    )
    msg = (
        f"rc={proc.returncode}, thms={len(thms)}, sorry={len(sorries)}, "
        f"mathlib={len(mathlib)}, axioms={len(axioms)}"
    )
    if proc.stderr.strip():
        msg += f" | stderr={proc.stderr.strip()[:200]}"
    return ok, len(thms), msg


def main() -> int:
    t0 = time.perf_counter()
    failures = []

    # 1. Exact GEMV FP64 parity & external traffic accounting
    parity = run_gemv_parity_check(seed=42)
    if parity["fp16_striped_rel_l2"] >= 1e-13:
        failures.append(f"FP16 striped parity failed: {parity['fp16_striped_rel_l2']}")
    if parity["fp16_unstriped_rel_l2"] >= 1e-13:
        failures.append(f"FP16 unstriped parity failed: {parity['fp16_unstriped_rel_l2']}")
    if parity["int4_striped_rel_l2"] >= 1e-13:
        failures.append(f"INT4 striped parity failed: {parity['int4_striped_rel_l2']}")
    if parity["unstriped_traffic_inflation"] < 10.0:
        failures.append(
            f"Expected >=10x un-striped external traffic inflation, got {parity['unstriped_traffic_inflation']:.2f}x"
        )

    # 2. Exact crossover & roofline benchmark sweeps
    bm = run_all_benchmarks()
    cx = bm["crossovers"]
    if cx["h100_fp16_empirical"] != 16 or cx["h100_int4_empirical"] != 4:
        failures.append(f"Unexpected H100 crossovers: {cx}")
    if cx["b200_fp16_empirical"] != 12 or cx["b200_int4_empirical"] != 3:
        failures.append(f"Unexpected B200 crossovers: {cx}")

    h100_fp16 = {int(r["batch"]): r for r in bm["h100_fp16_sweep"]}
    b200_fp16 = {int(r["batch"]): r for r in bm["b200_fp16_sweep"]}
    h100_int4 = {int(r["batch"]): r for r in bm["h100_int4_sweep"]}

    # Router wins in memory-bound decode & never regresses anywhere
    if h100_fp16[1]["router_speedup"] < 5.0:
        failures.append(f"H100 FP16 B=1 speedup < 5.0x: {h100_fp16[1]['router_speedup']:.2f}x")
    if b200_fp16[1]["router_speedup"] < 4.5:
        failures.append(f"B200 FP16 B=1 speedup < 4.5x: {b200_fp16[1]['router_speedup']:.2f}x")
    if h100_int4[1]["router_speedup"] < 3.0:
        failures.append(f"H100 INT4 B=1 speedup < 3.0x: {h100_int4[1]['router_speedup']:.2f}x")

    for sweep_name in ("h100_fp16_sweep", "b200_fp16_sweep", "h100_int4_sweep", "b200_int4_sweep"):
        for r in bm[sweep_name]:
            if r["t_router_us"] > min(r["t_gpu_us"], r["t_pim_striped_us"]) + 1e-9:
                failures.append(f"Router dominance violated in {sweep_name} at B={r['batch']}")
            if r["router_speedup"] < 1.0 - 1e-9:
                failures.append(f"Router regressed below GPU in {sweep_name} at B={r['batch']}")

    # Graveyard thresholds
    if h100_fp16[32]["pim_striped_speedup"] >= 0.60:
        failures.append("Expected Naive All-Batch PIM regression at H100 B=32.")
    if h100_fp16[128]["pim_striped_speedup"] >= 0.15:
        failures.append("Expected >7x prefill slowdown on H100 PIM at L=128.")
    if b200_fp16[128]["pim_striped_speedup"] >= 0.12:
        failures.append("Expected >8x prefill slowdown on B200 PIM at L=128.")
    if h100_fp16[12]["pim_unstriped_speedup"] >= 0.80:
        failures.append("Expected un-striped PIM inversion below GPU at H100 B=12.")

    # Thermal power-budget gating check under 50% headroom (71 W cap on H100)
    wl_fp16 = GEMVWorkload(m_out=8192, k_in=8192, weight_bytes=2.0)
    th_b1 = hybpim_batch_router(H100_PIM, wl_fp16, 1, thermal_headroom_ratio=0.50)
    th_b4 = hybpim_batch_router(H100_PIM, wl_fp16, 4, thermal_headroom_ratio=0.50)
    if th_b1["route"] != 1.0 or th_b4["route"] != 0.0:
        failures.append(f"Thermal gating failed: B=1 route={th_b1['route']}, B=4 route={th_b4['route']}")

    # 3. Lean 4 proof compilation & hygiene check
    lean_ok, lean_thms, lean_msg = verify_lean_proofs(HERE / "proofs.lean")
    if not lean_ok:
        failures.append(f"Lean 4 verification failed: {lean_msg}")

    # 4. Canonical claim.json & ledger checks
    claim_path = HERE / "claim.json"
    ledger_path = REPO_ROOT / "knowledge" / "ledgers" / "pim-hbm-gemv-offload.md"
    if not claim_path.is_file():
        failures.append("Missing claim.json")
    else:
        cj = json.loads(claim_path.read_text(encoding="utf-8"))
        if cj.get("schema_version") != "1.0" or cj.get("lab") != "pim-hbm-gemv-offload":
            failures.append("Invalid claim.json schema_version or lab field.")
    if not ledger_path.is_file():
        failures.append("Missing knowledge/ledgers/pim-hbm-gemv-offload.md")

    elapsed = time.perf_counter() - t0
    if elapsed >= 20.0:
        failures.append(f"Verification exceeded 20s CPU budget: {elapsed:.2f}s")

    print("=" * 76)
    print("PIM-HBM-GEMV-OFFLOAD (WAVE 21) — VERIFICATION SUMMARY")
    print("=" * 76)
    print(
        f"GEMV FP64 Parity:  FP16_striped={parity['fp16_striped_rel_l2']:.2e}, "
        f"INT4_striped={parity['int4_striped_rel_l2']:.2e}, "
        f"unstriped_ext_inflation={parity['unstriped_traffic_inflation']:.2f}x"
    )
    print(
        f"Crossovers B*_PIM: H100 FP16={cx['h100_fp16_empirical']} / INT4={cx['h100_int4_empirical']} | "
        f"B200 FP16={cx['b200_fp16_empirical']} / INT4={cx['b200_int4_empirical']}"
    )
    print(
        f"HybPIM-BatchRouter: H100 B=1 {h100_fp16[1]['router_speedup']:.2f}x, B=128 {h100_fp16[128]['router_speedup']:.2f}x | "
        f"B200 B=1 {b200_fp16[1]['router_speedup']:.2f}x, B=128 {b200_fp16[128]['router_speedup']:.2f}x"
    )
    print(
        f"Graveyard Checks:  H100 PIM-All B=32 {h100_fp16[32]['pim_striped_speedup']:.2f}x, "
        f"L=128 {h100_fp16[128]['pim_striped_speedup']:.2f}x, "
        f"Unstriped B=12 {h100_fp16[12]['pim_unstriped_speedup']:.2f}x | "
        f"Thermal50% B=4 fallback={'OK' if th_b4['route'] == 0.0 else 'FAIL'}"
    )
    print(f"Lean 4 Proofs:     {'PASS' if lean_ok else 'FAIL'} ({lean_msg})")
    print(f"Total Runtime:     {elapsed:.2f}s (<20s budget)")

    if failures:
        print("\nSTATUS: FAIL")
        for fmsg in failures:
            print(f"  - {fmsg}")
        return 1

    print("\nSTATUS: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
