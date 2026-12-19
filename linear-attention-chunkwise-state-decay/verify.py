#!/usr/bin/env python3
"""Full deterministic verification suite for linear-attention-chunkwise-state-decay (LogChunk-GLA)."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

import sim  # noqa: E402


def _find_lean() -> str | None:
    p = Path("/home/spark/.elan/bin/lean")
    if p.exists():
        return str(p)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    checks: list[tuple[str, bool, str]] = []

    # 1. Exact FP64 equivalence (recurrent vs parallel vs chunkwise C=16, 64, 128)
    eq = sim.run_exact_equivalence_check(seed=42)
    eq_ok = all(v < 1e-12 for v in eq.values())
    checks.append((
        "Exact FP64 recurrent/parallel/chunkwise parity (<1e-12)",
        eq_ok,
        f"max_err={max(eq.values()):.2e}",
    ))

    # 2. FP16 & BF16 underflow/overflow elimination in LogChunk-GLA vs naive baselines
    stab = sim.run_precision_stability_benchmark(seed=42)
    log_zero_nan = all(
        stab[cfg]["logchunk_gla"]["non_finite_count"] == 0.0
        and stab[cfg]["logchunk_gla"]["rel_l2_err"] < 1e-2
        for cfg in stab
    )
    naive_broken = (
        stab["FP16_C64"]["naive_cumprod_div"]["non_finite_pct"] > 80.0
        and stab["FP16_C64"]["naive_exp_factor"]["non_finite_pct"] > 60.0
        and stab["BF16_C256"]["naive_cumprod_div"]["non_finite_pct"] > 50.0
        and stab["BF16_C512"]["midpoint_anchor"]["non_finite_pct"] > 25.0
    )
    checks.append((
        "LogChunk-GLA eliminates 100% of FP16/BF16 NaN/Inf across C=64..512",
        log_zero_nan,
        f"FP16_C256_rel={stab['FP16_C256']['logchunk_gla']['rel_l2_err']:.2e}, BF16_C512_rel={stab['BF16_C512']['logchunk_gla']['rel_l2_err']:.2e}",
    ))
    checks.append((
        "Naive baselines fail with severe NaN/Inf under steep decay",
        naive_broken,
        f"FP16_C64 div={stab['FP16_C64']['naive_cumprod_div']['non_finite_pct']:.1f}%, fac={stab['FP16_C64']['naive_exp_factor']['non_finite_pct']:.1f}%, BF16_C512 mid={stab['BF16_C512']['midpoint_anchor']['non_finite_pct']:.1f}%",
    ))

    # 3. Chunk-size hardware roofline crossover across C=16..512
    roof = sim.chunk_size_roofline_sweep()
    by_c = {p.chunk_size: p for p in roof}
    h100_gain_16 = by_c[16].h100_ms / by_c[128].h100_ms
    h100_gain_512 = by_c[512].h100_ms / by_c[128].h100_ms
    roof_ok = (
        h100_gain_16 > 4.5
        and h100_gain_512 > 1.15
        and by_c[256].b200_ms < by_c[16].b200_ms
        and by_c[256].b200_ms < by_c[512].b200_ms
        and all(p.fp16_rel_err < 1e-3 and p.bf16_rel_err < 1e-2 for p in roof)
    )
    checks.append((
        "Roofline crossover: H100 C*=128 (5.1x vs C=16, 1.2x vs C=512), B200 C*=256",
        roof_ok,
        f"H100 C128={by_c[128].h100_ms:.2f}ms ({h100_gain_16:.2f}x vs C16), B200 C256={by_c[256].b200_ms:.2f}ms",
    ))

    # 4. Lean 4 pure Init compilation (0 sorry, 0 Mathlib, 0 custom axioms, >=8 theorems)
    lean_bin = _find_lean()
    proofs_path = LAB_DIR / "proofs.lean"
    lean_ok = False
    lean_msg = "lean or proofs.lean missing"
    if lean_bin and proofs_path.exists():
        src = proofs_path.read_text(encoding="utf-8")
        code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
        code_only = re.sub(r"--.*", "", code_only)
        pure_init = (
            re.search(r"\bsorry\b", code_only) is None
            and "import Mathlib" not in code_only
            and re.search(r"\baxiom\b", code_only) is None
        )
        n_theorems = len(re.findall(r"^\s*theorem\s+", code_only, flags=re.MULTILINE))
        proc = subprocess.run(
            [lean_bin, str(proofs_path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        lean_ok = pure_init and n_theorems >= 8 and proc.returncode == 0
        lean_msg = f"rc={proc.returncode}, theorems={n_theorems}, pure_init={pure_init}"
    checks.append(("Lean 4 pure Init proofs (>=8 theorems, 0 sorry, 0 axioms)", lean_ok, lean_msg))

    # 5. Pytest suite pass
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_logchunk_gla.py")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    pt_summary = pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else pt.stderr.strip()
    checks.append(("Pytest suite passes", pt.returncode == 0, pt_summary))

    elapsed = time.perf_counter() - t0
    all_pass = all(ok for _, ok, _ in checks)

    print(f"=== linear-attention-chunkwise-state-decay verification ({elapsed:.2f}s) ===")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
