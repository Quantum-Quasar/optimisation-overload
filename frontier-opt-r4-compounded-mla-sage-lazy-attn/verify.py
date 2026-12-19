#!/usr/bin/env python3
"""Full deterministic verification suite for Compounded MLA + Sage + Lazy Attention Super-Kernel.

Checks:
  1. Pure Lean 4 Init formalization (`proofs.lean`: >= 10 theorems, zero Mathlib,
     zero sorry, zero custom axioms, zero warnings) via `/home/spark/.elan/bin/lean`.
  2. Exact FP64 three-way composition parity vs unabsorbed MHA (`max_abs < 1e-12`, `rel_l2 < 1e-12`).
  3. SageAttention mean-subtracted latent INT8 accuracy gain (`>= +20 dB` over unsmoothed INT8).
  4. FlashAttention-4 exact lazy online-softmax skip rate (`>= 75%`) with `< 1e-12` diff vs eager.
  5. Multiplicative 32x KV-cache HBM compression and >10x compounded decode speedup vs MHA-FP16.
  6. Graveyard failure mode: omitting `+ mu` value reconstruction destroys output (`SNR < 1.0 dB`).

Exits 0 on PASS, non-zero on failure.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import run_compounded_benchmark


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block (`/- ... -/`) and line (`-- ...`) comments."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def verify_lean_proofs(lab_dir: Path) -> int:
    proofs_path = lab_dir / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import found in proofs.lean"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry found in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    lean_bin = Path(os.environ.get("HOME", "/home/spark")) / ".elan" / "bin" / "lean"
    if not lean_bin.exists():
        lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"

    proc = subprocess.run(
        [str(lean_bin), str(proofs_path)],
        cwd=str(lab_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "" and proc.stderr.strip() == "", (
        f"Unexpected Lean warnings/output:\n{proc.stdout}\n{proc.stderr}"
    )
    return len(theorems)


def verify_superkernel() -> dict:
    res = run_compounded_benchmark(seed=42)
    p = res["fp64_parity"]
    a = res["accuracy"]
    rows = res["latency_rows"]

    # 1. Exact FP64 three-way composition parity (< 1e-12)
    assert p["max_abs_err"] < 1e-12, f"FP64 max_abs_err too large: {p['max_abs_err']}"
    assert p["rel_l2_err"] < 1e-12, f"FP64 rel_l2_err too large: {p['rel_l2_err']}"

    # 2. Sage INT8 smoothing gain & exact lazy parity vs eager
    assert a["sage_snr_gain_db"] >= 20.0, f"Expected >= 20 dB Sage gain, got {a['sage_snr_gain_db']}"
    assert a["int8_super_snr"] > 95.0
    assert a["int8_super_vs_eager_diff"] < 1e-12
    assert a["lazy_skip_rate_pct"] >= 75.0

    # 3. Graveyard: missing value-mean reconstruction destroys output
    assert a["no_mean_recon_snr"] < 1.0
    assert a["no_mean_recon_l2"] > 0.90

    # 4. Compounded latency & 32x KV compression across L=1K..16K
    for r in rows:
        assert abs(r["kv_compression_x"] - 32.0) < 1e-9
        assert r["speedup_vs_mha"] >= 10.0
        assert r["speedup_vs_eager"] >= 5.0
        assert r["super_us"] < r["mla_sage_eager_us"] < r["mla_fp16_us"] < r["mha_fp16_us"]

    return res


def main() -> int:
    t0 = time.perf_counter()
    lab_dir = Path(__file__).resolve().parent

    n_theorems = verify_lean_proofs(lab_dir)
    res = verify_superkernel()
    dt = time.perf_counter() - t0

    p = res["fp64_parity"]
    a = res["accuracy"]
    r16k = res["latency_rows"][-1]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} Init-only theorems (0 warnings, 0 sorry, 0 axioms)")
    print(
        f"[PASS] Exact FP64 Composition Parity: max_abs={p['max_abs_err']:.3e} (<1e-12), "
        f"rel_l2={p['rel_l2_err']:.3e}, lazy_skip={p['skip_rate_pct']:.1f}%"
    )
    print(
        f"[PASS] Sage INT8 Latent Smoothing: {a['int8_super_snr']:.2f} dB vs "
        f"Unsmoothed {a['int8_unsmoothed_snr']:.2f} dB (+{a['sage_snr_gain_db']:.2f} dB), "
        f"NoMeanRecon={a['no_mean_recon_snr']:.2f} dB"
    )
    print(
        f"[PASS] Compounded Decode (L=16384): {r16k['super_us']:.2f}us vs MHA-FP16 {r16k['mha_fp16_us']:.2f}us "
        f"({r16k['speedup_vs_mha']:.2f}x speedup, {r16k['kv_compression_x']:.0f}x KV HBM compression, "
        f"{r16k['speedup_vs_eager']:.2f}x vs eager rescale)"
    )
    print(f"[PASS] All MLA-Sage-LazyAttn checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
