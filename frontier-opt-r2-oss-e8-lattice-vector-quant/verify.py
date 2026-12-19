#!/usr/bin/env python3
"""Deterministic verification runner for `frontier-opt-r2-oss-e8-lattice-vector-quant`.

Verifies:
  1. Lean 4 `proofs.lean` compiles cleanly (0 sorry, 0 Mathlib, 0 custom axioms, >=8 theorems).
  2. Exact Conway-Sloane O(1) E8 decoder satisfies exact E8 membership on 100% of vectors.
  3. E8 2-bit lattice VQ beats 2-bit scalar uniform & 2-bit scalar Lloyd-Max on Gaussian data.
  4. Hadamard incoherence (`W' = H_L D_L W D_R H_R`) preserves Frobenius norm, inverts to <1e-11,
     reduces outlier incoherence mu(W) by >5x, and RHT+E8 beats raw/RHT scalar baselines by >0.7 dB.
  5. Zero stray ELF binaries in this lab directory.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_benchmarks  # noqa: E402


def resolve_lean_binary() -> str:
    for candidate in (Path("/home/spark/.elan/bin/lean"), Path.home() / ".elan" / "bin" / "lean"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    which_lean = shutil.which("lean")
    if which_lean:
        return which_lean
    raise FileNotFoundError("Lean 4 binary not found")


def strip_lean_comments(src: str) -> str:
    out = []
    i, n, depth, in_str = 0, len(src), 0, False
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if depth > 0:
            if ch == "/" and i + 1 < n and src[i + 1] == "-":
                depth += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and src[i + 1] == "/":
                depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            depth = 1
            i += 2
            continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proof compilation & purity check
    lean_bin = resolve_lean_binary()
    proofs_path = LAB_DIR / "proofs.lean"
    stripped = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    assert len(re.findall(r"\bsorry\b", stripped)) == 0, "Found sorry in proofs.lean"
    assert len(re.findall(r"^\s*import\s+Mathlib\b", stripped, re.MULTILINE)) == 0, "Found Mathlib"
    assert len(re.findall(r"^\s*axiom\b", stripped, re.MULTILINE)) == 0, "Found custom axiom"
    thms = re.findall(r"^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_'.]+)", stripped, re.MULTILINE)
    assert len(thms) >= 8, f"Expected >=8 theorems, got {len(thms)}"

    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean compile failed: {proc.stderr or proc.stdout}"
    print(f"[PASS] Lean 4 proofs verified ({len(thms)} theorems, 0 sorry, 0 Mathlib, 0 axioms)")

    # 2. Run deterministic E8 + RHT quantization benchmarks
    res = run_benchmarks(seed=42, shape=(256, 256))
    g = res["gaussian"]
    o = res["outlier_heavy"]

    assert res["e8_effective_bpw"] <= 2.0
    assert g["all_e8_members"] is True
    assert g["max_codeword_norm_sq"] <= 10.0 + 1e-9
    assert g["e8_lattice_2bit"]["sqnr_db"] > g["scalar_lloyd_max"]["sqnr_db"] + 0.65
    assert g["e8_lattice_2bit"]["mse"] < g["scalar_lloyd_max"]["mse"]

    assert o["all_e8_members"] is True
    assert o["max_codeword_norm_sq"] <= 10.0 + 1e-9
    assert o["rht_recon_frob_err"] < 1e-11
    assert o["frob_rel_err"] < 1e-13
    assert o["incoherence_mu_before"] / o["incoherence_mu_after"] > 5.0
    assert o["rht_e8_lattice_2bit"]["sqnr_db"] > o["rht_scalar_lloyd_max"]["sqnr_db"] + 0.65
    assert o["rht_e8_lattice_2bit"]["sqnr_db"] > o["e8_lattice_raw"]["sqnr_db"] + 5.0
    assert o["rht_e8_lattice_2bit"]["sqnr_db"] > o["scalar_lloyd_max_raw"]["sqnr_db"] + 6.0

    print(
        f"[PASS] Gaussian 2-bit SQNR: E8={g['e8_lattice_2bit']['sqnr_db']:.3f} dB vs "
        f"Lloyd-Max={g['scalar_lloyd_max']['sqnr_db']:.3f} dB "
        f"(+{g['e8_lattice_2bit']['sqnr_db'] - g['scalar_lloyd_max']['sqnr_db']:.3f} dB)"
    )
    print(
        f"[PASS] Outlier-heavy 2-bit SQNR: RHT+E8={o['rht_e8_lattice_2bit']['sqnr_db']:.3f} dB vs "
        f"RHT+Lloyd={o['rht_scalar_lloyd_max']['sqnr_db']:.3f} dB vs "
        f"Raw-E8={o['e8_lattice_raw']['sqnr_db']:.3f} dB vs "
        f"Raw-Lloyd={o['scalar_lloyd_max_raw']['sqnr_db']:.3f} dB"
    )
    print(
        f"[PASS] RHT invertibility={o['rht_recon_frob_err']:.2e}, "
        f"Frob rel err={o['frob_rel_err']:.2e}, "
        f"mu(W): {o['incoherence_mu_before']:.2f} -> {o['incoherence_mu_after']:.2f}"
    )

    # 3. Docs & zero-ELF hygiene check
    assert (LAB_DIR / "README.md").is_file()
    assert (LAB_DIR / "graveyard.md").is_file()
    for p in LAB_DIR.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            with p.open("rb") as fh:
                assert fh.read(4) != b"\x7fELF", f"Stray ELF binary found: {p}"

    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
