#!/usr/bin/env python3
"""Standalone verifier for frontier-opt-r12-chebyshev-clenshaw-recurrence."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_benchmarks

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def check_lean() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in src, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", src), "sorry forbidden"
    assert not re.search(r"^\s*axiom\b", src, re.MULTILINE), "custom axiom forbidden"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> None:
    t0 = time.perf_counter()
    n_theorems = check_lean()
    print(f"[PASS] Lean 4 proofs verified: {n_theorems} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")

    res = run_benchmarks()
    rows_by_deg = {r["deg"]: r for r in res["scalar_rows"]}

    # Exact Clenshaw vs Forward Chebyshev agreement at moderate degrees (< 1e-13)
    for d in [10, 20, 30, 40]:
        r = rows_by_deg[d]
        assert r["err_clen"] < 1e-13, f"Clenshaw error too high at n={d}: {r['err_clen']}"
        assert r["err_clen_vs_fwd"] < 1e-13, f"Clenshaw vs Fwd mismatch at n={d}: {r['err_clen_vs_fwd']}"
        assert r["clen_mults"] == d, f"Expected exact {d} mults, got {r['clen_mults']}"
        assert r["clen_ws"] == 2, f"Expected O(1)=2 workspace, got {r['clen_ws']}"

    # Catastrophic monomial blowup vs Clenshaw stability at n = 50 (> 10^8x advantage)
    r50 = rows_by_deg[50]
    assert r50["err_clen"] < 2e-13, f"Clenshaw unstable at n=50: {r50['err_clen']}"
    assert r50["err_mono"] > 1.0, f"Expected catastrophic monomial failure at n=50, got {r50['err_mono']}"
    assert r50["stability_ratio"] > 1e8, f"Expected >1e8x stability gain at n=50, got {r50['stability_ratio']}"
    print(
        f"[PASS] Degree-50 Stability: Clenshaw err={r50['err_clen']:.3e} vs Monomial err={r50['err_mono']:.3e} "
        f"({r50['stability_ratio']:.2e}x advantage; max |a_j|={r50['max_mono_coeff']:.3e})"
    )

    # ChebNet sparse spectral filter exactness & speedup vs O(N^3) eigendecomposition
    c = res["chebnet"]
    assert c["max_err"] < 1e-13, f"ChebNet Clenshaw vs eigendecomp error too high: {c['max_err']}"
    assert c["spmm_count"] == c["K"], f"Expected exact K={c['K']} SpMMs, got {c['spmm_count']}"
    assert c["extra_bufs"] == 2, f"Expected 2 extra buffers, got {c['extra_bufs']}"
    assert c["speedup"] > 2.0, f"Expected clear ChebNet speedup vs O(N^3), got {c['speedup']:.2f}x"
    print(
        f"[PASS] ChebNet O(K|E|F) vs O(N^3): max_err={c['max_err']:.3e} | "
        f"speedup={c['speedup']:.2f}x ({c['t_clen_ms']:.1f} ms vs {c['t_eig_ms']:.1f} ms) | "
        f"SpMMs={c['spmm_count']} | extra_bufs={c['extra_bufs']}"
    )

    elapsed = time.perf_counter() - t0
    print(f"[PASS] All frontier-opt-r12-chebyshev-clenshaw-recurrence checks passed in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
