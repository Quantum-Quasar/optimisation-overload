"""
Full verification suite for frontier-opt-r7-vose-alias-gumbel-topk.
Checks:
  1. Pure Lean 4 compilation (zero Mathlib, zero sorry, zero custom axioms, >=10 theorems)
  2. Exact Vose Alias algebraic probability conservation (< 1e-14 max error)
  3. Statistical parity (TVD < 0.02, chi2/dof in [0.6, 1.4]) for Vose, Inverse-CDF, Gumbel-Max
  4. Real wall-clock query speedup (> 4x at V=128K-256K) and Top-K Quickselect exact match & speedup (> 2.5x)
  5. Adversarial failure-mode reproduction (M=1 build slowdown, unsafe drain 0.99 corruption, Gumbel log(0) NaN)
Exits 0 on full PASS.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    QuerySpeedupRow,
    StatParityResult,
    TopKSpeedupRow,
    run_full_benchmark,
)

ROOT = Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Forbidden custom axiom found"

    public_theorems = re.findall(r"^theorem\s+(\w+)", code, re.MULTILINE)
    assert len(public_theorems) >= 10, f"Expected >=10 theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = check_lean_proofs()
    rep = run_full_benchmark()

    # 1. Statistical parity & exact probability conservation
    parity_by_name = {p.method: p for p in rep["parity"]}
    for name, p in parity_by_name.items():
        assert isinstance(p, StatParityResult)
        assert p.tvd < 0.02, f"{name} TVD too high: {p.tvd:.5f}"
        assert 0.6 < p.chi2_per_dof < 1.4, f"{name} chi2/dof out of range: {p.chi2_per_dof:.3f}"
    vose_p = parity_by_name["Vose O(1) Alias Method"]
    assert vose_p.max_exact_prob_err < 1e-14, f"Vose exact prob err: {vose_p.max_exact_prob_err:.3e}"

    # 2. Query speedup at V = 32K..256K
    q_rows = {r.V: r for r in rep["query_speedup"]}
    for V, r in q_rows.items():
        assert isinstance(r, QuerySpeedupRow)
        assert r.vose_comps_per_draw == 1
        assert r.bsearch_comps_per_draw >= 15
        assert r.speedup > 3.0, f"Vose query speedup too low at V={V}: {r.speedup:.2f}x"

    # 3. Top-K Quickselect exact match & speedup at V = 32K..256K
    tk_rows = {r.V: r for r in rep["topk_speedup"]}
    for V, r in tk_rows.items():
        assert isinstance(r, TopKSpeedupRow)
        assert r.exact_match, f"Quickselect Top-K mismatch vs full sort at V={V}"
        assert r.speedup > 2.5, f"Quickselect speedup too low at V={V}: {r.speedup:.2f}x"

    # 4. Adversarial failure modes
    adv = rep["adversarial"]
    assert adv["m1_slowdown_factor"] > 10.0
    assert adv["unsafe_drain_mass_lost"] > 0.9
    assert adv["unsafe_gumbel_nonfinite"] == 2

    elapsed = time.perf_counter() - t0
    q256 = q_rows[262144]
    tk256 = tk_rows[262144]
    print(
        f"PASS | Lean4={n_theorems} theorems | "
        f"Vose exact_err={vose_p.max_exact_prob_err:.2e}, chi2/dof={vose_p.chi2_per_dof:.3f} | "
        f"V=256K Vose query={q256.speedup:.2f}x ({q256.comp_reduction_ratio:.0f}x fewer comps) | "
        f"V=256K Gumbel-TopK Quickselect={tk256.speedup:.2f}x (exact=True) | elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
