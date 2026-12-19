"""Full deterministic verification suite for DropLess-MegaOpt.

Verifies:
1. Lean 4 proofs (`proofs.lean`): pure Init (0 Mathlib, 0 sorry, 0 custom axioms), >=8 theorems, exit 0.
2. Exact zero-drop token conservation & tile-alignment padding upper bound `(B_tile - 1) * E` across all (E, s).
3. Exact CF token conservation (`processed + dropped == total`) and hot-expert drop lower bound `n_max - C <= dropped`.
4. Crossover skew thresholds `s*` and QA-cost dominance of DropLess-MegaOpt over Fixed CF=1.0/1.25/1.5 & Dense-Max-Pad.
5. All 4 graveyard failure modes (Fixed CF=1.0 collapse, Fixed CF=1.5 double tax, Naive Dense-Max-Pad 137x blowup, Oversized-Tile B=512 4.56x waste).
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    MoEConfig,
    eval_dropless_megablocks,
    eval_fixed_cf,
    eval_naive_dense_max_expert,
    find_crossover_skew,
    generate_zipf_expert_loads,
    run_benchmark_suite,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())

    assert not re.search(r"\bimport\s+Mathlib\b", code_only), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"\baxiom\b", code_only), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    print(f"[PASS] Lean 4 pure-Init verification: {len(theorems)} theorems verified, 0 errors.")
    return len(theorems)


def check_formal_invariants_empirically() -> None:
    cfg = MoEConfig()
    for E in (64, 128, 256):
        for s in (0.0, 0.4, 0.8, 1.2, 1.6, 1.8):
            loads = generate_zipf_expert_loads(E, cfg.total_assignments, s, cfg.seed)
            r_mega = eval_dropless_megablocks(cfg, loads, s)

            # Theorem 2 & 3: Zero drops and exact padding upper bound <= (B - 1) * E
            assert r_mega.dropped_tokens == 0
            assert r_mega.processed_tokens == cfg.total_assignments
            assert r_mega.padded_slots >= cfg.total_assignments
            assert r_mega.padding_waste_slots <= (cfg.b_tile - 1) * E

            # Theorem 4 & 5: CF conservation and hot-expert drop lower bound
            for cf in (1.00, 1.25, 1.50):
                C = int(math.ceil(cf * cfg.total_assignments / float(E)))
                r_cf = eval_fixed_cf(cfg, loads, s, cf)
                assert r_cf.processed_tokens + r_cf.dropped_tokens == cfg.total_assignments
                n_max = int(loads.max())
                assert r_cf.dropped_tokens >= max(0, n_max - C)

            # Theorem 7: Naive Dense-Max-Pad >= total assignments
            r_dm = eval_naive_dense_max_expert(cfg, loads, s)
            assert r_dm.padded_slots == E * int(loads.max())
            assert r_dm.padded_slots >= cfg.total_assignments
    print("[PASS] All formal conservation, tile-padding (B-1)*E, and CF drop lower-bound invariants verified.")


def check_crossover_and_dominance() -> None:
    cfg = MoEConfig()
    suite = run_benchmark_suite(cfg)

    for E in (64, 128, 256):
        s_star_100 = find_crossover_skew(cfg, E, 1.00)
        s_star_125 = find_crossover_skew(cfg, E, 1.25)
        assert s_star_100 <= 0.20, f"Unexpectedly high s*(CF=1.0)={s_star_100} for E={E}"
        assert s_star_125 <= 0.20, f"Unexpectedly high s*(CF=1.25)={s_star_125} for E={E}"

        # Above crossover (s >= 0.4), MegaBlocks strictly beats all baselines in QA-cost
        for s in (0.4, 0.8, 1.2, 1.6, 1.8):
            r_mega = suite[(E, s)]["megablocks"]
            r_cf10 = suite[(E, s)]["cf_100"]
            r_cf125 = suite[(E, s)]["cf_125"]
            r_cf15 = suite[(E, s)]["cf_150"]
            r_dm = suite[(E, s)]["dense_max"]
            assert r_mega.quality_adjusted_cost < r_cf10.quality_adjusted_cost
            assert r_mega.quality_adjusted_cost < r_cf125.quality_adjusted_cost
            assert r_mega.quality_adjusted_cost < r_cf15.quality_adjusted_cost
            assert r_mega.quality_adjusted_cost < r_dm.quality_adjusted_cost

    # Graveyard failure mode thresholds
    assert suite[(64, 1.2)]["cf_100"].drop_rate_pct > 50.0
    assert suite[(64, 1.2)]["cf_150"].drop_rate_pct > 45.0
    assert suite[(256, 1.8)]["dense_max"].compute_overhead_ratio > 100.0
    assert suite[(256, 1.2)]["mega_b512"].compute_overhead_ratio > 4.0

    print(
        f"[PASS] Crossover thresholds & Pareto dominance verified: "
        f"E=64 s*={find_crossover_skew(cfg, 64, 1.0):.2f}; "
        f"E=256 s=1.8 Dense-Max={suite[(256, 1.8)]['dense_max'].compute_overhead_ratio:.1f}x vs "
        f"MegaBlocks={suite[(256, 1.8)]['megablocks'].compute_overhead_ratio:.2f}x."
    )


def main() -> int:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_formal_invariants_empirically()
    check_crossover_and_dominance()
    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
