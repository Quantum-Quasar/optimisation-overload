"""Standalone verification suite for Lean 4 Bellman Optimality & Quadrangle DP."""

from pathlib import Path
import re
import subprocess
import sys

import sim

ROOT = Path(__file__).resolve().parent
PROOFS_FILE = ROOT / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def verify_lean_proofs() -> int:
    assert PROOFS_FILE.exists(), f"Missing {PROOFS_FILE}"
    src = PROOFS_FILE.read_text(encoding="utf-8")

    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--.*", "", stripped)

    assert not re.search(r"\bimport\s+Mathlib\b", stripped), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", stripped), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", stripped, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.MULTILINE)
    assert len(theorems) >= 16, f"Expected >= 16 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")

    print(f"[PASS] Lean 4 pure Init verification ({len(theorems)} theorems, 0 sorry, 0 axiom, 0 Mathlib)")
    return len(theorems)


def verify_audits_and_diagnostics() -> None:
    data = sim.run_all_audits()

    for name, res in data["shortest_path"].items():
        assert res["certified_optimal"] is True, f"{name}: dual certificate failed"
        assert res["dual_violations"] == 0 and res["tight_violations"] == 0
        print(f"[PASS] {name:<26} reachable={res['reachable']} certified_optimal=True")

    for m in data["monge_dp"]:
        assert m["monge_verified"] is True, f"N={m['N']}: Monge check failed"
        assert m["optima_monotone"] is True, f"N={m['N']}: Optima not monotone"
        assert m["dc_exact"] is True and m["smawk_exact"] is True
        assert m["dc_speedup_x"] > 25.0 and m["smawk_speedup_x"] > 24.0
        print(
            f"[PASS] Monge N={m['N']:<3} DC={m['dc_speedup_x']:5.2f}x "
            f"SMAWK={m['smawk_speedup_x']:5.2f}x exact=True"
        )

    diag = data["diagnostics"]
    assert diag["dijkstra_neg_edge_certified"] is False
    assert diag["dijkstra_neg_edge_dist_v4"] == 5.0
    assert diag["bellman_ford_neg_edge_certified"] is True
    assert diag["bellman_ford_neg_edge_dist_v4"] == -4.0
    assert diag["negative_cycle_detected"] is True
    assert diag["memo_collapse_n30_x"] > 86000.0
    assert diag["greedy_coin_suboptimality_x"] == 1.5
    print(
        "[PASS] Graveyard diagnostics verified "
        f"(dijk_neg_fail={not diag['dijkstra_neg_edge_certified']}, "
        f"neg_cyc={diag['negative_cycle_detected']}, "
        f"memo_n30={diag['memo_collapse_n30_x']:.1f}x, "
        f"greedy_coin={diag['greedy_coin_suboptimality_x']:.2f}x)"
    )


def main() -> int:
    verify_lean_proofs()
    verify_audits_and_diagnostics()
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
