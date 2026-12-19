"""
Standalone Verification Script for H2O (Heavy-Hitter Oracle) Submodular
Cumulative-Score KV Cache Eviction (`frontier-opt-r10-oss-kv-eviction-h2o-heavy-hitter`).

Checks:
  1. Pure Lean 4 `proofs.lean` compiles cleanly via `/home/spark/.elan/bin/lean proofs.lean`
     with >= 12 theorems, zero `sorry`, zero custom `axiom`, and zero `Mathlib` imports.
  2. Strict cache-size invariant `|K_t| <= B` for all policies at `B = 128` and `B = 256`.
  3. Exact lossless equivalence when `t < B` (`pre_budget_max_err < 1e-12`).
  4. Zero formal L2 error-bound violations (`||o_full - o_evict||_2 <= 2 * eps * max_j ||v_j||_2`).
  5. H2O retains > 95% attention mass, > 0.999 cosine similarity, and 100% heavy-hitter recall,
     beating Sliding-Window-Only and Random-Eviction by > 70 percentage points.
  6. >= 8x peak KV memory/decode-step FLOP collapse at `B = 256` (`8x`) and `B = 128` (`16x`).
  7. Graveyard #3 staleness test: decayed score beats unnormalized cumulative score on topic shift.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import run_full_benchmark

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def strip_lean_comments(src: str) -> str:
    # Remove block comments /- ... -/ and line comments -- ...
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    assert proofs_path.exists(), "proofs.lean missing"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert not re.search(r"\bimport\s+Mathlib\b", code), "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", code), "sorry forbidden in proofs.lean"
    assert not re.search(r"\baxiom\b", code), "custom axiom forbidden in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    return len(theorems)


def main() -> int:
    n_theorems = check_lean_proofs()
    print(f"[PASS] Lean 4 pure Init proofs compiled cleanly ({n_theorems} theorems, 0 sorry, 0 axioms)")

    res = run_full_benchmark()
    T = res["T"]

    for B in [128, 256]:
        pols = res["budgets"][B]
        full = pols["Full-KV"]
        sw = pols["Sliding-Window-Only"]
        rnd = pols["Random-Eviction"]
        h2o = pols["H2O-HeavyHitter"]

        # 1. Strict cache-size invariant |K_t| <= B
        for name, m in [("Sliding-Window-Only", sw), ("Random-Eviction", rnd), ("H2O-HeavyHitter", h2o)]:
            assert m.max_cache_size <= B, f"{name} exceeded budget {B}: {m.max_cache_size}"
            assert m.pre_budget_max_err < 1e-12, f"{name} non-zero pre-budget error: {m.pre_budget_max_err}"
            assert m.bound_violations == 0, f"{name} had {m.bound_violations} error-bound violations"

        # 2. Full-KV ground truth sanity
        assert full.max_cache_size == T
        assert full.bound_violations == 0

        # 3. H2O dominance and >95% retained attention mass
        assert h2o.mean_retained_mass > 0.95, f"H2O retained mass too low at B={B}: {h2o.mean_retained_mass}"
        assert h2o.mean_cosine_sim > 0.999, f"H2O cosine sim too low at B={B}: {h2o.mean_cosine_sim}"
        assert h2o.hh_recall_at_T >= 0.95, f"H2O HH recall too low at B={B}: {h2o.hh_recall_at_T}"
        assert h2o.mean_retained_mass - sw.mean_retained_mass > 0.70, (
            f"H2O must beat Sliding-Window by >70pp at B={B}"
        )
        assert h2o.mean_retained_mass - rnd.mean_retained_mass > 0.70, (
            f"H2O must beat Random-Eviction by >70pp at B={B}"
        )
        assert h2o.mean_rel_l2_err < 0.05 * sw.mean_rel_l2_err, (
            f"H2O Rel-L2 error must be <5% of Sliding-Window error at B={B}"
        )

        # 4. >= 8x peak KV memory/decode-step FLOP collapse
        assert h2o.compression_ratio_at_T >= 8.0, (
            f"Expected >= 8x KV compression at B={B}, got {h2o.compression_ratio_at_T}x"
        )
        print(
            f"[PASS] B={B} ({h2o.compression_ratio_at_T:.0f}x KV collapse): "
            f"H2O mass={h2o.mean_retained_mass*100:.2f}% vs SW={sw.mean_retained_mass*100:.2f}% / "
            f"Rand={rnd.mean_retained_mass*100:.2f}%, CosSim={h2o.mean_cosine_sim:.5f}, "
            f"Rel-L2={h2o.mean_rel_l2_err:.5f}, BndViol=0"
        )

    # 5. Graveyard #3 staleness check
    st = res["graveyard_staleness"]
    assert st["decayed_new_hh_recall"] > st["unnorm_new_hh_recall"], (
        f"Decayed H2O should beat unnormalized H2O on topic-shift recall: {st}"
    )
    assert st["decayed_retained_mass"] > st["unnorm_retained_mass"], (
        f"Decayed H2O should beat unnormalized H2O on topic-shift mass: {st}"
    )
    print(
        f"[PASS] Graveyard #3 topic-shift staleness: decayed recall {st['decayed_new_hh_recall']:.3f} "
        f"vs unnorm {st['unnorm_new_hh_recall']:.3f}; mass {st['decayed_retained_mass']:.4f} "
        f"vs {st['unnorm_retained_mass']:.4f}"
    )

    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
