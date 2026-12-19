"""Full deterministic verification suite for `frontier-opt-r3-jacobi-lookahead-fixedpoint`.

Checks:
1. Pure Lean 4 `Init` proofs via `/home/spark/.elan/bin/lean proofs.lean` (>=10 theorems, 0 sorry, 0 Mathlib, 0 axioms).
2. 100% bit-exact greedy equivalence across code_json, prose, and high_entropy workloads.
3. 2.62x–3.33x forward-pass reduction for Lookahead-NGram with zero draft model.
4. All graveyard failure modes (Ungated parallel corruption, High-entropy collapse, Oversized W=64 compute burn, Unpooled Jacobi stagnation).
Exits 0 on PASS.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim import run_benchmark_suite


def verify_lean() -> int:
    lean_file = HERE / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    raw = lean_file.read_text()
    code_only = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    code_only = re.sub(r"--.*", "", code_only)
    assert "sorry" not in code_only, "proofs.lean contains sorry"
    assert "import Mathlib" not in code_only, "proofs.lean must not import Mathlib"
    assert "axiom " not in code_only, "proofs.lean contains custom axioms"

    thm_count = len(re.findall(r"^\s*theorem\s+", code_only, flags=re.M))
    assert thm_count >= 10, f"Expected >=10 public theorems, found {thm_count}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean binary not found"
        lean_bin = found

    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"
    print(f"[PASS] Lean 4 proofs verified ({thm_count} public Init theorems, 0 sorry, 0 custom axioms)")
    return thm_count


def _by_prefix(rows: list[dict], prefix: str) -> dict:
    for r in rows:
        if r["method"].startswith(prefix):
            return r
    raise KeyError(prefix)


def main() -> int:
    t0 = time.time()
    verify_lean()

    suite = run_benchmark_suite(gen_len=160)
    for mode, rows in suite.items():
        jac = _by_prefix(rows, "Jacobi-FixedPoint(W=8)")
        lah = _by_prefix(rows, "Lookahead-NGram")
        assert jac["bit_exact"] and lah["bit_exact"], f"Bit-exactness violated on {mode}"
        assert jac["forward_passes"] <= 160 and lah["forward_passes"] <= 160

    c_lah = _by_prefix(suite["code_json"], "Lookahead-NGram")
    p_lah = _by_prefix(suite["prose"], "Lookahead-NGram")
    h_lah = _by_prefix(suite["high_entropy"], "Lookahead-NGram")
    c_ung = _by_prefix(suite["code_json"], "Ungated-Parallel-Graveyard")
    c_big = _by_prefix(suite["code_json"], "Jacobi-FixedPoint(W=64)")

    assert c_lah["speedup_vs_seq"] >= 3.0
    assert p_lah["speedup_vs_seq"] >= 2.5
    assert h_lah["speedup_vs_seq"] < 1.1
    assert not c_ung["bit_exact"] and c_ung["exact_matches"] < 20
    assert c_big["avg_verify_width"] > 45.0

    print(
        f"[PASS] code_json (T=160): Lookahead-NGram={c_lah['forward_passes']} passes "
        f"({c_lah['tokens_per_pass']:.3f} tok/pass, {c_lah['speedup_vs_seq']:.2f}x, 160/160 exact, AvgW={c_lah['avg_verify_width']})"
    )
    print(
        f"[PASS] prose (T=160): Lookahead-NGram={p_lah['forward_passes']} passes "
        f"({p_lah['tokens_per_pass']:.3f} tok/pass, {p_lah['speedup_vs_seq']:.2f}x, 160/160 exact)"
    )
    print(
        f"[PASS] Graveyard probes: Ungated={c_ung['exact_matches']}/160 exact | "
        f"High-Entropy Lookahead={h_lah['speedup_vs_seq']:.2f}x | Oversized W=64 AvgW={c_big['avg_verify_width']}"
    )

    elapsed = time.time() - t0
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
