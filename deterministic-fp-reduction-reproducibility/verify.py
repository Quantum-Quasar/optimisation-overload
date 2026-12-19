#!/usr/bin/env python3
"""Full verification suite for BitDet-FPReduce (deterministic-fp-reduction-reproducibility).

Checks:
1. Pure Lean 4 Init-only formal proofs (`proofs.lean`: >=8 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. BitDet-FPReduce achieves 0.0% bitwise mismatch, 0 ULP spread, 0 batch-invariance mismatch,
   <1e-6 FP64 error, and <=1.15x overhead vs atomic-add across all (B, K) points.
3. RLVR greedy logit-flip stress: BitDet-FPReduce = 0.0% flip rate vs Atomic-Add > 50%.
4. Graveyard failure modes verified (int32 overflow = 4096.0, dynamic split-K ULP mismatch > 0,
   serial span blowup > 1000x at K=16384).
"""

import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import sim


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    text = lean_file.read_text(encoding="utf-8")
    code = re.sub(r"/-.*?-/", "", text, flags=re.S)
    code = re.sub(r"--.*", "", code)

    assert re.search(r"\bimport\s+Mathlib", code) is None, "Forbidden Mathlib import"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.M)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([str(lean_bin), str(lean_file)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    num_theorems = verify_lean_proofs()
    print(f"[PASS] Lean 4 Init-only proofs: {num_theorems} theorems verified (0 Mathlib, 0 sorry, 0 axioms)")

    data = sim.run_all()
    rows = data["rows"]
    rlvr = data["rlvr"]
    diag = data["diagnostics"]

    bitdet_rows = [r for r in rows if r["method"] == "bitdet_fpreduce"]
    atomic_rows = [r for r in rows if r["method"] == "atomic_add_nondet"]
    assert len(bitdet_rows) == 9  # 3 batch sizes x 3 lengths

    for r in bitdet_rows:
        assert r["bitwise_mismatch_rate"] == 0.0
        assert r["max_ulp_spread"] == 0
        assert not r["batch_invariance_mismatch"]
        assert r["mean_abs_err_vs_fp64"] < 1e-6
        assert r["overhead_vs_atomic"] <= 1.15

    for r in atomic_rows:
        assert r["bitwise_mismatch_rate"] > 0.5
        assert r["max_ulp_spread"] > 1000

    b32_16k = next(r for r in bitdet_rows if r["batch_size"] == 32 and r["k"] == 16384)
    a32_16k = next(r for r in atomic_rows if r["batch_size"] == 32 and r["k"] == 16384)
    print(
        f"[PASS] B=32, K=16384: BitDet BitMis=0.0% (0 ULP, err={b32_16k['mean_abs_err_vs_fp64']:.2e}, "
        f"{b32_16k['overhead_vs_atomic']:.2f}x atomic) vs Atomic BitMis={a32_16k['bitwise_mismatch_rate']*100:.1f}% "
        f"(MaxULP={a32_16k['max_ulp_spread']}, err={a32_16k['mean_abs_err_vs_fp64']:.2e})"
    )

    assert rlvr["bitdet_logit_flip_rate"] == 0.0
    assert rlvr["atomic_logit_flip_rate"] > 0.5
    print(
        f"[PASS] RLVR greedy logit-flip (40 trials): BitDet={rlvr['bitdet_logit_flip_rate']*100:.1f}% "
        f"vs Atomic={rlvr['atomic_logit_flip_rate']*100:.1f}%"
    )

    assert diag["int32_overflow_abs_err"] > 4000.0
    assert diag["dyn_splitk_mismatch"] == 1.0
    assert diag["dyn_splitk_b1_vs_b32_ulp"] > 0
    assert diag["serial_vs_bitdet_span_ratio_k16384"] > 1000.0
    print(
        f"[PASS] Graveyard probes: int32_err={diag['int32_overflow_abs_err']:.1f}, "
        f"dyn_splitK_ULP={int(diag['dyn_splitk_b1_vs_b32_ulp'])}, "
        f"serial_span={diag['serial_vs_bitdet_span_ratio_k16384']:.1f}x"
    )

    dt = time.perf_counter() - t0
    print(f"[PASS] BitDet-FPReduce verification suite complete in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
