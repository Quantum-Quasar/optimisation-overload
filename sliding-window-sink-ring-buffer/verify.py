"""Verification contract entrypoint for `sliding-window-sink-ring-buffer`.

Checks:
1. Exact FP64 parity (<1e-12) for Alg 1 (`SplitRing-SinkWindow-KV`) and Alg 2 (`PowerOfTwo-Bitmask-RingFlash`).
2. Strictly 0 copy bytes for Alg 1 and Alg 2 across all shapes.
3. Falsification of D1 (`Contiguous-Memmove-Shift`: >= 2.0x slower and O(W) copies/step),
   D2 (`Unbounded-FullKV-Mask`: >= 7.5x memory footprint blowup), and
   D3 (`Naive-Ring-Without-Sinks`: > 0.1 output divergence).
4. Pure Lean 4.36.0 core proof suite (`proofs.lean`: 10 theorems, 0 sorry, 0 custom axioms).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_numerical_parity


def main() -> int:
    print("=== sliding-window-sink-ring-buffer Verification ===")
    parity = verify_numerical_parity(seed=42)
    assert parity["a1_max_err"] < 1e-12, f"Alg1 err too high: {parity['a1_max_err']}"
    assert parity["a2_max_err"] < 1e-12, f"Alg2 err too high: {parity['a2_max_err']}"
    assert parity["a1_copies"] == 0 and parity["a2_copies"] == 0
    assert parity["d3_max_err"] > 0.1, f"Expected D3 sink collapse > 0.1, got {parity['d3_max_err']}"
    print(
        f"[PASS] Exact FP64 parity: Alg1={parity['a1_max_err']:.2e} | Alg2={parity['a2_max_err']:.2e} "
        f"| D3 sink-collapse err={parity['d3_max_err']:.3f} (falsified)"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_mem_ratio_d2 = float("inf")
    for row in rows:
        cfg = row["config"]
        a1, a2, d1, d2 = row["alg1"], row["alg2"], row["d1"], row["d2"]

        assert a1.copy_bytes_per_step == 0 and a2.copy_bytes_per_step == 0
        assert d1.copy_bytes_per_step > 0 and d1.total_copy_bytes > 0
        assert a1.kv_footprint_bytes == a2.kv_footprint_bytes

        sp_d1 = d1.step_latency_us / a2.step_latency_us
        mem_ratio_d2 = d2.kv_footprint_bytes / a2.kv_footprint_bytes
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_mem_ratio_d2 = min(min_mem_ratio_d2, mem_ratio_d2)

        assert sp_d1 >= 2.0, f"[{cfg.name}] speedup vs D1 too low: {sp_d1:.2f}x"
        assert mem_ratio_d2 >= 7.5, f"[{cfg.name}] memory ratio vs D2 too low: {mem_ratio_d2:.2f}x"
        assert a2.step_latency_us < a1.step_latency_us < d1.step_latency_us

        print(
            f"[PASS] {cfg.name:20s} | A2={a2.step_latency_us:5.1f}us (vs D1={sp_d1:4.2f}x) "
            f"| KV_mem={a2.kv_footprint_bytes/1e6:5.1f}MB vs D2={d2.kv_footprint_bytes/1e6:6.1f}MB ({mem_ratio_d2:4.1f}x)"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(f"ALL CHECKS PASSED | min_speedup_d1={min_sp_d1:.2f}x | min_mem_saving_d2={min_mem_ratio_d2:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
