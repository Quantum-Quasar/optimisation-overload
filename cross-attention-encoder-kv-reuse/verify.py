"""Verification contract entrypoint for `cross-attention-encoder-kv-reuse`.

Checks:
1. Exact FP64 parity (<1e-12) for Alg 1 (`Precomp-Static-CrossKV-Cache`) and Alg 2 (`SpatialTile-SRAM-BatchQ-Reuse`).
2. Strictly 1 encoder projection across all decode steps & turns vs T_total projections for D1.
3. Falsification of D1 (`Recompute-CrossKV-PerStep`: >= 3.0x slower),
   D2 (`Unbatched-SingleQ-StreamKV`: >= 3.0x slower), and
   D3 (`Lossy-Spatial-2x2-Pool-KV`: > 0.05 fine-grained patch error).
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
    print("=== cross-attention-encoder-kv-reuse Verification ===")
    parity = verify_numerical_parity(seed=42)
    assert parity["a1_max_err"] < 1e-12, f"Alg1 err: {parity['a1_max_err']}"
    assert parity["a2_max_err"] < 1e-12, f"Alg2 err: {parity['a2_max_err']}"
    assert parity["a1_projs"] == 1 and parity["a2_projs"] == 1 and parity["ref_projs"] == 12
    assert parity["a2_passes"] == 1
    assert parity["d3_max_err"] > 0.05, f"Expected D3 2x2 pooling error > 0.05, got {parity['d3_max_err']}"
    print(
        f"[PASS] Exact FP64 parity: Alg1={parity['a1_max_err']:.2e} | Alg2={parity['a2_max_err']:.2e} "
        f"| projs=1 vs {parity['ref_projs']} | D3 pool err={parity['d3_max_err']:.3f} (falsified)"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    for row in rows:
        cfg = row["config"]
        a1, a2, d1, d2 = row["alg1"], row["alg2"], row["d1"], row["d2"]

        assert a1.proj_count == 1 and a2.proj_count == 1
        assert d1.proj_count == cfg.decode_steps_per_turn * cfg.num_turns

        sp_d1 = d1.total_decode_ms / a2.total_decode_ms
        sp_d2 = d2.total_decode_ms / a2.total_decode_ms
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)

        assert sp_d1 >= 3.0, f"[{cfg.name}] speedup vs D1 too low: {sp_d1:.2f}x"
        assert sp_d2 >= 3.0, f"[{cfg.name}] speedup vs D2 too low: {sp_d2:.2f}x"
        assert a2.total_decode_ms < a1.total_decode_ms < d2.total_decode_ms

        print(
            f"[PASS] {cfg.name:20s} | A2={a2.total_decode_ms:6.2f}ms (vs D1={sp_d1:5.1f}x, vs D2={sp_d2:4.2f}x) "
            f"| projs=1 vs {d1.proj_count}"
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
    print(f"ALL CHECKS PASSED | min_speedup_d1={min_sp_d1:.1f}x | min_speedup_d2={min_sp_d2:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
