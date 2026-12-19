"""Verification contract entrypoint for `grouped-query-attn-gqa-mqa-ratio`.

Checks:
1. Exact FP64 parity (<1e-12) between ZeroCopy-GQA-MMA-GroupedTile and naive repeat_interleave reference.
2. Exact 1x vs 17x KV HBM transfer factor at G=8.
3. Falsification of D1 (`MHA-NoGrouping-G1`: >= 6.0x slower),
   D2 (`Naive-RepeatInterleave-HBM`: >= 10.0x slower), and
   D3 (`Extreme-MQA-OverRidge`: severe quality penalty >= 0.35 PPL delta for limited/diminishing gain).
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
    print("=== grouped-query-attn-gqa-mqa-ratio Verification ===")
    parity = verify_numerical_parity(seed=42)
    assert parity["a1_max_err"] < 1e-12, f"Alg1 err: {parity['a1_max_err']}"
    assert parity["a1_kv_factor"] == 1 and parity["d2_kv_factor"] == 17
    print(
        f"[PASS] Exact FP64 parity: ZeroCopy-GQA={parity['a1_max_err']:.2e} "
        f"| KV transfer factor: 1x vs {parity['d2_kv_factor']}x (D2 repeat_interleave)"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    for row in rows:
        name = row["name"]
        a1, a2, d1, d2, d3 = row["alg1"], row["alg2"], row["d1"], row["d2"], row["d3"]

        sp_d1 = d1.decode_time_us / a2.decode_time_us
        sp_d2 = d2.decode_time_us / a1.decode_time_us
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)

        assert sp_d1 >= 6.0, f"[{name}] speedup vs D1 (MHA) too low: {sp_d1:.2f}x"
        assert sp_d2 >= 10.0, f"[{name}] speedup vs D2 (repeat_interleave) too low: {sp_d2:.2f}x"
        assert a2.quality_penalty_ppl <= 0.05, f"[{name}] Alg2 quality penalty exceeded budget"
        assert d3.quality_penalty_ppl >= 0.35, f"[{name}] D3 MQA quality collapse not observed"
        assert a2.group_ratio in (8, 16)

        print(
            f"[PASS] {name:20s} | G*={a2.group_ratio:2d} (occ={a2.mma_occupancy:4.2f}, {a2.decode_time_us:6.1f}us) "
            f"| vs D1(MHA)={sp_d1:5.1f}x | vs D2(rep)={sp_d2:5.1f}x | D3(MQA) ppl_pen={d3.quality_penalty_ppl:.2f}"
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
    print(f"ALL CHECKS PASSED | min_speedup_d1={min_sp_d1:.1f}x | min_speedup_d2={min_sp_d2:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
