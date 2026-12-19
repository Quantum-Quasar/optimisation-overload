"""Deterministic verification entrypoint for context-parallel-zigzag-ring."""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite, verify_zigzag_attention_parity  # noqa: E402


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    text = lean_file.read_text(encoding="utf-8")
    assert "sorry" not in text, "Found sorry in proofs.lean"
    assert "axiom " not in text, "Found custom axiom in proofs.lean"
    assert "import Mathlib" not in text, "Mathlib import forbidden"
    thm_count = sum(1 for line in text.splitlines() if line.strip().startswith("theorem "))
    assert thm_count >= 8, f"Expected >= 8 theorems, found {thm_count}"
    res = subprocess.run(["/usr/bin/lean", str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean failed: {res.stdout}\n{res.stderr}"
    return thm_count


def main() -> None:
    thm_count = verify_lean_proofs()

    max_err, work = verify_zigzag_attention_parity(seed=42, cp_size=4, seq_len=64, head_dim=16)
    assert max_err < 1e-13, f"FP64 causal attention parity failed: {max_err}"
    assert len(set(work.values())) == 1, f"Zigzag work must be identically equal across ranks: {work}"

    suite = run_benchmark_suite()
    for name, res in suite.items():
        a1 = res["A1_ZigzagSymmetric"]
        a2 = res["A2_ZigzagDoubleBuf"]
        d1 = res["D1_ContiguousRing"]
        d2 = res["D2_UnmaskedFullRing"]
        d3 = res["D3_StridedTokenSplit"]

        assert a1["imbalance_ratio"] == 1.0 and a1["bubble_pct"] == 0.0
        assert a2["imbalance_ratio"] == 1.0 and a2["exposed_comm_ms"] == 0.0
        assert a2["step_ms"] < a1["step_ms"], f"{name}: A2 must beat sync A1"
        assert d1["step_ms"] / a2["step_ms"] >= 1.87, f"{name}: D1 speedup check failed"
        assert d2["step_ms"] / a2["step_ms"] >= 1.99, f"{name}: D2 2x FLOP waste check failed"
        assert d3["step_ms"] / a2["step_ms"] >= 1.90, f"{name}: D3 strided slowdown check failed"
        assert d1["bubble_pct"] >= 46.0, f"{name}: D1 bubble check failed"

    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "context-parallel-zigzag-ring"

    print(
        f"PASS: context-parallel-zigzag-ring | lean_theorems={thm_count} | "
        f"attn_max_err={max_err:.2e} | rank_work={list(work.values())[0]}"
    )


if __name__ == "__main__":
    main()
