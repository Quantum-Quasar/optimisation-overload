"""Deterministic verification entrypoint for grad-clip-global-norm-fused-allr."""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    run_benchmark_suite,
    verify_global_clip_parity_and_local_distortion,
)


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

    parity = verify_global_clip_parity_and_local_distortion(seed=42)
    assert parity["fused_max_abs_err"] < 1e-13, f"Fused parity failed: {parity}"
    assert parity["fused_cosine_sim"] > 0.999999999999
    assert parity["local_d3_cosine_sim"] < 0.50, f"D3 must show severe direction distortion: {parity}"
    assert parity["local_d3_rel_l2_err"] > 0.80

    suite = run_benchmark_suite()
    for name, res in suite.items():
        a1 = res["A1_FusedSingleAllR"]
        a2 = res["A2_AsyncOverlapClip"]
        d1 = res["D1_PerLayerAllReduce"]
        d2 = res["D2_UnfusedHostSync"]
        d3 = res["D3_LocalPerRankClip"]

        assert a1["allreduce_count"] == 1.0 and a1["host_sync_count"] == 0.0 and a1["exact_global_norm"] == 1.0
        assert a2["allreduce_count"] == 1.0 and a2["host_sync_count"] == 0.0 and a2["exact_global_norm"] == 1.0
        assert d3["exact_global_norm"] == 0.0
        assert a2["clip_ms"] < a1["clip_ms"] < d2["clip_ms"] < d1["clip_ms"]
        assert d1["clip_ms"] / a2["clip_ms"] >= 8.0, f"{name}: D1 speedup check failed"
        assert d2["clip_ms"] / a2["clip_ms"] >= 5.0, f"{name}: D2 speedup check failed"

    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "grad-clip-global-norm-fused-allr"

    print(
        f"PASS: grad-clip-global-norm-fused-allr | lean_theorems={thm_count} | "
        f"fused_err={parity['fused_max_abs_err']:.2e} | D3_cos={parity['local_d3_cosine_sim']:.4f}"
    )


if __name__ == "__main__":
    main()
