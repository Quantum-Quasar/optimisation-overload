"""Verification entrypoint for `retrieval-augmented-spec-decoding/`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite  # noqa: E402


def verify() -> int:
    res = run_benchmark_suite()

    # 1. Verify Algo 1: SuffixAutomatonPLDPlus
    assert res["sam_states"] <= res["sam_state_bound"], "SAM exceeded 2n - 1 state bound"
    assert res["sam_hits"] == 20, f"Expected 20/20 exact SAM hits, got {res['sam_hits']}"
    assert res["sam_vs_f1_ops_speedup"] > 200.0, (
        f"Expected >200x lookup speedup vs F1, got {res['sam_vs_f1_ops_speedup']:.1f}x"
    )

    # 2. Verify Algo 2: CorpusTrieRESTSpecDecoder
    assert res["trie_branches_found"] == 2, f"Expected 2 REST branches, got {res['trie_branches_found']}"
    assert res["trie_top_branch_match"] is True, "REST top branch did not match expected continuation"
    assert res["exact_lossless_tvd"] < 1e-15, f"Expected TVD=0, got {res['exact_lossless_tvd']}"
    assert res["algo_expected_speedup"] > 3.0, f"Expected >3x speedup, got {res['algo_expected_speedup']}"

    # 3. Verify Falsified Dead Ends
    assert res["f1_linear_scan_ops"] > 50000, f"Expected F1 >50k scan ops, got {res['f1_linear_scan_ops']}"
    assert res["f2_lossy_tvd"] > 0.15, f"Expected F2 lossy TVD > 0.15, got {res['f2_lossy_tvd']:.4f}"
    assert res["f3_unbounded_gamma_speedup"] < 0.6, (
        f"Expected F3 net slowdown < 0.6x, got {res['f3_unbounded_gamma_speedup']:.3f}x"
    )

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "sam_states": res["sam_states"],
        "sam_state_bound": res["sam_state_bound"],
        "sam_hits": res["sam_hits"],
        "sam_lookup_ops": res["sam_lookup_ops"],
        "f1_linear_scan_ops": res["f1_linear_scan_ops"],
        "sam_vs_f1_ops_speedup": round(res["sam_vs_f1_ops_speedup"], 1),
        "trie_branches_found": res["trie_branches_found"],
        "trie_lookup_ops": res["trie_lookup_ops"],
        "exact_lossless_tvd": res["exact_lossless_tvd"],
        "f2_lossy_tvd": round(res["f2_lossy_tvd"], 4),
        "algo_expected_speedup": round(res["algo_expected_speedup"], 3),
        "f3_unbounded_gamma_speedup": round(res["f3_unbounded_gamma_speedup"], 3),
    }
    print("PASS: retrieval-augmented-spec-decoding")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
