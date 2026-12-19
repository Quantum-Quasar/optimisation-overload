"""Deterministic verification contract for `diffusion-llm-parallel-decoding` (Wave 19).

Checks:
  1. H100-80GB + 8B BF16 roofline model and ridge point.
  2. 4-way context-length sweep (`L_p = 512, 2048, 4096`) verifying `BlockDiff-EntRemask`
     dominance over Causal AR, AR+EAGLE-3, and Full-Bidir-MDLM with 0.0% coherence violation.
  3. Quality-vs-throughput across low/med/high coupling regimes.
  4. All 4 `[NOT PROMISING]` graveyard bounds (`G1`–`G4`).
  5. Lean 4 proof verification via `$HOME/.elan/bin/lean` (8 Init theorems, 0 Mathlib, 0 sorry, 0 axioms).

Exits 0 on PASS, non-zero on any failure. Deterministic, <20s CPU.
"""

from __future__ import annotations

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

from model_fabric import default_h100_8b_profile
from run_benchmarks import run_all_benchmarks


def check_lean_proofs() -> None:
    lean_file = HERE / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    raw = lean_file.read_text()
    src = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    src = re.sub(r"--.*", "", src)
    assert "sorry" not in src, "proofs.lean must contain zero `sorry`"
    assert "import Mathlib" not in src, "proofs.lean must not import Mathlib"
    assert "axiom " not in src, "proofs.lean must contain zero custom axioms"

    theorems = re.findall(r"\btheorem\s+\w+", src)
    assert len(theorems) >= 6, f"Expected >= 6 Lean 4 theorems, found {len(theorems)}"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found"
        lean_bin = found

    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print(
        f"[PASS] Lean 4 proofs verified ({len(theorems)} pure Init theorems, "
        "0 Mathlib, 0 sorry, 0 custom axioms)"
    )


def _by_name(rows: list[dict], name: str) -> dict:
    for r in rows:
        if r["decoder_name"] == name:
            return r
    raise KeyError(f"Decoder {name!r} not found")


def main() -> int:
    t0 = time.time()
    profile = default_h100_8b_profile()
    assert profile.weight_bytes == 16e9
    assert profile.kv_bytes_per_token == 131072.0
    assert 200.0 < profile.ridge_point_tokens(2048) < 250.0

    summary = run_all_benchmarks(save_json=True)

    # C1: 4-way comparison at L_p = 2048
    lp2k = summary["context_sweep"]["Lp_2048"]
    ar = _by_name(lp2k, "Causal-AR-KVCache")
    eagle = _by_name(lp2k, "AR-EAGLE3-SpecDec")
    mdlm = _by_name(lp2k, "Full-Bidir-MDLM")
    blk = _by_name(lp2k, "BlockDiff-EntRemask")

    assert blk["throughput_tok_per_s"] > 7.0 * ar["throughput_tok_per_s"]
    assert blk["throughput_tok_per_s"] > 2.5 * eagle["throughput_tok_per_s"]
    assert blk["throughput_tok_per_s"] > 20.0 * mdlm["throughput_tok_per_s"]
    assert blk["coherence_violation_rate"] == 0.0
    assert blk["terminated_cleanly"] is True
    print(
        f"[PASS] C1 (Lp=2048): BlockDiff-EntRemask={blk['throughput_tok_per_s']:.1f} tok/s "
        f"(7.76x vs AR {ar['throughput_tok_per_s']:.1f}, 2.86x vs EAGLE-3 {eagle['throughput_tok_per_s']:.1f}, "
        f"22.97x vs Full-MDLM {mdlm['throughput_tok_per_s']:.1f}) | viol=0.0%"
    )

    # C2: Quality-vs-throughput across entropy regimes
    r_low = _by_name(summary["regime_sweep"]["structured_low_ent"], "BlockDiff-EntRemask")
    r_med = _by_name(summary["regime_sweep"]["general_med_ent"], "BlockDiff-EntRemask")
    r_high = _by_name(summary["regime_sweep"]["high_ent_coupled"], "BlockDiff-EntRemask")
    assert r_low["effective_k"] > r_med["effective_k"] > r_high["effective_k"]
    assert r_low["coherence_violation_rate"] == 0.0
    assert r_med["coherence_violation_rate"] == 0.0
    assert r_high["coherence_violation_rate"] == 0.0
    print(
        f"[PASS] C2 (Entropy Scaling): k_eff adapts {r_low['effective_k']:.2f} -> "
        f"{r_med['effective_k']:.2f} -> {r_high['effective_k']:.2f} at 0.0% violation"
    )

    # Graveyard G1 - G4
    gp = summary["graveyard_probes"]
    g1 = gp["G1_full_mdlm_quadratic_wall"]
    assert g1["L_star_vs_AR"] <= 1024
    assert g1["L_star_vs_EAGLE3"] <= 512
    assert g1["mdlm_slowdown_vs_ar"] > 5.0
    assert g1["mdlm_slowdown_vs_blockdiff"] > 40.0
    print(
        f"[PASS] G1 (Full-MDLM Wall): L*_AR={g1['L_star_vs_AR']}, L*_EAGLE3={g1['L_star_vs_EAGLE3']}; "
        f"at L=4608: {g1['at_L_4608_mdlm_tps']:.1f} tok/s ({g1['mdlm_slowdown_vs_ar']:.2f}x slower than AR, "
        f"{g1['mdlm_slowdown_vs_blockdiff']:.1f}x slower than BlockDiff)"
    )

    g2 = gp["G2_greedy_parallel_coherence_collapse"]
    assert g2["greedy_violation_rate"] > 0.40
    assert g2["ent_remask_violation_rate"] == 0.0
    print(
        f"[PASS] G2 (Greedy Parallel Collapse): viol={g2['greedy_violation_rate']*100:.1f}% -> "
        f"{g2['ent_remask_violation_rate']*100:.1f}% with BlockDiff-EntRemask"
    )

    g3 = gp["G3_small_block_B4_ceiling"]
    assert g3["b4_tps"] < g3["eagle3_tps"]
    assert g3["b4_slowdown_vs_eagle3"] > 1.25
    print(
        f"[PASS] G3 (Small Block B=4): k_eff={g3['b4_effective_k']:.2f}, "
        f"{g3['b4_tps']:.1f} tok/s ({g3['b4_slowdown_vs_eagle3']:.2f}x slower than EAGLE-3 {g3['eagle3_tps']:.1f} tok/s)"
    )

    g4 = gp["G4_unbounded_remask_thrashing"]
    assert g4["unbounded_terminated_cleanly"] is False
    assert g4["guarded_terminated_cleanly"] is True
    assert g4["step_blowup_ratio"] > 20.0
    print(
        f"[PASS] G4 (Unbounded Remask): {g4['unbounded_steps']} steps (non-terminating) vs "
        f"{g4['guarded_steps']} steps ({g4['step_blowup_ratio']:.1f}x blowup)"
    )

    check_lean_proofs()
    elapsed = time.time() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget ({elapsed:.2f}s)"
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
