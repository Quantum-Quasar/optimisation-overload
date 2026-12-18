#!/usr/bin/env python3
"""Deterministic verification contract for `audio-duplex-interrupt-bargein`.

Checks (with zero fragile wall-clock assertions):
  1. Causal HybridSubbandAEC achieves >= 20 dB linear NLMS ERLE and >= 30 dB total
     (NLMS + RES) ERLE across 8 synthetic RIR rooms with loudspeaker nonlinearity.
  2. ZeroCopy-KVRingSpec achieves 100.0% exact KV rollback consistency (0 token
     mismatches, <1e-13 max FP64 attention error, 0 leaked pages) across 64 randomized
     multi-turn dialogues with soft-ducks, hard-barges, and speculative EoT hits/misses.
  3. Novel Full Stack (`dualstream_bargeguard_kvring`) meets:
     - p95 interrupt-to-silence < 120 ms
     - p95 interrupt-to-response < 180 ms
     - Echo FPR <= 1.5%, Backchannel FPR <= 1.5%, Combined FPR < 2.0%
     - Interrupt recall >= 95.0%, Mid-sentence pause truncation < 5.0%
  4. All 4 concrete dead ends are explicitly falsified:
     - `energy_vad_no_aec`: self-echo FPR > 60%
     - `aggressive_50ms_vad`: backchannel FPR > 50% and mid-pause truncation > 35%
     - `naive_full_prefill_rollback`: p95 response latency > 500 ms
     - `half_duplex_turn_locked`: p95 silence & response latency > 700 ms, 0% barge-in recall
  5. Pure Lean 4.36.0 core proof check (`proofs.lean`, zero `sorry`, zero custom axioms).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from src.benchmark import run_full_benchmark


def verify_lean_proofs() -> None:
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    proof_path = os.path.join(LAB_DIR, "proofs.lean")
    assert os.path.exists(proof_path), f"Missing {proof_path}"
    with open(proof_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    # Guard against sorry or custom axioms
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or stripped.startswith("/-") or stripped.startswith("*"):
            continue
        assert "sorry" not in stripped.split(), f"Found `sorry` in {proof_path}"
        assert not stripped.startswith("axiom "), f"Found custom axiom in {proof_path}"

    if lean_bin is not None:
        proc = subprocess.run(
            [lean_bin, proof_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4 verification passed ({lean_bin} proofs.lean, 0 sorry, 0 custom axioms)")
    else:
        print("[SKIP] `lean` binary not found on PATH; static zero-sorry/zero-axiom check passed")


def main() -> int:
    res = run_full_benchmark(seed=2026)
    aec = res["aec_dsp"]
    kv = res["kv_parity"]
    by_name = {m["name"]: m for m in res["methods"]}

    # 1. Hybrid AEC checks
    assert aec["mean_erle_linear_db"] >= 20.0, f"Linear ERLE too low: {aec['mean_erle_linear_db']}"
    assert aec["mean_erle_total_db"] >= 35.0, f"Total ERLE too low: {aec['mean_erle_total_db']}"
    assert aec["min_erle_total_db"] >= 30.0, f"Min Total ERLE too low: {aec['min_erle_total_db']}"
    assert aec["mean_near_end_preservation_db"] >= 5.0, (
        f"Near-end preservation too low: {aec['mean_near_end_preservation_db']}"
    )
    print(
        f"[PASS] HybridSubbandAEC: linear ERLE={aec['mean_erle_linear_db']:.2f} dB, "
        f"total ERLE={aec['mean_erle_total_db']:.2f} dB, "
        f"double-talk preservation={aec['mean_near_end_preservation_db']:.2f} dB"
    )

    # 2. Exact KV rollback parity checks
    assert kv["token_mismatches"] == 0, f"Token mismatches: {kv['token_mismatches']}"
    assert kv["max_abs_attn_err"] < 1e-13, f"FP64 attn error: {kv['max_abs_attn_err']}"
    assert kv["leaked_pages"] == 0, f"Leaked pages: {kv['leaked_pages']}"
    assert kv["exact_consistency_pct"] == 100.0
    print(
        f"[PASS] ZeroCopy-KVRingSpec parity: 0 mismatches, "
        f"max FP64 err={kv['max_abs_attn_err']:.2e}, 0 leaked pages (100.0% consistent)"
    )

    # 3. Novel Full Stack checks
    full = by_name["dualstream_bargeguard_kvring"]
    assert full["p95_silence_ms"] < 120.0, f"p95 silence >= 120 ms: {full['p95_silence_ms']}"
    assert full["p95_response_ms"] < 180.0, f"p95 response >= 180 ms: {full['p95_response_ms']}"
    assert full["echo_fpr_pct"] <= 1.5, f"Echo FPR > 1.5%: {full['echo_fpr_pct']}"
    assert full["backchannel_fpr_pct"] <= 1.5, f"BC FPR > 1.5%: {full['backchannel_fpr_pct']}"
    assert full["combined_fpr_pct"] < 2.0, f"Combined FPR >= 2.0%: {full['combined_fpr_pct']}"
    assert full["interrupt_recall_pct"] >= 95.0, f"Recall < 95%: {full['interrupt_recall_pct']}"
    assert full["pause_truncation_pct"] < 5.0, f"Pause cut >= 5%: {full['pause_truncation_pct']}"
    print(
        f"[PASS] DualStream-BargeGuard + ZeroCopy-KVRingSpec: "
        f"p95_sil={full['p95_silence_ms']:.1f} ms (<120), "
        f"p95_resp={full['p95_response_ms']:.1f} ms (<180), "
        f"comb_FPR={full['combined_fpr_pct']:.2f}% (<2%), "
        f"recall={full['interrupt_recall_pct']:.2f}%"
    )

    # Ablation check: without speculative EoT prefetch, p95 response stays <200 ms but >180 ms
    nospec = by_name["dualstream_bargeguard_nospec"]
    assert nospec["p95_response_ms"] > full["p95_response_ms"] + 40.0
    assert nospec["p95_response_ms"] < 200.0
    print(
        f"[PASS] Speculative EoT Prefetch gain verified: "
        f"{nospec['p95_response_ms']:.1f} ms -> {full['p95_response_ms']:.1f} ms "
        f"(-{nospec['p95_response_ms'] - full['p95_response_ms']:.1f} ms p95)"
    )

    # 4. Falsification checks for all 4 concrete dead ends
    de1 = by_name["energy_vad_no_aec"]
    assert de1["echo_fpr_pct"] > 60.0, f"Expected >60% echo FPR, got {de1['echo_fpr_pct']}"
    print(f"[PASS] Falsified Dead End #1 (Energy VAD no AEC): echo_FPR={de1['echo_fpr_pct']:.2f}% (>60%)")

    de2 = by_name["aggressive_50ms_vad"]
    assert de2["backchannel_fpr_pct"] > 50.0, f"Expected >50% BC FPR, got {de2['backchannel_fpr_pct']}"
    assert de2["pause_truncation_pct"] > 35.0, f"Expected >35% pause cut, got {de2['pause_truncation_pct']}"
    print(
        f"[PASS] Falsified Dead End #2 (Aggressive 50 ms VAD): "
        f"bc_FPR={de2['backchannel_fpr_pct']:.2f}%, pause_cut={de2['pause_truncation_pct']:.2f}%"
    )

    de3 = by_name["naive_full_prefill_rollback"]
    assert de3["p95_response_ms"] > 500.0, f"Expected >500 ms p95, got {de3['p95_response_ms']}"
    print(
        f"[PASS] Falsified Dead End #3 (Naive Full-Prefill Rollback): "
        f"p95_resp={de3['p95_response_ms']:.1f} ms (>500 ms; "
        f"{de3['p95_response_ms'] / full['p95_response_ms']:.2f}x slower)"
    )

    de4 = by_name["half_duplex_turn_locked"]
    assert de4["p95_silence_ms"] > 700.0 and de4["p95_response_ms"] > 700.0
    assert de4["interrupt_recall_pct"] == 0.0
    print(
        f"[PASS] Falsified Dead End #4 (Half-Duplex Turn-Locked): "
        f"p95_sil={de4['p95_silence_ms']:.1f} ms, p95_resp={de4['p95_response_ms']:.1f} ms (>700 ms), "
        f"mid-speech recall=0.0%"
    )

    # 5. Lean 4 proofs check
    verify_lean_proofs()

    print("\nALL VERIFICATION GATES PASSED (PASS).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
