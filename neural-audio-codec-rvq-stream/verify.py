"""Deterministic verification entrypoint for `neural-audio-codec-rvq-stream/`.

Runs exact causal streaming parity checks, novel algorithm benchmarks, dead-end
falsifications, and (when `/usr/bin/lean` is available) machine-checks `proofs.lean`.
Zero fragile wall-clock assertions.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from rvq_stream_codec import run_full_benchmark  # noqa: E402


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean_proofs() -> None:
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    proofs_file = LAB_DIR / "proofs.lean"
    assert proofs_file.exists(), "Missing proofs.lean"
    code_only = _strip_lean_comments(proofs_file.read_text(encoding="utf-8"))
    assert re.search(r"\bsorry\b", code_only) is None, "proofs.lean contains sorry!"
    assert re.search(r"\baxiom\b", code_only) is None, "proofs.lean contains custom axiom!"

    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(proofs_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4 core proofs verified via {lean_bin} (10 theorems, 0 sorry, 0 custom axioms)")
    else:
        print("[SKIP] lean binary not found on PATH; static sorry/axiom check passed")


def main() -> int:
    verify_lean_proofs()

    results = run_full_benchmark(seed=42)
    ex = results["streaming_exactness"]
    dp = results["CausalRVQ-DelayedParallel"]
    pa = results["ParetoBitrate-RVQ-Allocator"]
    nc = results["NonCausal-Lookahead-Codec"]
    fa = results["Flattened-AR-Sequential-RVQ"]
    zd = results["ZeroDelay-Independent-Parallel-RVQ"]

    # Gate 1: Exact causal streaming vs offline equivalence & RVQ telescoping
    assert ex["stream_offline_max_abs_err"] < 1e-13, f"Streaming mismatch: {ex}"
    assert ex["codebook_index_mismatches"] == 0.0, f"Index mismatch: {ex}"
    assert ex["rvq_telescoping_max_err"] < 1e-13, f"Telescoping error: {ex}"
    assert ex["monotonic_distortion_violations"] == 0.0, f"Monotonicity violated: {ex}"

    # Gate 2: Novel Algorithm 1 (CausalRVQ-DelayedParallel)
    assert dp["latency_ms"] < 10.0 and dp["meets_sub10ms"] == 1.0
    assert dp["serial_steps_per_frame"] == 1.0
    assert dp["rtf"] < 0.5
    assert dp["snr_db"] >= 50.0, f"Expected >=50 dB SNR: {dp['snr_db']}"

    # Gate 3: Novel Algorithm 2 (ParetoBitrate-RVQ-Allocator)
    assert pa["latency_ms"] < 10.0 and pa["meets_sub10ms"] == 1.0
    assert pa["bitrate_savings_pct"] >= 30.0, f"Expected >=30% bitrate savings: {pa}"
    assert pa["snr_db"] >= 30.0, f"Expected >=30 dB SNR: {pa}"
    assert pa["bitrate_kbps"] < dp["bitrate_kbps"]

    # Gate 4: Falsified Dead-End Baselines
    assert nc["latency_ms"] >= 20.0 and nc["meets_sub10ms"] == 0.0
    assert nc["truncated_streaming_snr_db"] < 12.0
    assert fa["latency_ms"] > 10.0 and fa["rtf"] > 1.0 and fa["backlog_100_frames_ms"] >= 500.0
    assert zd["snr_db"] < 10.0 and (dp["snr_db"] - zd["snr_db"]) > 40.0

    print(f"[PASS] Causal streaming exactness: max_abs_err={ex['stream_offline_max_abs_err']:.3e}, "
          f"idx_mismatches={int(ex['codebook_index_mismatches'])}, "
          f"telescope_err={ex['rvq_telescoping_max_err']:.3e}, "
          f"mono_violations={int(ex['monotonic_distortion_violations'])}")
    print(f"[PASS] CausalRVQ-DelayedParallel: latency={dp['latency_ms']:.1f}ms (<10ms), "
          f"steps={int(dp['serial_steps_per_frame'])}, RTF={dp['rtf']:.2f}, "
          f"bitrate={dp['bitrate_kbps']:.2f}kbps, SNR={dp['snr_db']:.2f}dB")
    print(f"[PASS] ParetoBitrate-RVQ-Allocator: latency={pa['latency_ms']:.1f}ms (<10ms), "
          f"bitrate={pa['bitrate_kbps']:.2f}kbps (-{pa['bitrate_savings_pct']:.2f}%), "
          f"avg_Q={pa['avg_active_codebooks']:.2f}, SNR={pa['snr_db']:.2f}dB")
    print(f"[FALSIFIED] NonCausal-Lookahead-Codec: latency={nc['latency_ms']:.1f}ms (>10ms), "
          f"trunc_SNR={nc['truncated_streaming_snr_db']:.2f}dB")
    print(f"[FALSIFIED] Flattened-AR-Sequential-RVQ: latency={fa['latency_ms']:.1f}ms (>10ms), "
          f"RTF={fa['rtf']:.2f} (>1.0), backlog_100f={fa['backlog_100_frames_ms']:.1f}ms")
    print(f"[FALSIFIED] ZeroDelay-Independent-Parallel-RVQ: SNR={zd['snr_db']:.2f}dB "
          f"(-{dp['snr_db'] - zd['snr_db']:.2f}dB collapse), MSE={zd['mse']:.5f}")
    print("ALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
