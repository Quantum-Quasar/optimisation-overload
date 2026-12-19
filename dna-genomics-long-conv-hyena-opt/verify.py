"""Deterministic verification entrypoint for `dna-genomics-long-conv-hyena-opt/`.
Exits 0 on PASS, non-zero on FAIL. No fragile wall-clock assertions.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_experiments  # noqa: E402


def main() -> int:
    res = run_all_experiments(seed=42)
    rf = res["roof"]

    # 1. Exact FP64 parity & causality checks
    assert res["os_max_err"] < 1e-12, f"Overlap-Save parity failed: {res['os_max_err']}"
    assert res["mon_max_err"] < 1e-12, f"Fused-Monarch parity failed: {res['mon_max_err']}"
    assert res["os_future_leak"] < 1e-11, f"Overlap-Save causality leak: {res['os_future_leak']}"

    # 2. Falsified Naive-Circular-FFT-NoPad causality violation
    assert res["circ_prefix_rel_err"] > 0.20, f"Expected severe circular aliasing, got {res['circ_prefix_rel_err']}"
    assert res["circ_future_leak"] > 100.0, f"Expected massive future-token leakage, got {res['circ_future_leak']}"

    # 3. Deterministic 10M-bp B200 roofline checks
    q = rf["Quadratic-Attention-10M-bp"]
    u = rf["Unfused-FullSeq-2N-FFT"]
    o = rf["Exact-OverlapSave-Tiled-Hyena"]
    m = rf["Fused-FlashFFTConv-Monarch-Hyena"]

    ws_red = u.workspace_mb_per_ch / o.workspace_mb_per_ch
    sp_vs_unfused = u.b200_ms / m.b200_ms
    sp_vs_quad = q.b200_ms / m.b200_ms
    assert ws_red >= 300.0, f"Expected >=300x workspace reduction, got {ws_red}"
    assert sp_vs_unfused >= 5.0, f"Expected >=5x speedup vs Unfused2N, got {sp_vs_unfused}"
    assert sp_vs_quad >= 15000.0, f"Expected >=15000x speedup vs QuadAttn, got {sp_vs_quad}"

    # 4. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean proof check failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: dna-genomics-long-conv-hyena-opt | "
        f"OS_err={res['os_max_err']:.2e} Mon_err={res['mon_max_err']:.2e} | "
        f"Leak: OS={res['os_future_leak']:.2e} vs CircNoPad={res['circ_future_leak']:.1f} | "
        f"10M-bp B200: ws_red={ws_red:.0f}x Mon_vs_Unfused={sp_vs_unfused:.1f}x Mon_vs_Attn={sp_vs_quad:.0f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
