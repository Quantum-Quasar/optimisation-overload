#!/usr/bin/env python3
"""Deterministic verification entrypoint for superconducting-sfq-pulse-nn."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark


def main() -> int:
    res = run_benchmark()
    mult = res["wall_mult_4k"]
    cmos_fj = res["cmos_wall_fj_mac"]
    a1 = res["algo1"]
    frontier = res["algo2_frontier"]
    r_star = res["reuse_breakeven_r_star"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Algo 1 (Jitter-Bounded AQFP) beats 300K CMOS by >2.5x on wall-plug energy with BER <= 1e-9
    assert a1.ber_ok, f"Algo 1 BER {a1.ber:.2e} violated 1e-9 ceiling"
    assert a1.speedup_vs_cmos_energy > 2.5, f"Expected >2.5x wall-plug advantage vs CMOS, got {a1.speedup_vs_cmos_energy:.2f}x"

    # 2. Algo 2 Pareto frontier is strictly monotonic and R* > 500
    assert len(frontier) >= 4, f"Expected >= 4 Pareto points, got {len(frontier)}"
    for i in range(len(frontier) - 1):
        assert frontier[i].e_wall_fj_mac < frontier[i + 1].e_wall_fj_mac
        assert frontier[i].mac_throughput_gmac_s < frontier[i + 1].mac_throughput_gmac_s
    assert r_star > 500, f"Expected R* > 500 weight reuse for 4K I/O breakeven, got {r_star}"

    # 3. F1 (Static-biased RSFQ) is strictly WORSE than 300K CMOS on wall-plug energy
    assert f1.e_wall_fj_mac > 10.0 * cmos_fj, f"F1 ({f1.e_wall_fj_mac:.2f}) expected >10x CMOS"

    # 4. F2 (Overclocked 50 GHz unretimed D=64) suffers massive JJ jitter BER (> 1e-3)
    assert not f2.ber_ok, "F2 should fail JJ jitter BER"
    assert f2.ber > 1e-3, f"F2 BER {f2.ber:.2e} expected > 1e-3"

    # 5. F3 (Off-chip weight streaming R=1) is >400x worse than 300K CMOS due to 4K I/O heat leak
    assert f3.e_wall_fj_mac > 400.0 * cmos_fj, f"F3 ({f3.e_wall_fj_mac:.2f}) expected >400x CMOS"

    # 6. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(f"4.2K Cryo Wall Mult:   {mult:.2f}x (300K CMOS baseline = {cmos_fj:.1f} fJ/MAC)")
    print(f"Algo1-AQFP-PulseMAC:   E_wall={a1.e_wall_fj_mac:.2f} fJ/MAC ({a1.speedup_vs_cmos_energy:.2f}x better than CMOS), f={a1.freq_ghz:.1f} GHz, D={a1.stage_depth}, L={a1.stream_cycles}, BER={a1.ber:.2e}, GMAC/s={a1.mac_throughput_gmac_s:.1f}")
    print(f"Algo2-Pareto-Router:   frontier_pts={len(frontier)}, min_weight_reuse_R*={r_star}")
    print(f"F1-StaticBiased-RSFQ:  E_wall={f1.e_wall_fj_mac:.2f} fJ/MAC ({f1.e_wall_fj_mac/cmos_fj:.2f}x WORSE than CMOS)")
    print(f"F2-Overclock-50G-D64:  BER={f2.ber:.4f} (ber_ok={f2.ber_ok})")
    print(f"F3-OffChip-Stream-R1:  E_wall={f3.e_wall_fj_mac:.2f} fJ/MAC ({f3.e_wall_fj_mac/cmos_fj:.1f}x WORSE than CMOS)")
    print("PASS: superconducting-sfq-pulse-nn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
