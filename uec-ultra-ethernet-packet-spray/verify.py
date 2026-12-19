"""Deterministic verification entrypoint for `uec-ultra-ethernet-packet-spray/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import FabricConfig, run_all_benchmarks


def verify_lean() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    if not Path(lean_bin).exists():
        raise RuntimeError("Lean 4 binary not found")
    res = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{res.stdout}\n{res.stderr}")
    text = proofs_file.read_text()
    assert "sorry" not in text.split("-/")[-1], "Found sorry in proofs.lean"
    assert "axiom " not in text, "Found custom axiom in proofs.lean"


def main() -> int:
    verify_lean()
    cfg = FabricConfig()
    res = run_all_benchmarks(cfg)

    spray = res["spray"]
    ecmp = res["ecmp"]
    nscc = res["nscc"]
    pfc = res["pfc"]

    # Gate 1: Exact out-of-order RDMA bitmap + direct-to-HBM scatter assembly
    assert res["ooo_bitmap_ok"] is True
    assert res["ooo_mismatches"] == 0
    assert res["ooo_completed_bits"] == 256

    # Gate 2: Novel 1 (UEC-Spray-Bitmap-OoO) strictly beats F1 (Static-ECMP-Hash-5Tuple)
    assert res["spray_vs_ecmp_p99_speedup_x"] >= 3.0, f"Unexpected speedup: {res['spray_vs_ecmp_p99_speedup_x']}"
    assert spray.bisection_util >= 0.90, f"Low spray util: {spray.bisection_util}"
    assert ecmp.bisection_util <= 0.35, f"ECMP util too high: {ecmp.bisection_util}"

    # Gate 3: Novel 2 (UEC-NSCC-Trim-Pacer) strictly beats F2 (RoCEv2-PFC-GoBackN)
    assert res["nscc_vs_pfc_p99_speedup_x"] >= 1.8, f"Unexpected NSCC speedup: {res['nscc_vs_pfc_p99_speedup_x']}"
    assert nscc.victim_stall_us == 0.0
    assert pfc.victim_stall_us >= 200.0
    assert res["nscc_vs_pfc_rtx_reduction_x"] >= 20.0

    print("PASS: uec-ultra-ethernet-packet-spray")
    print(f"  OOO Bitmap Assembly: {res['ooo_completed_bits']}/256 bits, {res['ooo_mismatches']} mismatches")
    print(f"  UEC-Spray-Bitmap-OoO:    p99={spray.fct_p99_us} us, util={spray.bisection_util:.4f}, goodput={spray.goodput_gbps} Gbps")
    print(f"  Static-ECMP-Hash-5Tuple: p99={ecmp.fct_p99_us} us, util={ecmp.bisection_util:.4f}, goodput={ecmp.goodput_gbps} Gbps")
    print(f"  Spray vs ECMP p99 speedup: {res['spray_vs_ecmp_p99_speedup_x']}x (util gain {res['spray_vs_ecmp_util_gain_x']}x)")
    print(f"  UEC-NSCC-Trim-Pacer:     p99={nscc.fct_p99_us} us, rtx={nscc.retransmit_ratio:.5f}, victim_stall={nscc.victim_stall_us} us")
    print(f"  RoCEv2-PFC-GoBackN:      p99={pfc.fct_p99_us} us, rtx={pfc.retransmit_ratio:.5f}, victim_stall={pfc.victim_stall_us} us")
    print(f"  NSCC vs PFC-GBN p99 speedup: {res['nscc_vs_pfc_p99_speedup_x']}x (rtx reduction {res['nscc_vs_pfc_rtx_reduction_x']}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
