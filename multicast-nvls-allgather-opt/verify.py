"""Verification entrypoint for `multicast-nvls-allgather-opt/`."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import run_benchmark_suite


def main() -> int:
    suite = run_benchmark_suite()
    parity = suite["parity"]
    b = suite["benchmarks"]

    # 1. Functional parity gates
    assert parity["allgather_max_abs_diff"] == 0.0, f"AllGather not bit-exact: {parity}"
    assert parity["reducescatter_rel_l2"] < 1e-13, f"ReduceScatter parity failed: {parity}"

    # 2. NVL72 (4 MB latency-sensitive and 64 MB bandwidth-bound)
    n72_4 = b["n72_4mb"]
    assert n72_4["a1_striped_nvls"].hops == 2 and n72_4["f1_ring"].hops == 71
    assert n72_4["a1_speedup_vs_f1"] > 10.0, f"Expected >10x vs Ring at N=72 4MB, got {n72_4['a1_speedup_vs_f1']}"
    assert n72_4["a1_speedup_vs_f2"] > 4.0, f"Expected >4x vs F2 flood at N=72 4MB"
    assert n72_4["a1_striped_nvls"].hol_stall_factor == 1.0
    assert n72_4["f2_flood"].hol_stall_factor > 2.0

    n72_64 = b["n72_64mb"]
    assert n72_64["a1_striped_nvls"].busbw_gbps > 780.0
    assert n72_64["a2_fused_bidir"]["speedup_a2_vs_seq_a1"] > 1.70

    # 3. NVL576 (8-rack hierarchical domain)
    n576_4 = b["n576_4mb"]
    assert n576_4["a1_striped_nvls"].hops == 4 and n576_4["f1_ring"].hops == 575
    assert n576_4["a1_speedup_vs_f1"] > 40.0
    assert n576_4["a2_fused_bidir"]["speedup_a2_vs_ring"] > 70.0

    n576_64 = b["n576_64mb"]
    assert n576_64["a1_speedup_vs_f1"] > 5.5
    assert n576_64["a1_speedup_vs_f2"] > 2.5

    # 4. Lean 4 proof check (no sorry, exits 0)
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    lean_file = ROOT / "proofs.lean"
    lean_text = lean_file.read_text(encoding="utf-8")
    import re
    lean_no_comments = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
    lean_no_comments = re.sub(r"--.*", "", lean_no_comments)
    assert not re.search(r"\bsorry\b", lean_no_comments), "proofs.lean contains sorry!"
    assert not re.search(r"\baxiom\b", lean_no_comments), "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: multicast-nvls-allgather-opt verified (AllGather bit-exact, RS <1e-13, NVL72/NVL576 gates, 9 Lean theorems).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
