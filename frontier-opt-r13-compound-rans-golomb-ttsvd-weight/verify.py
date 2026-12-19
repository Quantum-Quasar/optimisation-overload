"""
Standalone verification suite for frontier-opt-r13-compound-rans-golomb-ttsvd-weight.
Checks:
  1. Lean 4 pure-Init proofs compile cleanly (0 sorry, 0 Mathlib, 0 custom axioms, >=14 theorems).
  2. Bit-exact lossless Golomb-Rice index decode (0 bit errors) and rANS symbol decode (0 errors).
  3. High TT-core reconstruction fidelity (< 2% relative Frobenius error on 4096 x 256 embedding).
  4. rANS Shannon-entropy proximity (< 0.05 bits/sym overhead) and breaking Huffman's 1-bit floor.
  5. Strict compounded ablation ordering (Dense > TT > TT+Sparse+GR > Full Compound) with > 40x CR.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import (
    print_report,
    probe_rans_vs_huffman_floor,
    run_compounded_codec_benchmark,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def verify_lean() -> int:
    proof_path = ROOT / "proofs.lean"
    src = proof_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "Forbidden Mathlib import found!"
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.S)
    stripped = re.sub(r"--.*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped), "Forbidden `sorry` found in proofs.lean!"
    assert not re.search(r"\baxiom\b", stripped), "Forbidden custom `axiom` found in proofs.lean!"

    public_theorems = re.findall(r"^theorem\s+\w+", stripped, flags=re.M)
    assert len(public_theorems) >= 14, f"Expected >=14 public theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proof_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("Lean verification FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    return len(public_theorems)


def main() -> None:
    t0 = time.perf_counter()
    n_theorems = verify_lean()

    res = run_compounded_codec_benchmark()
    print_report(res)

    h_skew, rans_skew, huff_floor = probe_rans_vs_huffman_floor()
    print(f"Skewed Source (p=0.85): Shannon H={h_skew:.4f}, rANS={rans_skew:.4f} vs Huffman floor={huff_floor:.2f} bits/sym")

    assert res.gr_bit_errors == 0, f"Golomb-Rice bit errors: {res.gr_bit_errors}"
    assert res.rans_symbol_errors == 0, f"rANS symbol errors: {res.rans_symbol_errors}"
    assert res.tt_rel_frob_err < 0.01, f"TT-SVD error too high: {res.tt_rel_frob_err:.4f}"
    assert res.compound_rel_frob_err < 0.02, f"Compounded error >= 2%: {res.compound_rel_frob_err:.4f}"
    assert res.rans_overhead_bps < 0.05, f"rANS overhead too high: {res.rans_overhead_bps:.4f}"
    assert res.dense_bytes > res.tt_fp32_bytes > res.tt_sparse_gr_int8_bytes > res.full_compound_bytes
    assert res.cr_full_compound > 40.0
    assert rans_skew < 0.65 < huff_floor

    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] frontier-opt-r13-compound-rans-golomb-ttsvd-weight verified in {elapsed:.2f}s | "
        f"CR={res.cr_full_compound:.2f}x ({res.dense_bytes:,}B -> {res.full_compound_bytes:,}B) | "
        f"RelFrobErr={res.compound_rel_frob_err*100:.3f}% | 0 GR/rANS errors | "
        f"rANS overhead={res.rans_overhead_bps:+.4f} bits/sym | "
        f"Lean 4 Init PASS ({n_theorems} public theorems, 0 sorry)"
    )


if __name__ == "__main__":
    main()
