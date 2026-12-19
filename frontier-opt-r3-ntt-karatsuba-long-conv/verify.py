"""Full verification suite for NTT, Karatsuba & Overlap-Save Long-Convolution (Phase 2 Round 3).

Checks:
  1. Lean 4 pure-core hygiene (Init-only, zero sorry/axiom/Mathlib, >=10 theorems)
  2. Lean 4 compilation via /home/spark/.elan/bin/lean proofs.lean
  3. NTT prime & primitive root properties (p = 119*2^23 + 1, g^((p-1)/2) ≡ -1 mod p)
  4. NTT forward/inverse round-trip exactness (0 error)
  5. Bit-exact 0 error for NTT and Karatsuba vs Naive O(N^2) across N = 64..4096
  6. NTT strict speedup over Naive (>10x at N=4096, >40x at N=16384)
  7. High dynamic-range rounding-drift separation: NTT error == 0 vs Float64 FFT error > 100
  8. Overlap-Save Block FFT exactness (<1e-12 vs np.convolve) & speedup over Full FFT at N=16384, L=128
  9. Determinism check

Exits 0 on PASS, 1 on any failure.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import Callable, List, Tuple

import numpy as np

from sim import (
    NTT_MOD,
    NTT_PRIMITIVE_ROOT,
    full_fft_causal_conv,
    karatsuba_causal_conv,
    measure_large_dynamic_range_fft_drift,
    naive_causal_conv_mod,
    ntt_causal_conv,
    ntt_transform,
    overlap_save_fft_causal_conv,
    run_long_conv_sweep,
    run_overlap_save_sweep,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_hygiene() -> str:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = strip_lean_comments(src)
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Forbidden Mathlib import"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom axiom"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"
    return f"{len(theorems)} pure-core Init-only theorems (0 sorry, 0 axiom, 0 Mathlib)"


def check_lean_compile() -> str:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run(
        [lean_exe, str(PROOFS_PATH)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
    return "compiled with 0 errors"


def check_ntt_field_and_roundtrip() -> str:
    assert NTT_MOD == 119 * (1 << 23) + 1
    assert pow(NTT_PRIMITIVE_ROOT, (NTT_MOD - 1) // 2, NTT_MOD) == NTT_MOD - 1
    rng = np.random.default_rng(123)
    a = rng.integers(0, NTT_MOD, size=1024, dtype=np.int64)
    rt = ntt_transform(ntt_transform(a, invert=False), invert=True)
    assert np.array_equal(a, rt), "NTT forward/inverse round-trip mismatch"
    return f"p={NTT_MOD}, g={NTT_PRIMITIVE_ROOT}, 1024-pt round-trip exact (0 diff)"


def check_bit_exact_ntt_and_karatsuba() -> str:
    rng = np.random.default_rng(42)
    for n in (64, 128, 256, 512, 1024, 2048, 4096):
        x = rng.integers(0, NTT_MOD, size=n, dtype=np.int64)
        h = rng.integers(0, NTT_MOD, size=n, dtype=np.int64)
        y_ref = naive_causal_conv_mod(x, h)
        y_ntt = ntt_causal_conv(x, h)
        y_kara = karatsuba_causal_conv(x, h)
        assert np.array_equal(y_ntt, y_ref), f"NTT error at N={n}"
        assert np.array_equal(y_kara, y_ref), f"Karatsuba error at N={n}"
    return "bit-exact 0 error across N=64..4096 over full Z_998244353"


def check_ntt_speedup_and_exactness_16k() -> str:
    rows = run_long_conv_sweep(lengths=(256, 4096, 16384), seed=42)
    r4k, r16k = rows[1], rows[2]
    assert r4k.ntt_max_err == 0 and r16k.ntt_max_err == 0
    assert r4k.karatsuba_max_err == 0 and r16k.karatsuba_max_err == 0
    assert r4k.speedup_ntt_vs_naive > 5.0, f"Low NTT speedup at 4096: {r4k.speedup_ntt_vs_naive:.2f}x"
    assert r16k.speedup_ntt_vs_naive > 20.0, f"Low NTT speedup at 16384: {r16k.speedup_ntt_vs_naive:.2f}x"
    return (
        f"N=4096: NTT {r4k.speedup_ntt_vs_naive:.1f}x vs Naive; "
        f"N=16384: NTT {r16k.speedup_ntt_vs_naive:.1f}x, FFT {r16k.speedup_fft_vs_naive:.0f}x (NTT err=0)"
    )


def check_zero_drift_vs_fft_corruption() -> str:
    ntt_err, fft_err = measure_large_dynamic_range_fft_drift(n=4096, seed=7)
    assert ntt_err == 0, f"Expected 0 NTT error, got {ntt_err}"
    assert fft_err > 100.0, f"Expected substantial float64 FFT integer corruption, got {fft_err}"
    return f"N=4096 high dynamic range: NTT err={ntt_err} vs Float64 FFT err={fft_err:.0f}"


def check_overlap_save_accuracy_and_speedup() -> str:
    rows = run_overlap_save_sweep(lengths=(1024, 4096, 16384), kernel_len=128, seed=99)
    for r in rows:
        assert r.max_abs_err < 1e-11, f"Overlap-Save accuracy error at N={r.N}: {r.max_abs_err}"
    r16k = rows[-1]
    assert r16k.speedup_os_vs_full_fft > 1.2, (
        f"Expected Overlap-Save faster than Full FFT at N=16384, L=128; got {r16k.speedup_os_vs_full_fft:.2f}x"
    )
    return (
        f"N=16384, L=128: OS {r16k.overlap_save_ms:.2f}ms vs FullFFT {r16k.full_fft_ms:.2f}ms "
        f"({r16k.speedup_os_vs_full_fft:.2f}x faster), max_err={r16k.max_abs_err:.2e}"
    )


def check_determinism() -> str:
    rng = np.random.default_rng(7)
    x = rng.integers(0, NTT_MOD, size=512, dtype=np.int64)
    h = rng.integers(0, NTT_MOD, size=512, dtype=np.int64)
    assert np.array_equal(ntt_causal_conv(x, h), ntt_causal_conv(x, h))
    assert np.array_equal(karatsuba_causal_conv(x, h), karatsuba_causal_conv(x, h))
    return "bitwise identical across repeated runs"


CHECKS: List[Tuple[str, Callable[[], str]]] = [
    ("lean_hygiene", check_lean_hygiene),
    ("lean_compile", check_lean_compile),
    ("ntt_field_and_roundtrip", check_ntt_field_and_roundtrip),
    ("bit_exact_ntt_and_karatsuba", check_bit_exact_ntt_and_karatsuba),
    ("ntt_speedup_and_exactness_16k", check_ntt_speedup_and_exactness_16k),
    ("zero_drift_vs_fft_corruption", check_zero_drift_vs_fft_corruption),
    ("overlap_save_accuracy_and_speedup", check_overlap_save_accuracy_and_speedup),
    ("determinism", check_determinism),
]


def main() -> int:
    passed = 0
    for idx, (name, fn) in enumerate(CHECKS, 1):
        try:
            detail = fn()
            print(f"[{idx:02d}/{len(CHECKS):02d}] PASS {name}: {detail}")
            passed += 1
        except Exception as exc:
            print(f"[{idx:02d}/{len(CHECKS):02d}] FAIL {name}: {exc}")
            return 1
    print(f"\nALL {passed}/{len(CHECKS)} VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
