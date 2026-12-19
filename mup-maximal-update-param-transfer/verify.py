"""Full verification suite for MuP-CoordTransfer (Wave 30).

Checks:
  1. Pure Lean 4 (`Init` only) compilation of proofs.lean (>=8 theorems, 0 sorry, 0 axioms, 0 Mathlib)
  2. MLP Coordinate Check across widths 64..2048 (muP Theta(1), SP blowup, NTK -0.5 collapse, partial_mup readout blowup)
  3. Attention scale check across d_head 32..2048 (1/d_head Theta(1) vs 1/sqrt(d_head) +0.5 blowup)
  4. Zero-shot LR transfer (width 64 -> 1024): muP exact transfer & >5x lower loss vs SP and >10x vs NTK
  5. Pytest suite execution
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_attention_scale_check, run_coordinate_check, run_lr_transfer_sweep

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean() -> int:
    lean_path = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_path.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code, "Mathlib import forbidden"
    assert re.search(r"\bsorry\b", code) is None, "sorry forbidden"
    assert re.search(r"\baxiom\b", code) is None, "custom axiom forbidden"
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, got {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = verify_lean()
    print(f"[PASS] Lean 4 pure Init verification ({n_theorems} theorems, 0 sorry, 0 axioms)")

    cc = run_coordinate_check()
    assert abs(cc["mup"].slope_h2) < 0.05 and abs(cc["mup"].slope_f) < 0.05
    assert cc["sp"].slope_f > 0.70 and cc["sp"].slope_h2 > 0.20
    assert -0.60 <= cc["ntk"].slope_h2 <= -0.45
    assert abs(cc["partial_mup"].slope_h2) < 0.10 and 0.40 <= cc["partial_mup"].slope_f <= 0.55
    print(
        f"[PASS] MLP Coordinate Check (64..2048): "
        f"muP slopes=({cc['mup'].slope_h2:+.3f}, {cc['mup'].slope_f:+.3f}), "
        f"SP slopes=({cc['sp'].slope_h2:+.3f}, {cc['sp'].slope_f:+.3f}), "
        f"NTK h2={cc['ntk'].slope_h2:+.3f}, "
        f"Partial-muP f={cc['partial_mup'].slope_f:+.3f}"
    )

    attn = run_attention_scale_check()
    assert abs(attn["mup_1_over_d"]["slope_delta_logit"]) < 0.05
    assert 0.45 <= attn["sp_1_over_sqrt_d"]["slope_delta_logit"] <= 0.55
    assert attn["mup_1_over_d"]["entropy"][-1] > attn["sp_1_over_sqrt_d"]["entropy"][-1] + 0.5
    print(
        f"[PASS] Attention Scale Check (32..2048): "
        f"1/d_head slope={attn['mup_1_over_d']['slope_delta_logit']:+.3f} (H={attn['mup_1_over_d']['entropy'][-1]:.3f}) "
        f"vs 1/sqrt(d_head) slope={attn['sp_1_over_sqrt_d']['slope_delta_logit']:+.3f} (H={attn['sp_1_over_sqrt_d']['entropy'][-1]:.3f})"
    )

    tr = run_lr_transfer_sweep()
    mup_loss = tr["mup"]["transferred_loss_1024"]
    sp_loss = tr["sp"]["transferred_loss_1024"]
    ntk_loss = tr["ntk"]["transferred_loss_1024"]
    assert tr["mup"]["lr_shift_ratio"] == 1.0
    assert tr["mup"]["transfer_gap_ratio"] <= 1.05
    assert sp_loss / mup_loss > 5.0
    assert ntk_loss / mup_loss > 15.0
    print(
        f"[PASS] Zero-Shot LR Transfer (64 -> 1024): "
        f"muP lr*={tr['mup']['proxy_lr_64']:.5f} (shift=1.0x, gap={tr['mup']['transfer_gap_ratio']:.2f}x, loss={mup_loss:.4e}) "
        f"vs SP ({sp_loss / mup_loss:.2f}x worse) & NTK ({ntk_loss / mup_loss:.2f}x worse)"
    )

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_mup_transfer.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pytest_proc.returncode == 0, f"pytest failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}"
    print(f"[PASS] Pytest: {pytest_proc.stdout.strip()}")

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
