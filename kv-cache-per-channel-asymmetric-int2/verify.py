"""Deterministic verification suite for `kv-cache-per-channel-asymmetric-int2` (Wave 24).

Checks:
  1. Compression scaling from 4K (5.48x) to 128K (6.37x) with residual FP16 buffer R=128.
  2. `AsymKIVI-INT2` attention logit MAE, TVD, and cosine similarity dominance over
     `PerToken-Key-INT2`, `Sym-INT2-KV`, and per-token `Sym-INT4-KV`.
  3. All 4 graveyard failure modes (`G1`–`G4`).
  4. Lean 4 proofs via `/home/spark/.elan/bin/lean proofs.lean` (9 pure Init theorems,
     0 Mathlib, 0 sorry, 0 custom axioms).

Exits 0 on PASS, non-zero on any failure.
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

from sim import run_simulation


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
    assert len(theorems) >= 8, f"Expected >= 8 Lean 4 theorems, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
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
        if r["method_name"] == name:
            return r
    raise KeyError(f"Method {name!r} not found")


def main() -> int:
    t0 = time.time()
    res = run_simulation(seed=42)

    # 1. Compression scaling 4K -> 128K
    cs = res["compression_scaling"]
    assert cs["4K"]["asym_kivi_int2_ratio"] > 5.4
    assert cs["128K"]["asym_kivi_int2_ratio"] > 6.3
    assert cs["128K"]["asym_kivi_int2_ratio"] > 1.65 * cs["128K"]["sym_int4_ratio"]
    print(
        f"[PASS] Compression scaling: 4K={cs['4K']['asym_kivi_int2_ratio']:.2f}x -> "
        f"128K={cs['128K']['asym_kivi_int2_ratio']:.2f}x (vs Sym-INT4 {cs['128K']['sym_int4_ratio']:.2f}x)"
    )

    # 2. Method fidelity comparison
    methods = res["methods"]
    fp16 = _by_name(methods, "FP16-KV")
    int4 = _by_name(methods, "Sym-INT4-KV")
    pt2 = _by_name(methods, "PerToken-Key-INT2")
    sym2 = _by_name(methods, "Sym-INT2-KV")
    kivi = _by_name(methods, "AsymKIVI-INT2")

    assert fp16["logit_mae"] == 0.0
    assert kivi["logit_mae"] < int4["logit_mae"]
    assert kivi["logit_mae"] < sym2["logit_mae"] / 5.0
    assert kivi["logit_mae"] < pt2["logit_mae"] / 7.0
    assert kivi["attn_weight_tvd"] < int4["attn_weight_tvd"]
    assert kivi["attn_output_cos_sim"] > 0.90
    assert pt2["attn_output_cos_sim"] < 0.65
    print(
        f"[PASS] Attention fidelity: AsymKIVI-INT2 MAE={kivi['logit_mae']:.4f}, TVD={kivi['attn_weight_tvd']:.4f}, "
        f"Cos={kivi['attn_output_cos_sim']:.4f} (beats PerToken-INT2 MAE={pt2['logit_mae']:.4f}, "
        f"Sym-INT2 MAE={sym2['logit_mae']:.4f}, Sym-INT4 MAE={int4['logit_mae']:.4f})"
    )

    # 3. Graveyard bounds G1 - G4
    gp = res["graveyard_probes"]
    assert gp["G1_pertoken_key_int2"]["mae_inflation_vs_kivi"] > 8.0
    assert gp["G2_symmetric_int2"]["mae_inflation_vs_kivi"] > 6.0
    assert gp["G3_zero_residual_buffer"]["r0_logit_mae"] > gp["G3_zero_residual_buffer"]["r128_logit_mae"]
    assert gp["G4_tiny_group_g4_bloat"]["memory_bloat_vs_g64"] > 3.9
    print(
        f"[PASS] Graveyard G1-G4 verified: G1={gp['G1_pertoken_key_int2']['mae_inflation_vs_kivi']:.2f}x MAE, "
        f"G2={gp['G2_symmetric_int2']['mae_inflation_vs_kivi']:.2f}x MAE, "
        f"G3 R=0 degrades TVD {gp['G3_zero_residual_buffer']['r128_tvd']:.4f}->{gp['G3_zero_residual_buffer']['r0_tvd']:.4f}, "
        f"G4 g=4={gp['G4_tiny_group_g4_bloat']['memory_bloat_vs_g64']:.2f}x bloat"
    )

    # 4. Lean 4 proofs
    check_lean_proofs()

    elapsed = time.time() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s budget ({elapsed:.2f}s)"
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
