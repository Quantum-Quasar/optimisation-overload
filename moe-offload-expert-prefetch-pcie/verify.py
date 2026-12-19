"""Deterministic verification suite for `moe-offload-expert-prefetch-pcie` (Wave 28).

Checks:
  1. 4-way policy comparison across PCIe Gen4 (24 GB/s), PCIe Gen5 (48 GB/s), and CXL 3.1 (96 GB/s).
  2. `SpecPrefetch-MoEOffload` dominance over Sync-OnDemand, LRU-Only, and Naive-FullLayer-Prefetch.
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
        if r["policy_name"] == name:
            return r
    raise KeyError(f"Policy {name!r} not found")


def main() -> int:
    t0 = time.time()
    res = run_simulation(seed=42)

    # 1. Verify strict ordering across all 3 interconnects
    for ic in ("PCIe-Gen4", "PCIe-Gen5", "CXL-3.1"):
        rows = res["interconnect_sweep"][ic]
        sync = _by_name(rows, "Sync-OnDemand-Offload")
        lru = _by_name(rows, "LRU-Only-Cache")
        naive = _by_name(rows, "Naive-FullLayer-Prefetch")
        spec = _by_name(rows, "SpecPrefetch-MoEOffload")
        assert spec["throughput_tok_per_s"] > lru["throughput_tok_per_s"]
        assert lru["throughput_tok_per_s"] > sync["throughput_tok_per_s"]
        assert sync["throughput_tok_per_s"] > naive["throughput_tok_per_s"]
        assert spec["hbm_hit_rate"] > lru["hbm_hit_rate"]

    gen5_spec = _by_name(res["interconnect_sweep"]["PCIe-Gen5"], "SpecPrefetch-MoEOffload")
    gen5_lru = _by_name(res["interconnect_sweep"]["PCIe-Gen5"], "LRU-Only-Cache")
    gen5_sync = _by_name(res["interconnect_sweep"]["PCIe-Gen5"], "Sync-OnDemand-Offload")
    cxl_spec = _by_name(res["interconnect_sweep"]["CXL-3.1"], "SpecPrefetch-MoEOffload")

    assert gen5_spec["efficiency_vs_ideal_hbm"] > 0.80
    assert cxl_spec["efficiency_vs_ideal_hbm"] > 0.95
    print(
        f"[PASS] PCIe-Gen5: SpecPrefetch={gen5_spec['throughput_tok_per_s']:.2f} tok/s "
        f"({gen5_spec['efficiency_vs_ideal_hbm']*100:.1f}% ideal HBM) vs LRU={gen5_lru['throughput_tok_per_s']:.2f}, "
        f"Sync={gen5_sync['throughput_tok_per_s']:.2f} | CXL-3.1={cxl_spec['throughput_tok_per_s']:.2f} tok/s "
        f"({cxl_spec['efficiency_vs_ideal_hbm']*100:.1f}% ideal)"
    )

    # 2. Graveyard probes G1 - G4
    gp = res["graveyard_probes"]
    assert gp["G1_naive_full_layer_prefetch"]["slowdown_vs_spec"] > 20.0
    assert gp["G2_low_accuracy_predictor_25pct"]["stall_inflation"] > 4.0
    assert gp["G2_low_accuracy_predictor_25pct"]["low_acc_tps"] < gen5_lru["throughput_tok_per_s"]
    assert gp["G3_lru_only_cache_pollution"]["hit_rate_gap_pp"] > 5.0
    assert gp["G4_pcie_gen4_hiding_wall"]["gen4_xfer_ms"] > gp["G4_pcie_gen4_hiding_wall"]["layer_compute_ms"]
    print(
        f"[PASS] Graveyard G1-G4 verified: G1={gp['G1_naive_full_layer_prefetch']['slowdown_vs_spec']:.1f}x slowdown, "
        f"G2={gp['G2_low_accuracy_predictor_25pct']['stall_inflation']:.2f}x stall (loses to LRU), "
        f"G3=+{gp['G3_lru_only_cache_pollution']['hit_rate_gap_pp']:.2f}pp HBM hit rate, "
        f"G4 Gen4 eff={gp['G4_pcie_gen4_hiding_wall']['gen4_efficiency_vs_ideal']*100:.1f}%"
    )

    # 3. Lean 4 proofs
    check_lean_proofs()

    elapsed = time.time() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s budget ({elapsed:.2f}s)"
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
