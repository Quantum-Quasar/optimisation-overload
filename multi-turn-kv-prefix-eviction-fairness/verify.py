"""
Full verification suite for FairPin-MultiTurnKV (Wave 32).
Checks Lean 4 proofs (zero sorry, zero Mathlib, zero custom axioms, >=8 theorems)
and all deterministic multi-tenant KV cache fairness & efficiency invariants.
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_benchmark

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block comments /- ... -/ and line comments -- ..."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    cleaned = strip_lean_comments(raw)

    assert not re.search(r"\bsorry\b", cleaned), "Found forbidden 'sorry' in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", cleaned), "Found forbidden 'import Mathlib'"
    assert not re.search(r"\baxiom\b", cleaned), "Found forbidden custom 'axiom' in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_simulation() -> dict:
    res = run_benchmark(num_steps=240, capacity_blocks=1024)
    lru = res["global_lru"]
    pin = res["unbounded_pin"]
    stat = res["static_partition"]
    fp = res["fairpin"]

    # 1. Zero OOM under FairPin & Static-Partition; massive OOM under Unbounded-Pin
    assert fp.oom_rejections == 0, f"FairPin had OOM rejections: {fp.oom_rejections}"
    assert stat.oom_rejections == 0, f"Static-Partition had OOM rejections: {stat.oom_rejections}"
    assert pin.oom_rejections > 300, f"Expected severe OOM under Unbounded-Pin, got {pin.oom_rejections}"

    # 2. FairPin achieves highest Jain fairness index on hit rate
    assert fp.jain_fairness_hit_rate > lru.jain_fairness_hit_rate, "FairPin must beat Global-LRU Jain fairness"
    assert fp.jain_fairness_hit_rate > stat.jain_fairness_hit_rate, "FairPin must beat Static-Partition Jain fairness"
    assert fp.jain_fairness_hit_rate > pin.jain_fairness_hit_rate, "FairPin must beat Unbounded-Pin Jain fairness"
    assert fp.jain_fairness_hit_rate >= 0.98, f"Expected Jain HR >= 0.98, got {fp.jain_fairness_hit_rate:.4f}"

    # 3. FairPin eliminates interactive prefix thrashing vs Global-LRU
    assert fp.interactive_prefix_hit_rate >= lru.interactive_prefix_hit_rate + 0.20, (
        f"Expected >=20pp interactive hit gain over Global-LRU: "
        f"{fp.interactive_prefix_hit_rate:.3f} vs {lru.interactive_prefix_hit_rate:.3f}"
    )
    assert fp.interactive_p95_ttft_ms < lru.interactive_p95_ttft_ms, (
        "FairPin must reduce interactive p95 TTFT vs Global-LRU"
    )

    # 4. FairPin is work-conserving: beats Static-Partition on HBM util, elastic hit, overall hit, avg TTFT
    assert fp.avg_hbm_utilization > stat.avg_hbm_utilization + 0.25, (
        "FairPin must harvest idle HBM slack vs Static-Partition"
    )
    assert fp.elastic_prefix_hit_rate > stat.elastic_prefix_hit_rate + 0.15, (
        "FairPin must boost elastic tenant hit rate via borrowing vs Static-Partition"
    )
    assert fp.overall_prefix_hit_rate > stat.overall_prefix_hit_rate + 0.15, (
        "FairPin must beat Static-Partition overall hit rate"
    )
    assert fp.avg_ttft_ms < stat.avg_ttft_ms, "FairPin must beat Static-Partition avg TTFT"

    return res


def main() -> int:
    t0 = time.perf_counter()
    n_theorems = verify_lean_proofs()
    res = verify_simulation()
    dt = time.perf_counter() - t0

    fp = res["fairpin"]
    lru = res["global_lru"]
    pin = res["unbounded_pin"]
    stat = res["static_partition"]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    print(
        f"[PASS] FairPin-MultiTurnKV: OOM={fp.oom_rejections} | "
        f"JainHR={fp.jain_fairness_hit_rate:.3f} | "
        f"IntHit={fp.interactive_prefix_hit_rate*100:.1f}% (+{(fp.interactive_prefix_hit_rate-lru.interactive_prefix_hit_rate)*100:.1f}pp vs LRU) | "
        f"ElHit={fp.elastic_prefix_hit_rate*100:.1f}% (+{(fp.elastic_prefix_hit_rate-stat.elastic_prefix_hit_rate)*100:.1f}pp vs Static)"
    )
    print(
        f"[PASS] Work-conserving HBM={fp.avg_hbm_utilization*100:.1f}% (vs Static {stat.avg_hbm_utilization*100:.1f}%) | "
        f"AvgTTFT={fp.avg_ttft_ms:.1f}ms (vs Static {stat.avg_ttft_ms:.1f}ms, UnboundedPin {pin.avg_ttft_ms:.1f}ms, OOM={pin.oom_rejections})"
    )
    print(f"[PASS] All FairPin-MultiTurnKV checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
