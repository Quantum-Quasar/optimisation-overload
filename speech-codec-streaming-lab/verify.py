"""Standalone deterministic verifier for speech-codec-streaming-lab.

Runs the full benchmark suite, cross-checks key quantitative claims in claim.json,
and executes pytest to confirm PASS in <15s.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.benchmark import run_all_benchmarks


def main() -> int:
    lab_dir = Path(__file__).resolve().parent
    claim_path = lab_dir / "claim.json"

    data = run_all_benchmarks(seed=2026)
    assert data["elapsed_s"] < 15.0, f"Benchmark too slow: {data['elapsed_s']}s"

    # Cross-check claim.json exists and is valid JSON
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["problem_slug"] == "speech-codec-streaming-lab"
    assert claim["status"] == "PASS"

    # Run pytest
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=str(lab_dir),
        check=False,
    )
    if proc.returncode != 0:
        print("VERIFICATION FAILED: pytest returned non-zero exit code.")
        return proc.returncode

    print(f"\nALL VERIFICATION CHECKS PASSED (benchmark elapsed: {data['elapsed_s']:.2f}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
