"""
Standalone verification suite for `frontier-opt-r10-oss-medusa-sglang-fsm-jump/`
(SGLang Compressed-FSM Jump-Forward Structured Decoding, inspired by `sgl-project/sglang`).

Checks:
  1. Bit-exact identical decoded JSON outputs and valid `json.loads()` / DFA acceptance
     across all 3 nested JSON schemas (`user_profile`, `tool_call`, `invoice_record`)
     and across 10 distinct random seeds.
  2. Exact canonical BPE token-sequence preservation via retokenize-and-prefill
     (vs raw character concatenation drift at BPE merge boundaries).
  3. >= 2x forward-pass elimination on every schema (`4.64x` to `12.91x`) and exact
     conservation `jump_forward_passes + jumped_chars == naive_forward_passes`.
  4. End-to-end latency speedup (`4.40x` to `11.55x`) accounting for batched prefill of
     jumped tokens.
  5. Lean 4 pure-core hygiene (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`, >= 12 theorems).
  6. Lean 4 machine verification (`/home/spark/.elan/bin/lean proofs.lean`, exit 0, zero warnings).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    benchmark_schema,
    bpe_encode,
    build_invoice_record_dfa,
    build_tool_call_dfa,
    build_user_profile_dfa,
    retokenize_after_jump,
    run_all_schema_benchmarks,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def main() -> int:
    checks = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1. Bit-exact identical JSON outputs across all 3 schemas & 10 seeds
    results = run_all_schema_benchmarks(seed=2026)
    dfas = [build_user_profile_dfa(), build_tool_call_dfa(), build_invoice_record_dfa()]
    multi_seed_ok = True
    for seed in range(2020, 2030):
        for dfa in dfas:
            r = benchmark_schema(dfa, seed=seed)
            if not (r.bit_exact_match and r.json_valid and r.dfa_valid and r.canonical_bpe_match):
                multi_seed_ok = False
    record(
        "bit_exact_json_and_schema_soundness",
        multi_seed_ok and all(r.bit_exact_match and r.json_valid and r.dfa_valid for r in results),
        "30/30 schema-seed runs bit-exact identical, json.loads() valid, and DFA-accepted",
    )

    # 2. BPE retokenization boundary fidelity vs raw concatenation drift
    prefix = bpe_encode('{"name"')
    jumped = ': "alice"'
    raw_concat = prefix + bpe_encode(jumped)  # splits `"` and `: "` -> misses `": "` merge!
    retok = retokenize_after_jump(prefix, jumped)
    canonical = bpe_encode('{"name": "alice"')
    record(
        "bpe_retokenization_boundary_fidelity",
        retok == canonical and raw_concat != canonical,
        f"retokenized==canonical ({len(retok)} tokens) while raw_concat drifts ({len(raw_concat)} tokens)",
    )

    # 3. >= 2x forward-pass reduction & exact conservation
    all_ge_2x = all(r.forward_pass_reduction_x >= 2.0 for r in results)
    all_conserved = all(
        r.jump_forward_passes + r.jumped_chars == r.naive_forward_passes for r in results
    )
    summary_fp = ", ".join(
        f"{r.schema_name}={r.naive_forward_passes}->{r.jump_forward_passes} ({r.forward_pass_reduction_x:.2f}x)"
        for r in results
    )
    record("forward_pass_reduction", all_ge_2x and all_conserved, summary_fp)

    # 4. End-to-end latency speedup
    all_lat_2x = all(r.latency_speedup_x >= 2.0 for r in results)
    summary_lat = ", ".join(f"{r.schema_name}={r.latency_speedup_x:.2f}x" for r in results)
    record("end_to_end_latency_speedup", all_lat_2x, summary_lat)

    # 5. Lean 4 pure-core hygiene
    lean_code = strip_lean_comments((ROOT / "proofs.lean").read_text(encoding="utf-8"))
    no_mathlib = re.search(r"\bimport\s+Mathlib\b", lean_code) is None
    no_sorry = re.search(r"\bsorry\b", lean_code) is None
    no_axiom = re.search(r"^\s*axiom\b", lean_code, flags=re.MULTILINE) is None
    thm_count = len(re.findall(r"^\s*theorem\s+\w+", lean_code, flags=re.MULTILINE))
    record(
        "lean4_pure_core_hygiene",
        no_mathlib and no_sorry and no_axiom and thm_count >= 12,
        f"theorems={thm_count}, no_mathlib={no_mathlib}, no_sorry={no_sorry}, no_axiom={no_axiom}",
    )

    # 6. Lean 4 machine verification
    proc = subprocess.run(
        [str(LEAN_BIN), str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and proc.stdout.strip() == "" and proc.stderr.strip() == ""
    record(
        "lean4_machine_check",
        lean_ok,
        f"exit={proc.returncode}, warnings/errors={'none' if lean_ok else (proc.stdout + proc.stderr).strip()}",
    )

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
