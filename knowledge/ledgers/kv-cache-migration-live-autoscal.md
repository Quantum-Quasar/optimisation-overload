# Ledger: Live KV-Cache Migration across Autoscaled Replicas without In-Flight Request Abort
- **Directory:** `kv-cache-migration-live-autoscal/`
- **Audit Section(s):** `Wave 76 — Live KV-Cache Migration across Autoscaled Replicas without In-Flight Request Abort`
- **Verification Contract:** `python3 kv-cache-migration-live-autoscal/verify.py` (`PASS`), `/usr/bin/lean kv-cache-migration-live-autoscal/proofs.lean` (`PASS`), `pytest -q kv-cache-migration-live-autoscal/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 76 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Live-PreCopy-Delta-Migration`** | `[PROMISING]` | `0` aborts, `0.26 ms` p99 cutover pause (`676x` lower than D2 STW), `821.6 ms` replica drain (`34.0x` faster than D3). | Exact (`0.0e+00` FP64) | Async RDMA pre-copy converges in 2–3 rounds whenever `r_gen < r_net` |
| **`Bandwidth-Paced-Hybrid-PreCopy`** | `[PROMISING]` | `0` aborts, `0` co-located ITL SLO violations (`37.5 ms` vs `40 ms` SLO), `8.63 ms` p99 pause, `1,235.3 ms` drain (`22.6x` faster than D3). | Exact (`0.0e+00` FP64) | Paced RDMA protects co-located decodes; tiny contexts use fast recompute |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving zero-loss conservation, convergence rate, and drain savings. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Abort-And-Recompute`** | `[NOT PROMISING]` | `12` aborts (`100%`), `783.69 ms` p99 stall (`3,014x` worse than pre-copy), `3,087.2 ms` drain. | Exact baseline | Full-context quadratic prefill replay stalls long decode sessions |
| **Dead End D2: `Stop-The-World-KV-Copy`** | `[NOT PROMISING]` | `175.93 ms` p99 pause (`4.4x` above `40 ms` ITL SLO) + `12` co-located SLO violations. | Exact baseline | Freezing decode during multi-GB KV copy violates streaming ITL SLOs |
| **Dead End D3: `Drain-Only-No-Migration`** | `[NOT PROMISING]` | `27,927.3 ms` (`27.9s`) replica drain (`34.0x` slower than live pre-copy). | Exact baseline | Waiting for long remaining decodes (`1,536` tokens) blocks scale-down |

## Reusable Verified Primitives (For Other Problems)
- **`_simulate_precopy_request` & `verify_live_precopy_kv_tensor_parity`** (`kv-cache-migration-live-autoscal/simulator.py`): Iterative RDMA pre-copy convergence simulator and bit-exact FP64 KV trajectory parity verifier.
- **Lean 4.36.0 Live Migration Theorems (`kv-cache-migration-live-autoscal/proofs.lean`)**: 10 zero-dependency theorems (`precopy_pause_strictly_less_than_stw`, `convergence_condition_exact`, `paced_bw_preserves_decode_slo`, `idle_gpu_seconds_saved`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Abort in-flight requests on draining replicas and recompute full KV on target replicas.
  - **`breaks_at`:** Any active context `>= 8k` tokens (`783.69 ms` p99 stall at 49k tokens, `100%` in-flight abort rate).
  - **`salvage`:** Fast recompute is viable only for tiny contexts (`<= 1,024` tokens, `< 9 ms`).
  - **`closeness`:** Use iterative RDMA pre-copy for long contexts and keep recompute only for `<= 1k` tokens (`Bandwidth-Paced-Hybrid-PreCopy`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Stop-the-world synchronous KV copy over 400G RDMA.
  - **`breaks_at`:** Contexts `>= 16k` tokens (`> 58 ms` transfer, reaching `175.93 ms` at 49k tokens — `4.4x` over 40 ms ITL SLO).
  - **`salvage`:** Reuses the exact same RDMA transport path without extra wire bytes.
  - **`closeness`:** Overlap initial KV transfer asynchronously while decoding (`Live-PreCopy-Delta-Migration`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Drain-only scale-down without migrating in-flight requests.
  - **`breaks_at`:** Long-horizon decode workloads (`>= 512` remaining output tokens), where waiting for EOS blocks replica reclamation for `27.9 seconds` (`34.0x` slower).
  - **`salvage`:** Zero RDMA bandwidth and zero cutover pause for short-tail requests (`< 30` remaining tokens).
  - **`closeness`:** Migrate requests whose remaining decode horizon exceeds migration time (`Bandwidth-Paced-Hybrid-PreCopy`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Bandwidth-Paced-Hybrid-PreCopy` with wire-quantized FP4/INT4 KV transfer (`disaggregated-pd-kv-quant-wire/`) to halve RDMA wire volume on 128k+ contexts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 76 (Live KV-Cache Migration for Autoscaling):** `[Empirical Note — Promising]` `Live-PreCopy-Delta-Migration` (`0` aborts, `0.26 ms` p99 pause, `34.0x` faster drain) and `Bandwidth-Paced-Hybrid-PreCopy` (`0` aborts, `0` co-located ITL SLO violations, `8.63 ms` p99 pause, `0.0e+00` FP64 KV parity) with `10` Lean 4.36.0 proofs (`kv-cache-migration-live-autoscal/`).
- **Wave 76:** `[Empirical Note — Not Promising / Falsified]` `Abort-And-Recompute` (`12` aborts, `783.7 ms` p99 stall), `Stop-The-World-KV-Copy` (`175.9 ms` p99 pause), and `Drain-Only-No-Migration` (`27.9s` drain) are falsified (`kv-cache-migration-live-autoscal/`).
