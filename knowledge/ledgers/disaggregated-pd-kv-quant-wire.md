# Ledger: Asymmetric Wire-Format KV Quantization for Disaggregated P->D RDMA
- **Directory:** `disaggregated-pd-kv-quant-wire/`
- **Audit Section(s):** `Sec 4.6 (Wave 33 — Asymmetric Wire-Format KV Quantization for Disaggregated P->D RDMA)`
- **Verification Contract:** `python3 disaggregated-pd-kv-quant-wire/verify.py` (`PASS`)
- **Last Updated:** Wave 33 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`AsymKV-Wire-K4C-V4T-FP4` / `K4C-V2T-g32`** | `[PROMISING]` | Under `+-12sigma` K channel outliers: `K4C+V4T-FP4` achieves `3.88x` wire compression (`10.74 -> 2.77 GB`), `cos_sim=0.98966`, `rel_L2=14.38%`, `TVD=0.0438`; `K4C+V2T-g32` achieves `4.57x` compression (`2.35 GB`), `cos_sim=0.92652`, `TVD=0.0438` | Bounded lossy (Lean Theorems 1–3, 6–8) | `K4C+V4T-FP4` preferred for accuracy-critical tasks; `K4C+V2T-g32` for extreme link contention |
| **`LayerPipelined-RDMA-WireQuant`** | `[PROMISING]` | Cuts per-layer RDMA time `5.38 -> 1.19 ms` (`< 3.19 ms` compute), hiding `98.8%` of RDMA (`exposed_net = 1.19 ms` vs `179.02 ms` pipelined BF16 / `430.70 ms` bulk BF16; `2.68x` TTFT vs bulk, `1.69x` vs pipelined BF16) | Exact pipeline bound (Lean Theorems 4–5, 9) | Requires async GPUDirect RDMA stream per layer; hides network whenever `t_net_q <= t_comp` |
| **`BF16-Blocking-Bulk-RDMA`** | `[NOT PROMISING]` | Exposes `430.70 ms` RDMA stall (`TTFT = 685.56 ms`); even pipelined BF16 exposes `179.02 ms` (`t_net = 5.38 ms > t_comp = 3.19 ms`) | Exact roofline (Lean Theorem 9) | Unquantized BF16 (`10.74 GB` at 32K) saturates 200 Gbps RoCEv2 links on fast TP8 prefill nodes |
| **`Sym-PerToken-INT2-KV`** | `[NOT PROMISING]` | Catastrophic collapse: `rel_L2 = 166.26%`, `cos_sim = 0.33780`, `max_logit_err = 36.412`, `TVD = 0.6171` | Exact FP64 counterexample | Per-token 2-bit on K lets `+-12sigma` outlier channels wipe out all normal Key channels |
| **`PerTensor-Static-INT4-KV`** | `[NOT PROMISING]` | `rel_L2 = 51.91%` (`3.61x` worse than `K4C+V4T-FP4`), `max_logit_err = 3.420`, `TVD = 0.1492` (`3.41x` worse) | Exact FP64 counterexample (Lean Theorems 6–7) | Global min/max scale is dominated by outlier channels, starving normal channels |

## Reusable Verified Primitives (For Other Problems)
- **`AsymKV-Wire-Codec` (`simulator.py:quantize_asymmetric_uniform`, `quantize_fp4_e2m1`, `quantize_per_token_group`, Lean Theorems 1–2, 6–8):** Per-channel INT4 Key + per-token FP4-E2M1 / INT2-g32 Value wire codec cutting RDMA payload `3.88x–4.57x` while preserving `TVD = 0.0438` under $\pm 12\sigma$ channel outliers.
- **`LayerPipelined-RDMA-Model` (`simulator.py:simulate_pd_transfer`, Lean Theorems 4–5, 9):** Exact layer-wise compute/RDMA overlap model proving full network hiding whenever `t_net_q <= t_comp`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `BF16-Blocking-Bulk-RDMA` — transferring full BF16 KV cache after prefill finishes over 200 Gbps RoCEv2 (`25 GB/s`).
  - **`breaks_at`:** At `L = 32,768` (70B GQA-8, `10.74 GB` KV), bulk transfer adds `430.70 ms` pure network stall (`TTFT = 685.56 ms`); even layer-pipelined BF16 still exposes `179.02 ms` because `t_net/L = 5.38 ms > t_comp/L = 3.19 ms`.
  - **`salvage`:** Layer-wise async GPUDirect RDMA pipelining works once wire payload is compressed `>= 3.88x` via `AsymKV-Wire-Codec`.
  - **`closeness`:** Unquantized pipelined BF16 avoids stalls only on dedicated `>= 400–800 Gbps` per-request InfiniBand links or short prompts (`L <= 4K`).
- **`kind`:** `counterexample`
  - **`strategy`:** `Sym-PerToken-INT2-KV` — applying symmetric per-token 2-bit quantization to both Keys and Values.
  - **`breaks_at`:** With just 4 persistent `+-12sigma` Key outlier channels (`d_h = 128`), per-token 2-bit quantization explodes `max_logit_err` to `36.412`, softmax `TVD` to `0.6171`, and output `rel_L2` to `166.26%` (`cos_sim = 0.33780`).
  - **`salvage`:** Per-token group-32 INT2 remains viable for **Values** (`V`), provided **Keys** (`K`) use asymmetric per-channel 4-bit quantization.
  - **`closeness`:** Would hold only after online Hadamard/orthogonal rotation removes all Key channel outliers prior to quantization.
- **`kind`:** `counterexample`
  - **`strategy`:** `PerTensor-Static-INT4-KV` — single per-tensor scale for K and V at 4-bit precision.
  - **`breaks_at`:** Under `+-12sigma` K channel outliers, yields `3.61x` worse `rel_L2` (`51.91%` vs `14.38%`) and `3.41x` worse softmax `TVD` (`0.1492` vs `0.0438`) than `K4C+V4T-FP4` at the exact same 4-bit payload.
  - **`salvage`:** 4-bit bit-packing wire layout is identical; switching metadata from per-tensor to per-channel K + per-token V costs `< 3%` extra wire bytes.
  - **`closeness`:** Competitive only on synthetic Gaussian activations with zero channel outliers.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AsymKV-Wire-K4C-V4T-FP4` with online FWHT Hadamard rotation (`rubin-tcgen06-fused-fp4-fwht/`) to push `K4C+V2T-g32` `rel_L2` below `5%`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6:** `[Empirical Note — Promising]` `AsymKV-Wire-K4C-V4T-FP4` / `K4C-V2T-g32` + `LayerPipelined-RDMA-WireQuant` (`disaggregated-pd-kv-quant-wire/`, 9 Lean 4.36.0 core theorems) cut 70B 32K P->D RDMA wire payload `3.88x–4.57x` (`10.74 -> 2.35–2.77 GB`), hide `98.8%` of 200 Gbps RoCEv2 latency (`exposed_net = 1.19–1.40 ms` vs `179.02 ms` pipelined BF16 / `430.70 ms` bulk BF16; `2.68x` TTFT vs bulk), and preserve `cos_sim = 0.98966, TVD = 0.0438` under $\pm 12\sigma$ K outliers.
- **Section 4.6:** `[Empirical Note — Not Promising / Falsified]` Unquantized BF16 bulk/pipelined RDMA (`430.70 / 179.02 ms` exposed stall), symmetric per-token INT2 KV (`rel_L2 = 166.26%`, `TVD = 0.6171`), and per-tensor static INT4 (`3.61x` worse `rel_L2` at identical bitwidth) are falsified.
