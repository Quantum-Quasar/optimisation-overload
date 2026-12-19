# Graveyard: Rejected Naive Memory-Tier Selection Designs

Each entry below records a naive hardware-selection strategy that fails quantitatively under the `MemTier-DecodeTCO` roofline model (`TPOT <= 50.0 ms` interactive SLO, `L = 4096`, Llama-3-class GQA).

---

## 1. `[NOT PROMISING]` Uniform HBM3e-Only Fleet ("Buy Top-Bin GPUs for Everything")
- **Idea:** Standardize all LLM inference clusters on HBM3e (`8.0 TB/s`, `192 GB`, `$4.50/chip-hr`) regardless of model size or batch regime.
- **Breaks At:** Any small-to-medium quantized model (`7B INT4/FP8/FP16`, `70B INT2/INT4 B<=16`, `70B FP8 B<=32`) where single-chip or dual-chip LPDDR5x/GDDR7 already satisfies the `50 ms` TPOT SLO.
- **Quantitative Failure Mode:**
  - Overpays **47.9%** on `7B INT4 B=64` (`$0.062/M` vs `$0.032/M` on LPDDR5x, both `< 50 ms`).
  - Overpays **35.7%** on `7B FP8 B=64` (`$0.072/M` vs `$0.046/M` on GDDR7).
  - Incurs a **22.6% mean per-workload TCO penalty** across the 14-point benchmark matrix because HBM3e charges `$0.5625/(TB/s·hr)` vs `$0.3611` for GDDR7 and `$0.2930` for LPDDR5x.

## 2. `[NOT PROMISING]` LPDDR5x-Only Unified-Memory Serving ("Maximize GB/$ Everywhere")
- **Idea:** Exploit LPDDR5x's massive `256 GB/chip` unified capacity and `$0.15/chip-hr` TCO to serve all interactive workloads without HBM3e or GDDR7.
- **Breaks At:** `7B FP8 B=64` (`57.6 ms > 50 ms`) and `70B INT4 B=1` (`85.0 ms > 50 ms`) — the **512 GB/s bandwidth wall**.
- **Quantitative Failure Mode:**
  - Fails the `50 ms` interactive TPOT SLO on **10 of 14** workloads (71.4% SLO failure rate).
  - As formally proven in `slo_wall_lpddr5x_70b_int4`, reading `35 GB` of 70B INT4 weights at `512 GB/s` takes `> 68 ms` even at 100% bandwidth utilization (`85.0 ms` at `82%` effective efficiency).
  - Collapses to `286.9 ms` (`5.7×` over SLO) on `405B INT4 B=32` and `484.8 ms` (`9.7×` over SLO) on `405B INT4 B=1`.
  - *Note:* LPDDR5x remains optimal for **offline/non-interactive** batch jobs (`$0.747/M` vs HBM3e `$1.435/M` on `405B INT4 B=32` when `require_slo=False`), but fails interactive serving.

## 3. `[NOT PROMISING]` GDDR7-Only PCIe Inference Farm ("Mid-Tier Everything")
- **Idea:** Replace HBM3e with cheaper `1.8 TB/s` GDDR7 cards (`32 GB`, `$0.65/chip-hr`) across all production models.
- **Breaks At:** The **32 GB capacity wall + PCIe Gen5 TP all-reduce cliff** (`70B INT4 B=128`, `70B FP16 B=32`, and `405B` batched decode).
- **Quantitative Failure Mode:**
  - **Hard OOM (`> 8 chips/node`):** `405B INT4 B=32` (`297.2 GB`) and `405B FP8 B=64` (`621.9 GB`) exceed an 8-chip GDDR7 node's `256 GB` ceiling completely.
  - **Negative TCO inversion under PCIe TP sharding:** On `70B INT4 B=128`, GDDR7 requires `TP=8` sharding (`$5.20/hr` + `9.6 ms` PCIe all-reduce overhead), making GDDR7 **24.4% more expensive** (`$0.224/M`) than HBM3e (`$0.180/M`, `18.4 ms` on NVLink 5).

## 4. `[NOT PROMISING]` Static `$/TB/s` Heuristic Ignoring Interconnect & Capacity Overhead
- **Idea:** Always route to the tier with the lowest peak `$/(TB/s·hr)` (`LPDDR5x = $0.293 < GDDR7 = $0.361 < HBM3e = $0.563`) without checking per-step TPOT SLO or multi-chip TP sharding overhead.
- **Breaks At:** Any multi-chip sharded or high-bandwidth interactive workload (`10/14` points violate SLO if routed purely by `$/(TB/s·hr)`).
- **Quantitative Failure Mode:**
  - Blindly selects LPDDR5x for `405B INT4 B=32` (`286.9 ms` TPOT, `5.7×` SLO breach) and selects GDDR7 over HBM3e on `70B INT4 B=128` despite GDDR7's `$0.224/M` vs HBM3e's `$0.180/M` inversion caused by `3.2 ms × log2(8) = 9.6 ms` PCIe collective overhead.
