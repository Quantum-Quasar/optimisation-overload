# Graveyard: Rejected & Failed MoE Routing / Dispatch Designs

Every entry below was evaluated deterministically in `sim.py` (`T=16384`, `top_k=2`, `N_assign=32768`, `d_model=4096`, `d_ff=2048`, `base_ppl=5.20`) and rejected with exact quantitative failure modes.

---

### 1. `[NOT PROMISING]` Tight Fixed Capacity Factor (`Fixed CF=1.00`)
- **Idea:** Set per-expert capacity $C = \lceil N_{\text{assign}} / E \rceil$ to lock MoE compute at `1.00x` ideal FLOPs (`1.65 TFLOPs`, `2.22 ms`) with dense batched GEMM.
- **Why it failed:** Even at uniform routing (`s = 0.0`), multinomial sampling variance drops `1.68%–3.43%` of tokens. Under realistic Zipfian routing skew (`s >= 0.8`), hot experts overflow catastrophically (Theorem 5: $\text{dropped} \ge n_{\max} - C$), collapsing language modeling perplexity.
- **Quantitative failure mode (`sim.py`):**
  - **E=64, s=0.8:** Drops **35.98%** of tokens (`PPL = 7.841`, `+2.641`); at **s=1.8**, drops **77.87%** (`PPL = 20.299`, `+15.099`, QA-cost `37.64` vs `2.72` for MegaBlocks).
  - **E=256, s=1.2:** Drops **66.23%** (`PPL = 14.810`, `+9.610`); at **s=1.8**, drops **87.38%** (`PPL = 27.049`, `+21.849`).

---

### 2. `[NOT PROMISING]` Over-Provisioned Fixed Capacity Factor (`Fixed CF=1.50`)
- **Idea:** Raise fixed capacity factor to `CF=1.50` to absorb skew without implementing block-sparse kernels.
- **Why it failed:** Imposes a permanent **+50% FLOP tax** (`2.47 TFLOPs`, `3.34 ms`) even at uniform routing (`s = 0.0`), yet STILL fails to prevent massive token dropping once Zipf skew reaches `s >= 0.8` because heavy-tailed hot experts exceed `1.5x` mean load by `10x–100x`.
- **Quantitative failure mode (`sim.py`):**
  - **E=64, s=0.0:** Wastes `50%` FLOPs (`2.47 TFLOPs` vs `1.86 TFLOPs` for MegaBlocks).
  - **E=64, s=0.8 / 1.2:** Still drops **26.82% / 49.47%** (`PPL = 6.816 / 10.076`) while spending **35% more FLOPs** than MegaBlocks (`2.47T` vs `1.83T`).
  - **E=256, s=1.8:** Drops **84.91%** (`PPL = 25.042`, QA-cost `64.47` vs `4.11` for MegaBlocks).

---

### 3. `[NOT PROMISING]` Naive Dropless Dense-Padded Max-Expert (`Naive Dense-Max-Pad`)
- **Idea:** Achieve zero token dropping using standard dense batched GEMM `[E, max_load, d]` by padding every expert up to the single hottest expert's load `n_max`.
- **Why it failed:** Under Zipfian skew, `n_max` grows toward $O(N_{\text{assign}})$ while `E - 1` cold experts remain nearly empty, causing total padded compute `E * n_max` to blow up by $O(E)$ (Theorems 7–8).
- **Quantitative failure mode (`sim.py`):**
  - **E=64:** **8.91x** FLOPs (`14.70 TFLOPs`, `19.81 ms`) at `s=0.8`; **34.61x** FLOPs (`57.07 TFLOPs`, `76.94 ms`) at `s=1.8`.
  - **E=128:** **34.19x** FLOPs (`56.39 TFLOPs`, `76.02 ms`) at `s=1.2`; **69.28x** FLOPs (`114.26 TFLOPs`, `154.04 ms`) at `s=1.8`.
  - **E=256:** **64.76x** FLOPs (`106.80 TFLOPs`, `143.99 ms`) at `s=1.2`; **137.30x** FLOPs (`226.44 TFLOPs`, `305.28 ms`) at `s=1.8` (vs `1.77x` / `4.11 ms` for MegaBlocks).

---

### 4. `[NOT PROMISING]` Oversized Block-Sparse Tile (`MegaBlocks B_tile=512` at Fine-Grained `E=256`)
- **Idea:** Use large `B_tile = 512` tiles in block-sparse grouped GEMM to maximize GEMM tile arithmetic intensity on fine-grained `E=256` MoE layers.
- **Why it failed:** By Theorem 3, worst-case tile-alignment padding scales as `(B_tile - 1) * E`. When `E = 256` and mean load per expert is only `32768 / 256 = 128`, every non-empty expert rounds up to at least `512`, inflating compute by `4.0x–4.56x`.
- **Quantitative failure mode (`sim.py`, E=256):**
  - **s=0.0:** `6.60 TFLOPs` (**4.00x** ideal FLOPs, `9.26 ms`) vs `2.45 TFLOPs` (`1.49x`, `3.45 ms`) for `B_tile=128`.
  - **s=1.2:** `7.52 TFLOPs` (**4.56x** ideal FLOPs, `10.57 ms`) vs `2.87 TFLOPs` (`1.74x`, `4.04 ms`) for `B_tile=128`.
