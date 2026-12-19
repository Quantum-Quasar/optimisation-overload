# Graveyard: Rejected & Failed MLA Attention Designs

Every entry below was evaluated deterministically in `sim.py` (`H=128, d_h=128, d_c=512, d_r=64`, BF16, H800 SXM5 `3.35 TB/s`, `865 TFLOPS`) and rejected with exact quantitative failure modes.

---

### 1. `[NOT PROMISING]` On-the-Fly K/V Decompression During Decode (`Decompressed MLA`)
- **Idea:** Store the compressed latent cache `c_KV` (`d_c=512`) in HBM to save memory, then materialize full `K = c_KV W_UK^T` and `V = c_KV W_UV^T` on every decode step (`S_q = 1`).
- **Why it failed:** Decompression GEMMs cost `4 * H * S * d_c * d_h` FLOPs—scaling linearly with context length `S` and paying `128x` unnecessary projection work on every cached token (Theorems 6–7).
- **Quantitative failure mode (`sim.py`):**
  - **S=4,096:** `137.8 GFLOPs` vs `1.17 GFLOPs` for Absorbed MLA (**117.3x more FLOPs**, `13.9x` slower wall-clock).
  - **S=131,072:** `4,408.8 GFLOPs` vs `36.54 GFLOPs` (**120.7x more FLOPs**, `92.5x` slower wall-clock).

---

### 2. `[NOT PROMISING]` Caching Uncompressed Full-KV MHA (`Standard MHA Decode`)
- **Idea:** Avoid K/V decompression GEMMs by caching full per-head `K` and `V` (`2 * H * d_h = 32,768` elements/token) directly in HBM.
- **Why it failed:** Explosively bloats KV HBM capacity and bandwidth by **`56.9x`**, pinning decode arithmetic intensity at **`1.2 FLOPs/byte`** (over `200x` below H800's compute ridge point).
- **Quantitative failure mode (`sim.py`):**
  - **S=131,072:** Consumes **`8,192.0 MB` per layer** (vs `144.0 MB` for FlashMLA, `-98.24%` reduction) and stalls at `2,564 us` vs `55.1 us` (**46.55x slower**).

---

### 3. `[NOT PROMISING]` Using Absorbed MLA During Full Prefill (`S_q = S`)
- **Idea:** Use the absorbed MLA formulation universally for both prefill and decode to maintain a single kernel path.
- **Why it failed:** By Theorem 8 (`prefill_decompressed_dominates_absorbed`), when `S_q = S`, attention core cost scales as `S^2 * d_c` in absorbed mode vs `S^2 * d_h` in decompressed mode. Because `d_c = 512 = 4 * d_h`, absorbed prefill pays up to `4x` excess attention FLOPs—which is why `deepseek-ai/FlashMLA` uses separate decompressed prefill and absorbed decode kernels.
- **Quantitative failure mode (`sim.py`, `S=4096, S_q=4096`):**
  - **Decompressed MLA Prefill:** `1.51 TFLOPs`.
  - **Absorbed MLA Prefill:** `4.81 TFLOPs` (**3.18x MORE expensive**).

---

### 4. `[NOT PROMISING]` Unbatched Absorbed Decode at Ultra-Short Sequences (`S <= 64, B=1`)
- **Idea:** Apply absorbed MLA on single-request (`B=1`) ultra-short decode (`S=64`) without batching across requests.
- **Why it failed:** At `S=64`, the latent KV cache is only `0.07 MB`, while loading the per-head projection weights `W_UK, W_UV_O` (`32 MB` in BF16) dominates HBM read latency unless amortized across a decode batch `B >= 8` or longer sequence `S >= 512`.
- **Quantitative failure mode (`sim.py`, `S=64, B=1`):**
  - **Absorbed MLA (`B=1`):** `10.0 us` vs `1.2 us` for cached MHA (`0.12x` wall-clock), flipping to `7.01x` faster by `S=4096` and `46.55x` faster by `S=131,072`.
