# Graveyard: Rejected & Failed Edge NPU Quantized Inference Designs

Every entry below was evaluated deterministically in `sim.py` (`7.5B` target LLM, `32` layers, `8` GQA KV heads, `ctx=8K` unless noted) across `Mobile-8GB-5W`, `Tablet-16GB-10W`, and `EdgePC-32GB-15W` SoCs and rejected with exact quantitative failure modes.

---

### 1. `[NOT PROMISING]` Uncompressed / W8A8 Autoregressive Decode on Mobile & Tablet
- **Idea:** Run `FP16` or `W8A8` with `FP16-KV` to preserve near-zero perplexity loss (`+0.00` to `+0.04` PPL).
- **Why it failed:** Exceeds unified LPDDR5X capacity on `8 GB` smartphones (`17.39 GB` FP16; `10.51 GB` W8A8 -> immediate OOM), and even where it fits (`16–32 GB`), reading `7.5–15 GB` of weights per single token saturates LPDDR5X bandwidth and burns `1.07–1.97 J/tok` at `7.1–13.2 tok/s`.
- **Quantitative failure mode (`sim.py`, `ctx=8K`):**
  - **Mobile-8GB-5W:** Both `FP16` (`17.39 GB`) and `W8A8` (`10.51 GB`) **OOM** (`> 8 GB`).
  - **Tablet-16GB-10W:** `FP16` (`18.19 GB`) **OOMs**; `W8A8` runs at only `9.4 tok/s` sustained (`1.067 J/tok`, **4.54x worse energy/token** than `NVFP4 + INT4-KV + Spec(g=4)`).
  - **EdgePC-32GB-15W:** `FP16` runs at `7.1 tok/s` (`1.968 J/tok`, **7.97x worse energy/token** and **8.56x slower** than `NVFP4 + INT4-KV + Spec(g=4)`).

---

### 2. `[NOT PROMISING]` Naive Burst-and-Hard-Throttle Thermal Governor (`NaiveThrottle`)
- **Idea:** Run the NPU and LPDDR5X at peak boost voltage/frequency until junction temperature hits `T_max = 85 C`, then duty-cycle / hard-throttle with hysteresis at peak voltage rather than smoothly scaling voltage+frequency via DVFS ($P \propto f^{2.1}$).
- **Why it failed:** Duty-cycling at peak $V_{\text{dd}}$ scales dynamic power only linearly with throughput (`~1.0` exponent + `12%` hysteresis tax), forfeiting the quadratic voltage-scaling efficiency of CMOS DVFS.
- **Quantitative failure mode (`sim.py`, `NVFP4 + INT4-KV + Spec(g=4)`):**
  - **Mobile-8GB-5W (`5 W` TDP):** Sustained throughput collapses from `26.0 tok/s` (`72%` of burst) down to **`16.0 tok/s` (`45%` of burst)** after `28.2s`, spiking energy from `0.192 J/tok` to **`0.312 J/tok` (+62.5% worse)**.
  - **Tablet-16GB-10W (`10 W` TDP):** Drops from `42.6` to **`32.0 tok/s`**, `0.312` vs `0.235 J/tok` (+32.8% worse).
  - **EdgePC-32GB-15W (`15 W` TDP):** Drops from `60.8` to **`48.0 tok/s`**, `0.312` vs `0.247 J/tok` (+26.3% worse).

---

### 3. `[NOT PROMISING]` Aggressive Speculative Lookahead (`OverSpec gamma=8`) Under Thermal Cap
- **Idea:** Push speculative draft depth to `gamma = 8` to maximize target weight-read amortization on LPDDR5X.
- **Why it failed:** At `gamma = 8`, draft acceptance decays (`alpha = 0.68`) while target verification FLOPs (`9x` tokens) and KV bandwidth overhead surge—pushing the NPU into compute-bound burst power (`t_thr = 24.7s` on `5 W` mobile) and triggering severe throttling.
- **Quantitative failure mode (`sim.py`, `ctx=8K`):**
  - **Mobile-8GB-5W:** Sustained throughput plunges to **`11.4 tok/s` (`40%` retention)** vs `26.0 tok/s` for `gamma=4` (**-56.2% slower**), and energy explodes to **`0.437 J/tok` (2.28x worse)**.
  - **EdgePC-32GB-15W:** Drops to **`34.3 tok/s`** (`0.437 J/tok`) vs `60.8 tok/s` (`0.247 J/tok`) for `gamma=4`.

---

### 4. `[NOT PROMISING]` Ultra-Low-Bit `W2A8 + INT2-KV` Compression
- **Idea:** Drop weights to 2-bit (`2.25 bpw`) and KV cache to 2-bit (`2.35 bits`) to minimize LPDDR5X traffic (`4.71 GB` total on `8 GB` mobile) and maximize raw tok/s.
- **Why it failed:** 2-bit weight clipping + 2-bit KV quantization noise compound catastrophically on long-context attention, destroying generation quality for only `+2.3%` sustained tok/s over `NVFP4 + INT4-KV` (since thermal TDP, not DRAM bytes, caps sustained speed!).
- **Quantitative failure mode (`sim.py`, `ctx=8K`):**
  - **Perplexity collapse:** `PPL = 10.28` (**`+4.83` PPL** vs FP16 `5.45`), compared to `5.60` (`+0.15`) for `NVFP4 + INT4-KV`.
  - **Thermal wall:** On `Mobile-8GB-5W`, `W2A8` throttles *sooner* (`21.2s` vs `28.2s`) and achieves `26.6 tok/s` vs `26.0 tok/s`—virtually zero sustained speedup in exchange for catastrophic accuracy loss.
