# Speech Codec & Full-Duplex Streaming Latency Lab (`speech-codec-streaming-lab/`)

Multi-pathway signal-processing and systems-latency laboratory for **Audit Section 4.10.4** (*Low-Frame-Rate Semantic-Acoustic Audio Codecs: Mimi 12.5 Hz vs. EnCodec/DAC 50–75 Hz & Full-Duplex Speech-LLM Latency Budgets*).

## Modules
- `src/signals.py`: Deterministic 24 kHz synthetic audio benchmark generator (`clean_speech` with 8 formant phoneme classes, `rapid_transients`, `multispeaker_nonspeech`) + SI-SDR, Mel-LSD, codebook utilization, and normalized perplexity metrics.
- `src/rvq_codec.py`: Real causal strided frame DCT-PCA + Multi-Stage RVQ codec supporting Mimi-style split semantic-acoustic RVQ-1 distillation, EnCodec/DAC high-rate RVQ, single-codebook codecs, codebook-collapse ablation, and zero-delay parallel-prediction ablation.
- `src/kv_budget.py`: Closed-form 7B-class GQA LLM KV-cache growth (`128 KiB/tok`), 32K context duration, and H100 SXM5 Real-Time Factor (RTF) sweep across $f \in \{12.5, 25, 50, 75\}\text{ Hz}$ and $Q \in \{1, 4, 8, 12\}$.
- `src/duplex_simulator.py`: Stochastic Gamma-jitter + adaptive jitter buffer + queueing-stability simulator evaluating full-duplex Mouth-to-Ear (M2E) latency against the `200–300 ms` human conversational turn-taking SLO.
- `src/benchmark.py`: Master reproducible benchmark runner (`results.json`).
- `verify.py` & `tests/test_speech_codec_lab.py`: Fast (<15s), deterministic verification suite.

## Reproduction Commands
```bash
cd speech-codec-streaming-lab
python3 verify.py              # Runs full benchmark + pytest + claim.json check (<5s)
python3 -m src.benchmark       # Prints all tables and writes results.json
pytest -v                      # Runs 8 deterministic unit & parity tests
```

## Key Verified Findings
- **Mimi 12.5 Hz / $Q=8$ Split Semantic-Acoustic + Moshi Depth Transformer (`[PROMISING]`):** `96.0%` RVQ-1 phoneme probe accuracy (`1.10 kbps`, `100 tok/s`), **`54.0x`** smaller KV cache than flattened `75 Hz × 9` (`93.75` vs. `5,062.50 MiB/min`; `43.69` vs. `0.81 min` in 32K context), `RTF = 0.221`, and **`p95 = 171.7 ms`** ($\tau=0$) / **`251.7 ms`** ($\tau=1$) — strictly inside the `200–300 ms` duplex SLO.
- **Hybrid 25 Hz / $Q=8$ + Depth Transformer (`[PROMISING]`):** Halves frame stride (`80 -> 40 ms`) to reach **`p95 = 131.7 ms`** (`RTF = 0.443`, `187.50 MiB/min` KV, `21.85 min` in 32K context).
- **Verified `[NOT PROMISING]` Dead Ends:**
  1. `75 Hz × 9` flattened AR (`675 tok/s`): `RTF = 4.488x`, `5,062.50 MiB/min` KV, queue explodes to `p95 = 16,716.7 ms` over 5 s.
  2. Non-causal lookahead (`160 ms` total): pushes M2E to `p95 = 411.7 ms` despite `RTF = 0.221`.
  3. Dropping semantic distillation + EMA dead-code reset: collapses codebook utilization (`59.0% -> 15.6%`) and RVQ-1 phoneme accuracy (`96.0% -> 20.0%`).
  4. Zero-delay parallel codebook prediction (no Depth Transformer): saves only `3.96 ms/frame` while degrading coherence (`0.677 -> 0.604`), SI-SDR (`-1.74 dB`), and Mel-LSD (`+0.92 dB`).
  5. MusicGen linear delay pattern ($\Delta_q = q$) at `12.5 Hz / Q=8`: adds `(Q-1)*80 = 560.0 ms` algorithmic delay (`p95 = 727.3 ms`).
