# Quantized Communication Collectives (`quantized-comm-collectives/`)

**Wave 11 / Loop 7 (Audit Sections 4.6, 5.2)** — Deterministic numerical + network-topology benchmark, two novel research-grade quantized collective algorithms (`HR-EF-AllReduce`, `Asym-Q-A2A`), adversarial falsification (`breaks_at`), and 5 machine-checked **Lean 4.36.0** core theorems (`0 sorry`, `0 custom axioms`).

## Research Scope & Architecture

Evaluates FP8/INT4 quantized AllReduce and MoE All-to-All collectives across $P \in \{8, 32, 64, 256\}$ ranks, message sizes $M \in \{64\text{ KB}, 1\text{ MB}, 32\text{ MB}, 256\text{ MB}\}$ on an 8-GPU/node NVLink ($450\text{ GB/s}$) + NDR InfiniBand ($50\text{ GB/s}$) + SHARP/NVSHMEM cluster, under realistic LLM distributions (Gaussian, coherent $\pm 12\sigma$ heavy-tailed outliers, sparse MoE activations, and small biased gradients).

### Novel Algorithms
1. **`HR-EF-AllReduce` (Hadamard-Rotated Residual-Error-Feedback Hierarchical Collective):** Performs exact FP32 intra-node NVLink ReduceScatter across $G=8$ GPUs, adds per-node residual error buffers $e_n^{(t)}$, applies orthonormal block Walsh-Hadamard rotation ($B=64$), quantizes **once** ($O(1)$ rounds vs. Ring's $P-1$ rounds) to groupwise INT4 ($4.25$ bits/elem incl. FP16 scales) or FP8 over InfiniBand, and updates exact residuals $e_n^{(t+1)} = u_n^{(t)} - H_D^\top Q(H_D u_n^{(t)})$.
2. **`Asym-Q-A2A` (Adaptive Precision Dispatch-Combine for MoE All-to-All):** Exploits the fundamental asymmetry between post-RMSNorm MoE Dispatch tokens (bounded range $\implies$ Hadamard-INT4/FP8) and unnormalized post-SwiGLU Combine outputs ($\pm 12\sigma$ outlier channels entering the residual stream $\implies$ BF16 or FP8-E5M2 + 1% dynamic outlier-channel BF16 bypass).

## Headline Quantitative Results

### 1. Heavy-Tailed ($\pm 12\sigma$) AllReduce Accuracy & Quantization Rounds
| Ranks $P$ | Hop-Ring-INT4 (Rounds) | Direct-INT4 (Rounds) | `HR-EF-INT4` (Rounds) | MSE Gain vs. Direct | MSE Gain vs. Hop-Ring |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $P=32$ | 5.76 dB (31) | 18.97 dB (1) | **30.01 dB (1)** | **12.69×** | **266.0×** |
| $P=64$ | 6.00 dB (63) | 22.18 dB (1) | **32.96 dB (1)** | **11.94×** | **495.5×** |
| $P=256$ | 5.64 dB (255) | 27.90 dB (1) | **38.82 dB (1)** | **12.36×** | **2079.6×** |

### 2. Multi-Node Topology Latency & IB Volume ($P=256$, 32 Nodes × 8 GPUs)
| Message Size $M$ | Ring-BF16 | Hier-2D-BF16 | `HR-EF-INT4` (IB Red.) | SHARP+NVSHMEM-BF16 | SHARP+NVSHMEM-FP8 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `64 KB` *(tiny)* | 2042.6 µs | 49.6 µs | 58.9 µs *(0.84× slowdown)* | **15.4 µs (3.21×)** | 27.4 µs |
| `1 MB` | 2081.8 µs | 58.2 µs | 64.1 µs *(0.91× slowdown)* | **21.8 µs (2.67×)** | 32.6 µs |
| `32 MB` | 3376.9 µs | 342.0 µs | **236.5 µs (1.45×, 3.77× IB)** | 232.9 µs | **206.9 µs (1.65×)** |
| `256 MB` | 12735.5 µs | 2393.2 µs | **1482.7 µs (1.61×, 3.77× IB)** | 1758.0 µs | **1466.3 µs (1.63×)** |

### 3. Multi-Step Error-Feedback Convergence ($P=32$, 40 Steps, Small Grad + $\pm 12\sigma$ Outliers)
- **Initial Loss:** `0.03208`
- **FP64 Exact Reference:** `0.000695` (`rel_err = 0.1719`)
- **`HR-EF-INT4`:** **`0.000698`** (`rel_err = 0.1722`, within `+0.37%` of FP64; exact telescoping conservation max error **`1.07e-14`**)
- **`No-EF-INT4` (Falsified):** **`0.03115`** (`rel_err = 0.9857` — **97.1% of initial loss remains; complete stall**)

### 4. MoE All-to-All (`Asym-Q-A2A`, $P=64, M=32\text{ MB}$)
| Scheme | Overall SNR | Bulk-Channel SNR | Comm Reduction | Time ($P=64, 32\text{ MB}$) |
| :--- | :---: | :---: | :---: | :---: |
| `BF16-Sym-A2A` (Baseline) | 50.88 dB | 50.73 dB | 1.00× | 1230.4 µs |
| `INT4-Sym-A2A` *(Falsified)* | 11.60 dB | **8.71 dB** | 3.76× | 455.9 µs |
| `Reversed-Asym (BF16 + INT4)` | 13.42 dB | **9.58 dB** | 1.58× | 843.1 µs |
| **`Asym-Q-A2A (INT4-Had + BF16)`** | **16.12 dB** | **16.19 dB** | **1.58×** | 846.1 µs |
| **`Asym-Q-A2A-Outlier (INT4-Had + FP8-E5M2+1%BF16)`** | **15.95 dB** | **15.77 dB** | **2.54×** | **608.4 µs (2.02×)** |
| **`Asym-Q-A2A-FP8 (FP8-E4M3-Had + BF16)`** | **31.40 dB** | **31.25 dB** | **1.32×** | 992.9 µs |

## Reproduction & Verification

```bash
python3 quantized-comm-collectives/verify.py
pytest quantized-comm-collectives/tests/
lean quantized-comm-collectives/proofs.lean
```
