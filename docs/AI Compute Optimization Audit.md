# Adversarial Research Audit: Fundamental Algorithms & Hardware–Software Co-Design for AI Compute Efficiency

> **Audit Scope & Provenance Note:** This standalone report audits fundamental mathematical, algorithmic, systems, and hardware–software co-design levers that make AI cheaper, faster, or more energy-efficient. Every item from the prior seed inventory is preserved, categorized, and audited against primary literature and strong baselines, and expanded via a four-track adversarial gap audit covering inference/architectures, training/distributed systems, kernels/hardware, and multimodal/agentic/retrieval/math baselines through late 2026. Entries are explicitly tagged as **`[Prior Audit]`**, **`[Correction]`**, or **`[New Finding]`**. No local hardware benchmarks were executed during the generation of this document; all empirical figures are attributed to their primary sources with hardware, workload, and baseline conditions specified, and proposed experiments are clearly distinguished from verified results.

---

## 1. Plain-English Executive Summary

Most "AI speedups" fail in practice because they optimize the wrong bottleneck. Imagine a chef who can chop vegetables twice as fast (higher FLOPs), but spends 95% of their time walking to a distant pantry to fetch ingredients one by one (memory bandwidth and latency). In modern AI—especially single-user LLM decoding—the processor is that chef: it sits idle waiting for model weights and KV caches to travel from memory (HBM or DRAM) to the compute units.

The most consequential findings of this audit are:

1. **Data Movement and Synchronization Dominate Arithmetic:** For autoregressive decoding at small batch sizes, reducing floating-point operations (FLOPs) yields almost zero speedup unless it simultaneously reduces *bytes moved from HBM* or *kernel launch / communication synchronization overhead*. Conversely, during large-batch prefill and training, compute density, tensor-core utilization, and inter-node collective communication dominate.
2. **Exactness vs. Approximation Must Be Strictly Separated:** An exact optimization (like FlashAttention's online softmax, FlashInfer's sorting-free top-$p$, Mirage Persistent Kernel, or Engram's fused hash dispatch) preserves the mathematical output of the model. An approximate optimization (like KV eviction/quantization, token merging, or sparse attention) changes the model's function and *must* be evaluated on rare failure modes—such as needle-in-a-haystack recall, OCR, or strict JSON formatting—not just average perplexity.
3. **Asymptotic Math Rarely Translates Directly to Wall-Clock Speed:** Breakthroughs in matrix multiplication exponents (such as AlphaEvolve's $4 \times 4$ complex tensor decomposition or OpenAI's formalized $9/4$ exponent bounds in restricted models) are mathematically significant, but their large hidden constants, poor numerical stability, and irregular memory access patterns prevent them from beating hardware-aligned GEMM kernels on current GPUs.
4. **Cross-Disciplinary Baselines Already Exist:** Many "novel" ML efficiency ideas are rediscoveries from databases (Block-Max WAND for exact top-$k$ pruning), numerical linear algebra (randomized sketching, multigrid preconditioning), information theory (Shannon rate-distortion bounds driving trellis-coded quantization), streaming algorithms (Count-Min Sketch), and HPC (communication-avoiding 2.5D matmul, symmetric memory / RDMA kernel-bypass).
5. **The Highest-Leverage Near-Term Wins Are Co-Designed Memory Hierarchies & End-to-End Scheduling:** Combining compressed state representations (MLA, cross-layer KV sharing, tiered Mooncake/CXL KV fabrics), hardware-aligned microscaling or trellis quantization (MXFP4/NVFP4, SpinQuant, QTIP/CurveTQ), matrix-preconditioned training (Muon/SOAP) with zero-bubble/overlapped collectives (DualPipe/Flux), and zero-overhead execution (persistent megakernels, EAGLE-3 speculation, workflow-aware agent scheduling) delivers the largest real-world reductions in energy and latency per token.

---

## 2. Workload & Bottleneck Map

To evaluate any optimization, we must separate four distinct costs:
1. **Operation Count ($F$):** Arithmetic operations (FLOPs / MACs).
2. **Data Movement ($B$):** Bytes transferred across the memory hierarchy (SRAM $\leftrightarrow$ HBM $\leftrightarrow$ Host DRAM $\leftrightarrow$ NVMe $\leftrightarrow$ Network).
3. **Synchronization & Control ($S$):** Kernel launches, host-device barriers, and distributed collective latencies.
4. **Model Evaluations ($E$):** Number of forward/backward passes (e.g., diffusion NFE, speculative verification steps, test-time reasoning steps, or training steps to target loss).

### Roofline & Amdahl Framing

The attainable performance $P$ (in FLOP/s) of a kernel with arithmetic intensity $I = F / B$ (FLOPs per byte) on hardware with peak compute $P_{\text{peak}}$ and memory bandwidth $\beta$ is bounded by:

$$P \le \min\left(P_{\text{peak}}, \; \beta \cdot I\right)$$

The hardware's **ridge point** is $I^* = P_{\text{peak}} / \beta$. On modern GPUs (e.g., Hopper/Blackwell FP16/FP8), $I^* \approx 250\text{--}1000\text{ FLOP/byte}$.
* **Batch-1 Decode (Linear Layers):** Loading a weight matrix $W \in \mathbb{R}^{d \times d}$ in FP16 ($2d^2$ bytes) for a single token performs $2d^2$ FLOPs, giving $I \approx 1\text{ FLOP/byte} \ll I^*$. It is strictly **memory-bandwidth bound**.
* **Prefill / Large-Batch Training:** Processing $T$ tokens with the same weights yields $I \approx T\text{ FLOP/byte}$. Once $T > I^*$, the workload transitions to **compute bound**.

By **Amdahl's Law**, if a kernel accounts for fraction $f$ of total step time and is sped up by factor $k$, the end-to-end speedup is:

$$S_{\text{total}} = \frac{1}{(1 - f) + f / k}$$

This explains why AlphaEvolve's $23\%$ speedup on a single matmul kernel translated to $\sim 1\%$ end-to-end training speedup.

### Bottleneck Matrix by Regime

| Workload Regime | Dominant Bottleneck | Primary Cost Term | Secondary Bottleneck | High-Leverage Levers |
| :--- | :--- | :--- | :--- | :--- |
| **LLM Prefill (Short Context)** | Compute (Tensor Cores) | $F$ (GEMM) | Activation memory | FP8/FP4 microscaling, kernel fusion, 2:4 sparsity |
| **LLM Prefill (Long Context)** | Attention Compute & HBM | $F \propto N^2 d$, $B$ | Context parallelism comms | FlashAttention-3/4, Ring/Ulysses CP, sparse/hybrid attention |
| **LLM Decode (Batch 1, Edge/Phone)** | DRAM Bandwidth & Latency | $B$ (weights + KV) | Launch overhead ($S$) | Low-bit weight quant (INT4/TCQ/LUT), GQA/MLA, EAGLE-3 |
| **LLM Decode (Large Batch, Cluster)** | KV Cache Capacity & BW | $B$ (KV) + $S$ (MoE/TP) | All-to-All / All-Reduce | PagedAttention, Mooncake/LMCache, KV quant, Flux, DeepEP |
| **LLM Training (Cluster)** | Compute + Interconnect | $F$ + Network $B, S$ | Optimizer/activation HBM | Muon/SOAP, DualPipe/ZB-V, ZeRO/FSDP, FP8/MXFP4, ByteCheckpoint |
| **RL Post-Training (RLHF/RLVR)** | Long-Tail Rollouts & Resharding | $E \times B$ + $S$ | Critic/Actor HBM | GRPO, StreamRL/SeamlessFlow, veRL 3D-HybridEngine |
| **Diffusion / Video Generation** | Model Evaluations & 3D Attn | $E \times F$ | Spatial-temporal attention | DPM-Solver++, TeaCache, SageAttention2/SpargeAttn, STA/Radial |
| **Agentic / Compound AI** | Tool I/O & Prefix Redundancy | $S$ + $E \times F$ | KV-cache thrashing | RouteLLM/FrugalGPT, Parrot DAG scheduling, LLMCompiler/PASTE |
| **Retrieval / RAG** | Random I/O & Tail Latency | $B$ (index) + $S$ | Exact scoring compute | RaBitQ, MRL + binary rescore, Seismic, PLAID/MUVERA, Block-Max WAND |

---

## 3. Opening Distinction: Asymptotic Math vs. Practical Speed

### 3.1 AlphaEvolve: Kernel Discovery vs. Tensor Rank `[Prior Audit]` `[Correction]`
* **What runs:** DeepMind's AlphaEvolve uses an LLM-guided evolutionary loop to search for both low-level hardware kernels and algebraic matrix multiplication decompositions.
* **Verified Claims:**
  1. **Gemini Matmul Kernel:** DeepMind reported a **$23\%$ speedup** on a specific matrix multiplication kernel used in Gemini training, yielding a **$1\%$ reduction** in overall Gemini training time ([DeepMind Blog, May 2025](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)).
  2. **$4 \times 4$ Complex Matrix Multiplication:** AlphaEvolve discovered an algorithm requiring **48 scalar multiplications** for $4 \times 4$ complex-valued matrices, improving on Strassen's 1969 bound of 49.
* **Correction / Caveat:** Neither result is a universal speedup or a proof of global optimality. The $23\%$ kernel win is an engineering/scheduling optimization for a specific matrix shape and TPU/accelerator topology, subject to Amdahl's Law ($1\%$ end-to-end). The 48-multiplication tensor decomposition is an algebraic rank breakthrough, *not* a practical GPU kernel: it increases additions, harms floating-point numerical stability, and breaks regular memory tiling.

### 3.2 OpenAI's $9/4$ Matrix Multiplication Exponent Preprint/Formalization `[Prior Audit]` `[Correction]`
* **Source:** OpenAI Math / Lean formalization ([`openai/math/blob/main/lean/docs/107.md`](https://github.com/openai/math/blob/main/lean/docs/107.md)).
* **Exact Statement & Arithmetic Model:** Theoretical bounds on the matrix multiplication exponent $\omega$ (such as $\omega \le 9/4 = 2.25$ or related restricted-model/group-theoretic/laser-method bounds formalized in Lean) operate in the **algebraic complexity model** (counting ring multiplications over a field, ignoring bit-precision, memory hierarchy, and constant factors).
* **Why It Does Not Imply Practical Speed:** Even if $\omega$ is lowered asymptotically (e.g., toward $2.25$ or $2.371$), the crossover point $N_0$ where the asymptotic algorithm beats standard $O(N^3)$ blocked GEMM or Strassen's algorithm is astronomically large—far exceeding the matrix sizes ($N \sim 10^3\text{--}10^5$) used in AI—and the algorithms suffer from catastrophic numerical instability and prohibitive memory-movement constants.
* **Verification Status:** Formalization in Lean verifies the *logical validity* of the mathematical proof within the formalized axioms; it makes no claim about wall-clock performance on silicon.

---

## 4. Core Workloads Audit

### 4.1 Exact Attention `[Prior Audit]` `[New Finding]`
* **What runs:** Scaled dot-product attention: $\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V$.
* **What is wasted:** Standard implementations materialize the $N \times N$ attention matrix in HBM, requiring $O(N^2)$ HBM reads/writes.
* **Algorithmic Change:** Tiled/online softmax (FlashAttention 1/2/3/4) keeps $Q, K, V$ tiles in fast on-chip SRAM, updating running max $m_i$ and normalizer $\ell_i$ on the fly.
* **I/O Lower Bound:** Dao et al. proved that for SRAM size $M$, exact attention requires $\Omega\left(\frac{N^2 d^2}{M}\right)$ HBM accesses when $d^2 \le M$ (FlashAttention achieves $\Theta(N^2 d^2 / M)$).
* **Exactness:** Preserves mathematical output up to floating-point reassociation; **not bitwise identical** to naive attention due to non-associativity of floating-point addition.
* **Complexity Limit:** Dense exact attention remains strictly $O(N^2 d)$ in FLOPs at fixed head dimension $d$.
* **`[New Finding]` FlashAttention-3 / FlashAttention-4 (Hopper & Blackwell Co-Design):** On Hopper/Blackwell GPUs, the bottleneck shifts from HBM bandwidth to **warp-group asynchronous scheduling and special-function unit (SFU) throughput** (`exp2`). FlashAttention-3/4 uses warp-specialization (producer warps issuing TMA loads, consumer warps executing WGMMA/tcgen05), FP8 block quantization with incoherent processing, and software-pipelined softmax to hide SFU latency.
* **Sources:** [FlashAttention (Dao et al., 2022)](https://arxiv.org/abs/2205.14135); [FlashAttention-3 (Shah et al., 2024)](https://arxiv.org/abs/2407.08608).

### 4.2 Decode and Serving Systems `[Prior Audit]` `[New Finding]`
* **What runs:** Autoregressive token generation reading the full KV cache every step.
* **What is wasted:** Fragmented KV memory allocation (wasting 60–80% of VRAM), redundant prefill of shared system prompts, and head-of-line blocking when long prefills stall decode batches.
* **Existing Strong Baselines:**
  * **KV Paging & Prefix Reuse:** vLLM's PagedAttention and SGLang's RadixAttention eliminate fragmentation and reuse shared prefixes via radix trees (exact).
  * **Ragged Batches & Continuous Batching:** Orca / vLLM pack variable-length sequences without padding.
  * **Prefill/Decode Disaggregation & Chunked Prefill:** Sarathi-Serve (chunked prefill) and DistServe / Splitwise (disaggregated prefill/decode pools) decouple Time-To-First-Token (TTFT) from Inter-Token Latency (ITL), trading off KV-cache network transfer overhead (RDMA/NVLink).
  * **Architectural KV Compression:** Grouped-Query Attention (GQA), KV quantization (FP8/INT4, approximate), and **DeepSeek Multi-Head Latent Attention (MLA)** / **DeepSeek V4 CSA/HCA** (compressing KV into a low-rank latent vector or hierarchical/compressed sparse attention).
* **`[New Finding]` Cache Packing & Layout Co-Design:** Storing KV caches in `NHD` vs. `HND` or paged block-swizzled layouts directly impacts L2 cache hit rates and TMA vectorized load efficiency during decode. Misaligned page sizes cause severe memory-controller amplification.
* **When it fails:** Prefill/decode disaggregation fails when interconnect bandwidth between prefill and decode nodes is too slow relative to prompt length, making KV transfer latency exceed TTFT savings.

#### 4.2.1 Training-Free KV Eviction & Query-Aware Page Selection (StreamingLLM, H2O, SnapKV, DuoAttention, Quest) `[New Finding]`
* **What runs / what is wasted:** Long-context decoding ($32\text{K}\text{--}1\text{M}$ tokens) reads the entire KV cache from HBM every step ($B \propto L \cdot N \cdot d$), even though attention mass concentrates on $<10\%$ of tokens in deeper layers. GQA and FP8 shrink bytes by a constant factor but remain linear in $N$.
* **Algorithmic/system mechanism:**
  * *Permanent eviction:* **StreamingLLM** retains initial attention-sink tokens plus a sliding window; **H2O** evicts low-cumulative-attention tokens; **SnapKV** performs one-time post-prefill eviction using pooled attention scores from the last 32–64 prompt tokens.
  * *Head-heterogeneous retention:* **DuoAttention** profiles heads offline into "retrieval heads" ($\sim 25\text{--}50\%$, full KV) and "streaming heads" (sinks + local window), splitting SDPA execution across head groups.
  * *Recoverable query-aware selection:* **Quest** retains the full KV cache in memory with per-page min/max key envelopes; at decode time it computes an element-wise upper-bound score against query $Q$ and loads only top-$K$ pages, reporting up to $7.03\times$ self-attention speedup and $2.23\times$ end-to-end decode latency reduction at 32K context.
* **Exact vs. Approximate:** Strictly **approximate**. Permanent eviction irreversibly destroys dropped tokens; Quest preserves the full cache but approximates softmax over unselected pages.
* **Strong baseline:** Dense paged attention (FlashInfer / vLLM) with GQA + FP8 KV cache and RadixAttention.
* **Primary failure modes:** StreamingLLM and H2O collapse on needle-in-a-haystack (NIAH) and multi-turn queries where a previously low-attention fact becomes relevant later; SnapKV degrades $>20\%$ relative to Full-KV at 1024-token budgets when the query shifts after the observation window. Quest saves HBM *bandwidth* ($B$) but does **not** reduce peak HBM *capacity*, and DuoAttention's heterogeneous head lengths incur extra SDPA kernel launch/synchronization overhead ($S$) at short contexts.
* **Sources:** [Quest (arXiv:2406.10774)](https://arxiv.org/abs/2406.10774); [RocketKV / SnapKV++ Analysis (arXiv:2502.14051)](https://arxiv.org/html/2502.14051v1); [Training-Free Per-Layer Sparse Attention Search (arXiv:2611.06133)](https://arxiv.org/html/2611.06133v1); [KV Cache Management Characterization (arXiv:2604.05012)](https://arxiv.org/html/2604.05012).

#### 4.2.2 Asymmetric Sub-4-Bit KV Quantization (KIVI, KVQuant) `[New Finding]`
* **What runs / what is wasted:** Uniform per-token FP8/INT4 KV quantization wastes bit budget or collapses in accuracy because Keys ($K$) exhibit persistent **per-channel** outliers across tokens while Values ($V$) exhibit **per-token** variance.
* **Algorithmic/system mechanism:** **KIVI** applies tuning-free 2-bit asymmetric quantization **per-channel** for $K$ and **per-token** for $V$ with a small FP16 residual buffer for recent tokens ($2.6\times$ peak memory reduction on Llama-2-7B, enabling $4\times$ larger batches and $2.35\times\text{--}3.47\times$ throughput). **KVQuant** adds pre-RoPE per-channel $K$ quantization, sensitivity-weighted non-uniform quantization (`nuqX`), dense-and-sparse outlier isolation in FP16, and attention-sink protection, enabling 3-bit KV with $<0.1$ perplexity degradation ($4.8\times$ footprint cut) and 2-bit 1M-context serving on a single A100-80GB.
* **Exact vs. Approximate:** **Approximate**.
* **Strong baseline:** Standard FP8 E4M3 / uniform INT4 KV cache quantization in vLLM / TensorRT-LLM.
* **Primary failure modes:** Non-uniform LUTs (`nuqX`) and sparse outlier storage break coalesced vectorized loads and add dequantization ALU overhead that offsets bandwidth savings at short contexts; at 2 bits, exact multi-digit passkey copying, strict code syntax, and RL train-inference parity degrade sharply without sink protection and FP16 residuals.
* **Sources:** [KIVI (arXiv:2402.02750)](https://arxiv.org/abs/2402.02750); [KVQuant (arXiv:2401.18079)](https://arxiv.org/abs/2401.18079).

#### 4.2.3 Cross-Layer KV Sharing & Low-Rank Factorization (CLA, YOCO, xKV) `[New Finding]`
* **What runs / what is wasted:** Even GQA and MLA cache independent KV states at every layer $l \in [1, L]$ despite strong cross-layer KV subspace alignment.
* **Algorithmic/system mechanism:** **Cross-Layer Attention (CLA)** shares KV projections across groups of 2–3 consecutive layers during training, halving KV size on top of MQA/GQA. **YOCO (You Only Cache Once)** stacks a cross-decoder atop a sliding-window/linear self-decoder that emits a single shared global KV cache, letting prefill exit before the cross-decoder (cutting 512K prefill from $\sim 180\text{ s}$ to $<6\text{ s}$). Post-hoc, **xKV** applies online SVD across concatenated adjacent-layer KV caches during prefill to store a shared basis $A_k$ and per-layer coefficients $B_\ell$ (up to $8\times$ compression on Llama-3.1/Qwen2.5/DeepSeek-V2 with $\le 3\%$ loss on RULER/LongBench and up to $4.23\times$ throughput).
* **Exact vs. Approximate:** CLA/YOCO are **architectural changes** (exact for their trained weights; require pretraining); xKV is **approximate** (truncated SVD).
* **Strong baseline:** Per-layer GQA or DeepSeek MLA.
* **Primary failure modes:** CLA/YOCO show perplexity penalties beyond $2\times\text{--}3\times$ sharing; xKV incurs online prefill SVD overhead and decode reconstruction cost unless paired with approximate selective reconstruction, reintroducing sparse-recall failures.
* **Sources:** [Cross-Layer Attention (arXiv:2405.12981)](https://arxiv.org/abs/2405.12981); [YOCO (arXiv:2405.05254)](https://arxiv.org/abs/2405.05254); [xKV (arXiv:2503.18893)](https://arxiv.org/pdf/2503.18893).

#### 4.2.4 KVCache-Centric Disaggregated Pools & Multi-Tier Offload (Mooncake, LMCache) `[New Finding]`
* **What runs / what is wasted:** Basic prefill/decode disaggregation still recomputes shared prefixes once GPU HBM fills, leaving terabytes of host CPU DRAM, NVMe SSDs, and cluster RDMA NICs idle.
* **Algorithmic/system mechanism:** **Mooncake** (FAST'25) pools cluster CPU DRAM, SSD, and RDMA bandwidth into a global paged KVCache fabric (**Mooncake Store**) coordinated by a cache-aware **Conductor** overlapping layer-wise KV streaming with incremental prefill—increasing production Kimi capacity by $75\%\text{--}115\%$ on A800/H800 clusters under strict TTFT/TBT SLOs. **LMCache** provides a modular multi-tier KV reuse layer across vLLM/SGLang deployments.
* **Exact vs. Approximate:** **Exact** (lossless KV reuse; approximate only if combined with KV quantization).
* **Strong baseline:** Local GPU-only prefix caching (vLLM PagedAttention / SGLang RadixAttention) with chunked prefill.
* **Primary failure modes:** **Transfer-vs-recompute inversion**—when RDMA/PCIe bandwidth saturates or prefix reuse is low (unique single-turn prompts), remote KV fetch exceeds local prefill recomputation; eviction thrashing degrades tail TTFT.
* **Sources:** [Mooncake (USENIX FAST '25 / arXiv:2407.00079)](https://arxiv.org/abs/2407.00079); [LMCache (arXiv:2510.09665)](https://arxiv.org/abs/2510.09665).

#### 4.2.5 Coherent Host-GPU Offload (NVLink-C2C / Coda) & CXL Memory Pooling (Beluga, TraCT, SAC) `[New Finding]`
* **What runs / what is wasted:** Offloading KV caches over PCIe Gen5 $\times 16$ ($64\text{ GB/s}$ unidirectional vs. $3.9\text{ TB/s}$ HBM on H100 NVL) or RDMA incurs severe serialization and stalls.
* **Algorithmic/system mechanism:** Even coherent **NVLink-C2C** is $9\times$ slower than HBM on Grace Hopper ($43\times$ on Vera Rubin); **Coda** co-designs self-speculative decoding with a log-structured GPU KV pool (coalesced DMA) and layer-pipelined prefetching, achieving $2.16\times\text{--}3.44\times$ higher throughput on GH200 over vLLM. **CXL Memory Pooling** (**Beluga**, **TraCT**, **SAC**) exposes rack-scale CXL-switched DRAM as byte-addressable DAX memory (`mmap` + `cudaHostRegister`), letting prefill and decode nodes share KV blocks directly without RDMA hops.
* **Exact vs. Approximate:** **Exact** (approximate only if paired with sparse top-$k$ KV retrieval as in SAC).
* **Strong baseline:** RDMA-based KV transfer (Mooncake) or standard vLLM GPU-only / PCIe-offloaded serving.
* **Primary failure modes:** Current CXL 2.0/3.0 hardware lacks full cross-node cache coherence and hardware atomics, requiring software flushing protocols; early real-hardware CXL pools show high latency ($\sim 640\text{ ns}$) and modest per-node bandwidth ($\sim 10.1\text{ GB/s}$ in TraCT), bottlenecking dense long-context decode.
* **Sources:** [Coda (arXiv:2612.22688)](https://arxiv.org/html/2612.22688); [Beluga (arXiv:2511.20172)](https://arxiv.org/html/2511.20172v1); [TraCT (arXiv:2512.18194)](https://arxiv.org/pdf/2512.18194); [SAC (arXiv:2606.19746)](https://arxiv.org/html/2606.19746v1).

#### 4.2.6 CPU–GPU Hybrid MoE & Sparse-Activation Offloading (KTransformers, PowerInfer) `[New Finding]`
* **What runs / what is wasted:** Ultra-large MoE models (DeepSeek-V3/V4, Kimi-K2) exceed single-node VRAM by $5\times\text{--}20\times$ despite activating only a small fraction of experts per token; naive PCIe weight streaming saturates the bus.
* **Algorithmic/system mechanism:** **KTransformers** (SOSP'25) pins dense attention, KV cache, and shared weights on GPU while executing cold/routed MoE experts directly on host CPUs using NUMA-aware layouts and Intel AMX/AVX-512 kernels overlapped with GPU execution ($1.25\times\text{--}1.76\times$ faster than llama.cpp at full precision, $1.77\times\text{--}1.93\times$ quantized, $2.42\times\text{--}4.09\times$ over Fiddler). **PowerInfer** (SOSP'24) pins hot neurons of dense sparse-activation models on GPU and computes cold neurons on CPU via online predictors ($\ge 93\%$ accuracy), reaching $82\%$ of A100 speed on OPT-30B with one RTX 4090.
* **Exact vs. Approximate:** **KTransformers:** Exact for matched weight quantization. **PowerInfer:** **Approximate** (predictor false negatives drop active neurons).
* **Strong baseline:** llama.cpp hybrid offload, Fiddler, or multi-GPU pure-VRAM serving.
* **Primary failure modes:** **Batch-size collapse**—host DRAM bandwidth ($\sim 200\text{--}400\text{ GB/s}$) bottlenecks as batch size grows and more unique experts activate per step; PowerInfer fails on modern SiLU/SwiGLU models lacking natural ReLU sparsity unless fine-tuned.
* **Sources:** [KTransformers (SOSP '25)](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf); [PowerInfer (SOSP '24 / arXiv:2312.12456)](https://arxiv.org/abs/2312.12456).

### 4.3 Sequence Alternatives, Sparsity & Dynamic Compute `[Prior Audit]` `[New Finding]`
* **What runs:** Local/sliding-window attention, linear attention, State-Space Models (SSMs like Mamba/Mamba-2 via parallel associative scans), structured convolutions (Hyena), and hierarchical/fast-multipole attention.
* **What is wasted:** Dense attention spends $O(N^2)$ compute even when most token pairs have near-zero attention weight.
* **Exactness:** **Changes model behavior** (not exact dense attention). Fixed-size recurrent state ($O(1)$ per step) compresses history into a finite-dimensional state.
* **When it fails:** Pure fixed-state SSMs and linear attention provably struggle with **rare long-range associative recall** (e.g., copying an arbitrary phone number or needle-in-a-haystack from 100K tokens ago) because of information-theoretic state capacity limits. Hybrid architectures (e.g., Jamba, Samba, or interleaved sliding-window + global attention) mitigate this by retaining a fraction of full-attention layers.

#### 4.3.1 Hardware-Aligned 2:4 Structured Weight Sparsity `[New Finding]`
* **What runs / what is wasted:** Unstructured pruning yields zero speedup on GPU Tensor Cores due to irregular indexing, while dense GEMMs load and multiply $100\%$ of weights even when half are near-zero.
* **Algorithmic/system mechanism:** **2:4 structured sparsity** enforces at most 2 non-zeros per contiguous block of 4 weights with 2-bit index metadata, cutting weight storage by $\sim 44\%$ and doubling peak math throughput on NVIDIA Ampere/Hopper/Blackwell Sparse Tensor Cores (aided by offline column permutations and Hessian-aware recovery like SparseGPT/Wanda).
* **Exact vs. Approximate:** **Approximate** (modifies weights).
* **Strong baseline:** Dense FP8 / W4A16 quantized GEMM.
* **Primary failure modes:** Stacking 2:4 sparsity with 4-bit quantization compounds accuracy loss on reasoning/factual recall; on batch-1 decode, 2:4 saves only $\sim 44\%$ weight bytes (due to metadata), not the $2\times$ FLOPs speedup seen in compute-bound prefill.
* **Sources:** [Accelerating Sparse Deep Neural Networks (arXiv:2104.08378)](https://arxiv.org/abs/2104.08378); [TASD Structured Sparsity Analysis (arXiv:2403.07953)](https://arxiv.org/html/2403.07953v3).

#### 4.3.2 Dynamic Contextual Activation Sparsity (Deja Vu, TurboSparse) `[New Finding]`
* **What runs / what is wasted:** Batch-1 decode loads all dense FFN weight rows from HBM even when $80\%\text{--}95\%$ of intermediate neurons are near-zero for a given token.
* **Algorithmic/system mechanism:** **Deja Vu** uses lightweight async MLP predictors to forecast active FFN neurons and attention heads for the next block and fetch only active rows ($>2\times$ latency cut on OPT-175B). **TurboSparse** (`arXiv:2406.05955`) replaces SwiGLU/SiLU with dReLU via lightweight continual training to push activation sparsity $>90\%$.
* **Exact vs. Approximate:** **Approximate** (predictor misses drop active neurons; TurboSparse alters the activation function).
* **Strong baseline:** Native MoE architectures (DeepSeek-V3/V4, Qwen3-MoE) with coalesced grouped-GEMM kernels.
* **Primary failure modes:** **Batch-size union collapse**—at $B \ge 8\text{--}16$, the union of active neurons across tokens approaches $100\%$, erasing HBM savings while keeping predictor/gather overhead; modern SwiGLU models lack natural exact zeros.
* **Sources:** [Deja Vu (arXiv:2310.17157)](https://arxiv.org/abs/2310.17157); [Storage-Aware Sparse LLM Inference (arXiv:2608.22643)](https://arxiv.org/html/2608.22643v1).

#### 4.3.3 Dynamic Depth Routing & Self-Speculative Early Exit (Mixture-of-Depths, LayerSkip) `[New Finding]`
* **What runs / what is wasted:** Standard Transformers route trivial tokens and hard logical pivots through all $L$ layers uniformly.
* **Algorithmic/system mechanism:** **Mixture-of-Depths (MoD)** applies a per-layer top-$k$ expert-choice router with fixed capacity $C < T$ so low-priority tokens bypass the attention+MLP block via the residual stream (stepping $>50\%$ faster at iso-FLOP quality). **LayerSkip** trains with progressive layer dropout and early-exit losses to enable **self-speculative decoding**—early layers draft tokens and upper layers verify in parallel (up to $2.16\times$ speedup on CNN/DM and $1.82\times$ on coding with zero external draft model).
* **Exact vs. Approximate:** MoD is **architectural**; naive early exit is **approximate**; LayerSkip's self-speculative verification mode is **exact**.
* **Strong baseline:** Dense Transformer + EAGLE-3, or shallower/narrower static models at iso-FLOPs.
* **Primary failure modes:** MoD's expert-choice routing is non-causal (requiring an error-prone causal predictor at autoregressive decode); skipping layer $l$ leaves holes in token $t$'s KV cache at layer $l$, forcing recomputation or attention gaps for later tokens.
* **Sources:** [Mixture-of-Depths (arXiv:2404.02258)](https://arxiv.org/abs/2404.02258); [LayerSkip (arXiv:2404.16710)](https://arxiv.org/abs/2404.16710); [Mixture-of-Depths Attention (arXiv:2603.15619)](https://arxiv.org/abs/2603.15619).

### 4.4 Generation, Sampling, Constrained Decoding & Test-Time Compute `[Prior Audit]` `[New Finding]`
* **Speculative Decoding (Draft/Verify):** A small draft model proposes $\gamma$ tokens, verified in parallel by the target model in one forward pass. Using rejection sampling, it **mathematically preserves the exact target distribution**. Fails when acceptance rate $\alpha$ is low (high temperature, domain shift, or weak draft model) or when batch size is already large enough to make verification compute-bound.
* **Output Projection & Fused Top-$k$/Top-$p$:** Materializing full vocabulary logits ($V \sim 128\text{K}\text{--}256\text{K}$) in FP32 and sorting them ($O(V \log V)$) creates a massive memory and synchronization bottleneck.
* **Why Exact Top-$p$ Need Not Sort the Whole Vocabulary:** Exact nucleus (top-$p$) sampling only needs to find the probability threshold $\tau$ such that $\sum_{v: p_v \ge \tau} p_v \ge p$. This can be found in **$O(V)$ expected time** via iterative pivot-based partitioning / rejection sampling (as implemented in **FlashInfer's sorting-free Dual-Pivot / Top-$p$ sampling**), avoiding full $O(V \log V)$ radix/bitonic sorts.
* **Grammar-Constrained Decoding (XGrammar):** Enforcing JSON/CFG schemas naively requires evaluating a finite-state machine over all $V$ tokens on CPU every step. XGrammar splits tokens into context-independent (precomputed bitmasks) and context-dependent subsets, overlapping mask generation with GPU execution to achieve near-zero overhead.
* **Sources:** [FlashInfer](https://github.com/flashinfer-ai/flashinfer); [XGrammar (Dong et al., 2024)](https://arxiv.org/abs/2411.15100).

#### 4.4.1 Feature-Level Tree Speculation & Multi-Head Drafting (EAGLE-3, Medusa) `[New Finding]`
* **What runs / what is wasted:** Vanilla speculative decoding uses a separate draft LLM that lacks access to the target model's hidden features, capping acceptance rate $\alpha$ and requiring separate draft KV caches.
* **Algorithmic/system mechanism:** **Medusa** attaches $K$ MLP heads to the last hidden state to predict $t+1 \dots t+K$ in parallel with tree verification ($2.2\times$ speedup for Medusa-1; $2.3\times\text{--}3.6\times$ for Medusa-2). **EAGLE-3** fuses low-, mid-, and high-level target hidden states with the sampled token into a single-layer autoregressive draft decoder trained via "training-time test" and dynamic drafting trees—reporting up to $6.5\times$ batch-1 speedup ($\sim 1.4\times$ over EAGLE-2) and $1.38\times$ SGLang throughput gain even at batch 64.
* **Exact vs. Approximate:** **Exact** (lossless) for EAGLE-3 and Medusa-1 under rejection sampling; **approximate / modifies base model** for Medusa-2 or typical-acceptance heuristics.
* **Strong baseline:** Vanilla draft-model speculative decoding or standard vLLM/SGLang continuous batching.
* **Primary failure modes:** **Compute-bound saturation** once `batch_size × tree_width` crosses ridge point $I^*$ (gains collapse beyond batch 56–64); **checkpoint coupling** requires retraining heads whenever target weights update (EAGLE-3 needs $\sim 8\times$ more training data than EAGLE-1).
* **Sources:** [EAGLE-3 (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840); [Medusa (arXiv:2401.10774)](https://arxiv.org/abs/2401.10774).

#### 4.4.2 Draft-Free Parallel Decoding (Jacobi / Lookahead Decoding) `[New Finding]`
* **What runs / what is wasted:** Autoregressive decoding strictly serializes generation ($m$ passes for $m$ tokens) even when no compatible draft model or EAGLE head exists.
* **Algorithmic/system mechanism:** **Lookahead Decoding** recasts greedy decoding as parallel Jacobi fixed-point iteration in a single forward pass split into a 2D lookahead branch (populating an $n$-gram pool) and a parallel verification branch—achieving up to $1.8\times$ on MT-bench and up to $4\times$ on multi-GPU code completion with zero extra weights.
* **Exact vs. Approximate:** **Exact** (preserves greedy decoding output).
* **Strong baseline:** Standard AR decoding (draft-free) or EAGLE-3 (when training a draft head is viable).
* **Primary failure modes:** Step reduction scales only as $O(\log(\text{per-step FLOPs}))$, burning massive compute ($F$) and turning **net slower** as soon as batch size $> 1\text{--}4$; gains evaporate on high-entropy or non-greedy sampling.
* **Sources:** [Lookahead Decoding (arXiv:2402.02057)](https://arxiv.org/abs/2402.02057).

#### 4.4.3 Diffusion LLMs & Block-Diffusion Parallel Decoding (LLaDA, Block Diffusion / BD3-LM) `[New Finding]`
* **What runs / what is wasted:** Autoregressive models enforce strict left-to-right token generation ($E = N_{\text{out}}$ sequential passes).
* **Algorithmic/system mechanism:** **LLaDA** replaces next-token prediction with masked diffusion over bidirectional Transformers (matching ARM baselines on MMLU/GSM8K at $10^{23}$ FLOPs) to unmask multiple tokens per denoising step. **Block Diffusion (BD3-LM)** generates blocks of $L'$ tokens autoregressively while running discrete diffusion *inside* each block, restoring **arbitrary-length generation** and **KV-cache reuse** across completed blocks.
* **Exact vs. Approximate:** **Architectural paradigm change**; reducing denoising steps below block length trades joint multi-token coherence for fewer model evaluations ($E$).
* **Strong baseline:** Autoregressive LLMs accelerated with EAGLE-3 (already yielding $3\times\text{--}6.5\times$ tokens/step with *exact* joint AR distribution).
* **Primary failure modes:** Pure full-sequence diffusion (LLaDA) disables standard KV caching, forcing full-sequence recomputation every denoising step; aggressive parallel unmasking assumes conditional independence across simultaneous tokens, causing grammatical collisions, arithmetic slips, and malformed JSON/code.
* **Sources:** [LLaDA (arXiv:2502.09992)](https://arxiv.org/abs/2502.09992); [Block Diffusion (arXiv:2503.09573)](https://arxiv.org/abs/2503.09573).

#### 4.4.4 Test-Time Compute & Latent Reasoning Efficiency (s1 Budget Forcing, Coconut) `[New Finding]`
* **What runs / what is wasted:** Reasoning models (o1/R1-style) frequently overthink trivial prompts (burning thousands of redundant decode tokens $E$) or waste discrete language-token decode steps on planning/search that does not require surface natural language.
* **Algorithmic/system mechanism:**
  * **Budget Forcing (s1):** Directly controls test-time compute $E$ at decode time—either truncating runaway chains by injecting an end-of-thinking delimiter at a max-token budget, or extending under-thought chains by suppressing end-of-thinking and appending `"Wait"` to trigger self-correction (extrapolating s1-32B from $50\%$ to $57\%$ on AIME24).
  * **Continuous Latent Reasoning (Coconut):** Switches the LLM between language mode and latent mode (`<bot>`/`<eot>`), feeding the last continuous hidden state directly back as the next input embedding without projecting to discrete vocabulary logits—enabling parallel breadth-first search across multiple reasoning paths in continuous space with fewer forward passes than explicit CoT on planning-heavy tasks.
* **Exact vs. Approximate:** **Approximate / Architectural** (changes reasoning trajectory; Coconut requires multi-stage curriculum training).
* **Strong baseline:** Standard explicit Chain-of-Thought (CoT) with majority voting / best-of-$N$ or RLVR-trained adaptive reasoning models.
* **Primary failure modes:** Sequential budget forcing eventually hits context-window limits and plateaus (or degrades when forced to second-guess correct answers); Coconut loses human-auditable CoT interpretability, requires sensitive multi-stage curriculum training, and has not yet matched frontier explicit-CoT reasoning on open-ended math/coding benchmarks at large scale.
* **Sources:** [s1: Simple Test-Time Scaling (arXiv:2501.19393)](https://arxiv.org/abs/2501.19393); [Coconut: Continuous Latent Space Reasoning (arXiv:2412.06769)](https://arxiv.org/abs/2412.06769).

### 4.5 Training Efficiency `[Prior Audit]` `[New Finding]`
* **Kernel Fusion & Cross-Entropy:** Fusing RMSNorm, RoPE, SwiGLU gating, and **chunked/fused cross-entropy** (e.g., Apple's Cut Cross-Entropy / Liger-Kernel) avoids materializing the massive $[B \times L \times V]$ logits tensor in HBM, cutting peak memory by $>10\times$ for large vocabularies while remaining mathematically exact.
* **Sequence Packing:** Concatenating short examples into fixed-length sequences eliminates padding waste; requires block-diagonal attention masks (supported natively in FlashAttention `varlen`) to prevent cross-example leakage.
* **Activation Checkpointing vs. Reversible Layers:** Checkpointing trades $\sim 33\%$ extra compute for $O(\sqrt{L})$ activation memory (exact). Reversible layers (RevNet) reconstruct activations algebraically without storing them, but alter architecture and can introduce numerical drift.
* **Optimizer State & Low-Rank Updates:**
  * **ZeRO / FSDP:** Shards optimizer states, gradients, and parameters across GPUs (exact, trades memory for All-Gather/Reduce-Scatter comms).
  * **Adafactor / 8-bit Adam / GaLore:** Factors second-moment matrices or projects gradients into low-rank subspaces. **Changes optimization trajectory**; must be evaluated by *time and energy to equal downstream quality*, not just step time.
* **`[New Finding]` FP8 / MXFP4 Training with Stochastic Rounding:** Using microscaled block floating-point formats (OCP MXFP8/MXFP4) with stochastic rounding on master-weight/gradient accumulations reduces memory bandwidth and increases Tensor Core throughput by $2\times\text{--}4\times$, provided outlier channels are handled (e.g., via online Hadamard transforms or per-block scaling).

#### 4.5.1 Matrix-Preconditioned & Schedule-Free Optimizers (Muon, SOAP, Distributed Shampoo, Schedule-Free AdamW) `[New Finding]`
* **What runs / what is wasted:** Diagonal element-wise optimizers (AdamW) ignore cross-neuron gradient correlations in 2D transformer weight matrices, over-allocating step budget to dominant singular directions and wasting training FLOPs; cosine LR schedules also force pre-committing to a fixed horizon $T$.
* **Algorithmic/system mechanism:**
  * **Muon (MomentUm Orthogonalized by Newton-Schulz):** Applies 5-step BF16 Newton-Schulz iterations to orthogonalize 2D hidden-layer momentum matrices (keeping AdamW for embeddings/heads/1D params), halving optimizer-state memory vs. AdamW with $\sim 1\%\text{--}3\%$ step overhead. **Distributed Muon** keeps comms at $1.0\text{--}1.25\times$ ZeRO-1 AdamW and matches AdamW loss at **$\sim 52\%$ of training FLOPs ($\sim 2\times$ efficiency)** on scaling laws including the 3B/16B Moonlight MoE (5.7T tokens).
  * **Distributed Shampoo & SOAP:** Distributed Shampoo distributes Kronecker preconditioner ($L, R$) inversions across DP workers (MLCommons AlgoPerf external-tuning winner). **SOAP** runs AdamW inside Shampoo's slowly changing eigenbasis ($Q_L^\top G_t Q_R$), cutting large-batch LLM pretraining iterations by $>40\%$ and wall-clock time by $>35\%$ vs. AdamW ($\sim 20\%$ faster than Shampoo).
  * **Schedule-Free AdamW:** Unifies momentum and Polyak-Ruppert iterate averaging to eliminate explicit decay schedules (AlgoPerf Self-Tuning track winner).
* **Exact vs. Approximate:** **Changes optimization trajectory**; must be evaluated strictly by wall-clock time and Joules to equal downstream validation loss.
* **Strong baseline:** Hyperparameter-tuned ZeRO-1/FSDP AdamW with cosine or WSD schedules.
* **Primary failure modes:** Muon requires RMS update-norm matching ($\approx 0.2\sqrt{\max(A, B)}$), degrades if applied to fused QKV as a single matrix, and adds an extra BF16 gather under TP; SOAP/Shampoo incur heavy HBM footprint for $L, R, Q_L, Q_R$ on wide matrices and shrink in small-batch noisy regimes; Schedule-Free AdamW exhibits a **large-batch scaling cliff** (falling behind tuned AdamW around 2M tokens/batch).
* **Sources:** [Muon Blog (Jordan et al., 2024)](https://kellerjordan.github.io/posts/muon/); [Moonlight / Scalable Muon (arXiv:2502.16982)](https://arxiv.org/html/2502.16982v1); [Distributed Shampoo (arXiv:2309.06497)](https://arxiv.org/abs/2309.06497); [SOAP (arXiv:2409.11321)](https://arxiv.org/abs/2409.11321); [Schedule-Free (arXiv:2405.15682)](https://arxiv.org/abs/2405.15682); [ScheduleFree+ (arXiv:2605.19095)](https://arxiv.org/html/2605.19095v1).

### 4.6 Distributed Training and Inference `[Prior Audit]` `[New Finding]`
* **Collective Overlap & Topology Awareness:** Overlapping All-Reduce / Reduce-Scatter / All-Gather with GEMM compute (e.g., via tile-level pipelining or NVSHMEM symmetric memory) hides communication latency.
* **MoE Dispatch & Load Balancing:** Mixture-of-Experts suffers from severe All-to-All communication and straggler experts. **DeepEP** (DeepSeek's Expert Parallelism communication library) uses RDMA/NVLink-optimized low-latency kernels, and **EPLB** (Expert Parallelism Load Balancer) replicates hot experts across GPUs to balance compute. Note: replication charges extra HBM memory; dropping tokens or altering router capacity *changes model behavior*, whereas exact hot-expert replication preserves it.
* **Communication-Avoiding 2.5D Matmul:** Replicates input matrices by factor $c$ across a 3D processor grid to reduce communication volume by $\sqrt{c}$ (exact, trades memory for bandwidth).
* **Gradient Coding:** Uses erasure-coding redundancy across workers to tolerate stragglers in synchronous SGD (exact gradient recovery, charges extra compute/memory).
* **`[New Finding]` In-Network Reductions (NVLink SHARP):** Offloading All-Reduce arithmetic directly to NVSwitch fabric halves network traffic and frees GPU SMs for compute.

#### 4.6.1 Zero-Bubble Pipeline Parallelism (ZB-H1/H2/V) & DualPipe / DualPipeV `[New Finding]`
* **What runs / what is wasted:** Standard 1F1B / Interleaved 1F1B schedules serialize weight-gradient ($W$) computation onto the critical path of activation-gradient ($B$) propagation, creating warmup/cooldown bubbles and exposing cross-node MoE All-to-All latency.
* **Algorithmic/system mechanism:** **Zero-Bubble PP** splits backward into $B$ and $W$; **ZB-H1** defers $W$ to cut bubbles to $1/3$ of 1F1B at equal peak activation memory, while **ZB-H2 / ZB-V** drive bubbles near zero (up to $31\%$ throughput gain when memory limits relax). **DualPipe** (DeepSeek-V3) feeds microbatches bidirectionally from both pipeline ends, pairing forward and backward chunks ($F\&B$) to overlap attention/MLP compute directly with MoE All-to-All comms; **DualPipeV** applies a V-shaped schedule to retain this bubble reduction while halving DualPipe's $2\times$ weight-replication memory overhead.
* **Exact vs. Approximate:** **Mathematically exact** (preserves synchronous gradient semantics up to FP accumulation order).
* **Strong baseline:** Megatron-LM 1F1B and Interleaved 1F1B.
* **Primary failure modes:** Deferring $W$ increases activation HBM footprint in zero-bubble modes; imbalanced $T_F, T_B, T_W$ (embedding/head or MoE skew) breaks static schedules; original DualPipe doubles model weight memory per rank and requires custom fused `overlapped_forward_backward` modules.
* **Sources:** [Zero Bubble PP (arXiv:2401.10241)](https://arxiv.org/abs/2401.10241); [DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/pdf/2412.19437); [Sea AI Lab DualPipeV Analysis (2025)](https://sail.sea.com/blog/articles/63).

#### 4.6.2 Context Parallelism (Ring Attention vs. DeepSpeed-Ulysses) & Kernel-Fused TP+GEMM Overlap (Flux) `[New Finding]`
* **What runs / what is wasted:** Training 128K–4M+ contexts exceeds single-GPU HBM even with FlashAttention; meanwhile, Tensor Parallelism exposes All-Gather/Reduce-Scatter latency or fragments GEMM tiles when overlapped via coarse multi-stream chunks.
* **Algorithmic/system mechanism:** **Ring Attention** shards sequences across GPUs and passes KV blocks around a ring via P2P `SendRecv` overlapped with FlashAttention. **DeepSpeed-Ulysses** transposes sequence-sharded projections into head-sharded local attention via All-to-All (lower comm volume intra-node); 2D hybrids (**USP/LoongTrain**) nest Ulysses intra-node and Ring inter-node. For TP, **Flux** fuses P2P NVLink/NVSHMEM writes directly into a single CUTLASS GEMM kernel—yielding up to $1.24\times$ training speedup over Megatron-LM (128 GPUs), $1.66\times$ prefill / $1.30\times$ decode over vLLM, and $1.38\times\text{--}2.10\times$ over TransformerEngine overlap.
* **Exact vs. Approximate:** **Mathematically exact** (up to FP reassociation).
* **Strong baseline:** Megatron-LM Sequence Parallelism + NCCL / TransformerEngine medium-grained TP overlap.
* **Primary failure modes:** Ring Attention's compute shrinks quadratically while P2P comms shrink linearly, exposing comm overhead at high CP degrees, and causal masks require zigzag/striped load balancing; DeepSpeed-Ulysses is **strictly bounded by KV head count** ($CP \le H_{\text{kv}}$ under GQA without dummy-head padding); Flux requires architecture-specific CUTLASS tuning across sm80/sm90/sm100.
* **Sources:** [Ring Attention (arXiv:2310.01889)](https://arxiv.org/pdf/2310.01889); [DeepSpeed-Ulysses (arXiv:2309.14509)](https://arxiv.org/abs/2309.14509); [Flux (arXiv:2406.06858)](https://arxiv.org/html/2406.06858v1).

#### 4.6.3 Low-Communication & Geo-Distributed Training (DiLoCo, DeMo, PowerSGD) `[New Finding]`
* **What runs / what is wasted:** Synchronous DDP/FSDP requires high-bandwidth All-Reduce every step, confining training to monolithic InfiniBand clusters and transmitting redundant gradient updates over slower Ethernet/WAN links.
* **Algorithmic/system mechanism:** **DiLoCo** runs $M$ islands for $H$ local inner AdamW steps (e.g., $H=500$) before averaging parameter deltas with an outer Nesterov momentum step—cutting cross-island sync frequency by $500\times$ while matching or beating synchronous DP perplexity. **PowerSGD** compresses gradients via warm-started rank-$r$ power iteration ($>120\times$ compression on CNN/LSTM). **DeMo** decouples local momentum, synchronizing only the top-$k$ DCT frequency components with built-in error feedback ($85\times$ less data/GPU than AdamW-DDP on 300M–1B LLMs).
* **Exact vs. Approximate:** **Approximate** (alters optimization trajectory).
* **Strong baseline:** Synchronous AdamW DDP/FSDP at matched model size $N$ and token budget $D$.
* **Primary failure modes:** DiLoCo requires extra memory per replica for outer checkpoints/momentum and degrades if cadence $H$ is pushed too high without enough outer steps; PowerSGD's $O(r^2)$ orthogonalization struggles on high-rank transformer layers; DeMo remains unproven at $>100\text{B}$ frontier scale vs. DiLoCo + FP8 sync.
* **Sources:** [DiLoCo (arXiv:2311.08105)](https://arxiv.org/abs/2311.08105); [Scaling Laws for DiLoCo (arXiv:2503.09799)](https://arxiv.org/html/2503.09799v1); [DeMo (arXiv:2411.19870)](https://arxiv.org/html/2411.19870v2); [PowerSGD (arXiv:1905.13727)](https://arxiv.org/abs/1905.13727).

### 4.7 Data, Learning, and Distillation `[Prior Audit]`
* **Mechanisms:** Deduplication (MinHash/SimHash), curriculum learning, active example selection, and knowledge distillation reduce the number of training tokens ($E$) needed to reach a target loss.
* **Audit Caveat:** Every data-filtering or distillation method **alters the training objective**. Aggressive deduplication or synthetic filtering can silently degrade rare skills (e.g., obscure programming languages, long-tail factual recall) and out-of-distribution generalization.

### 4.8 Tokenization `[Prior Audit]`
* **Mechanisms:** Unicode normalization (NFC/NFKC), regex pretokenization, linear-time WordPiece (trie + Aho-Corasick failure links, e.g., FastWordPiece), and priority-queue/merged BPE.
* **Bottleneck Reality:** CPU tokenization is rarely a bottleneck during GPU LLM training/inference *unless* running high-throughput CPU-bound data pipelines, small-model serving, or streaming edge workloads where boundary handling and exact character-to-token offsets matter.
* **Critical Distinction:** *Tokenizing faster* (CPU throughput) is completely distinct from *needing fewer tokens* (fertility/compression ratio, which directly reduces GPU quadratic attention and decode steps).

### 4.9 Embeddings and Retrieval `[Prior Audit]` `[New Finding]`
* **Pipeline Decomposition:** Separate (1) encoder forward pass, (2) pooling/L2-normalization, and (3) vector/lexical search.
* **Exact vs. Approximate Search:** Exact cosine/dot-product/L2 can fuse GEMM with top-$k$ selection. Approximate Nearest Neighbor (ANN) indexes—HNSW (in-memory graph), IVF-PQ (compressed inverted lists), and DiskANN (SSD-backed)—trade recall for sub-millisecond latency.
* **Reranking Limit:** Cross-encoder reranking **cannot recover relevant documents that the first-stage retriever failed to return**.
* **Certified Pruning (Block-Max WAND & Hybrid Bounds):** Block-Max WAND uses per-block maximum term scores to skip posting lists while guaranteeing **exact top-$k$**. For **sparse + dense hybrid retrieval** ($s(q, d) = \alpha s_{\text{sparse}} + (1-\alpha) s_{\text{dense}}$), certified pruning requires tight upper bounds on the dense score within each block/cluster; if dense embeddings are unclustered relative to sparse blocks, the upper bound is loose and pruning fails to skip work.

#### 4.9.1 Provable Error-Bound Vector Quantization (RaBitQ & Multi-Bit Extended RaBitQ) `[New Finding]`
* **What runs / what is wasted:** PQ and scalar quantization suffer from unbounded, distribution-dependent inner-product errors, forcing ANN engines to fetch oversized candidate sets from SSD/DRAM for full-precision re-ranking ($B$).
* **Algorithmic/system mechanism:** **RaBitQ** (SIGMOD 2024) normalizes vectors, applies a Johnson–Lindenstrauss random orthogonal rotation, and quantizes against a structured codebook with a **provable, unbiased inner-product error bound** evaluated via SIMD FastScan. Its **multi-bit extension** achieves the asymptotically optimal Alon–Klartag space–error bound with incremental MSB-first distance refinement, sustaining $>95\%$ and $>99\%$ recall at $\sim 6.4\times$ and $\sim 4.5\times$ compression *without* touching raw vectors.
* **Exact vs. Approximate:** **Approximate** (with provable high-probability error bounds).
* **Strong baseline:** IVF-PQ/OPQ with SIMD FastScan and HNSW + SQ8/PQ.
* **Primary failure modes:** Random rotation adds fixed $O(d^2)$ (or $O(d \log d)$ structured) query preprocessing cost that hurts tiny-corpus latency; anisotropic clusters with extreme norm variance still require per-vector norm/residual metadata.
* **Sources:** [RaBitQ (arXiv:2405.12497)](https://arxiv.org/abs/2405.12497); [Extended RaBitQ (arXiv:2409.09913)](https://arxiv.org/abs/2409.09913); [arXiv:2604.19528](https://arxiv.org/abs/2604.19528).

#### 4.9.2 Nested Adaptive Embeddings + Binary Rescoring (Matryoshka Representation Learning) `[New Finding]`
* **What runs / what is wasted:** Fixed high-dimensional FP32 embeddings ($d = 1024\text{--}3072$) waste $4\times\text{--}32\times$ RAM and bandwidth ($B$) during first-stage ANN graph traversal.
* **Algorithmic/system mechanism:** **MRL** trains across $O(\log d)$ nested prefix dimensions simultaneously, letting serving engines run coarse shortlist retrieval on truncated prefixes (and/or 1-bit binary Hamming distance) followed by full-dimensional rescoring (matching $d=2048$ ImageNet-1K accuracy at $\sim 14\times$ faster HNSW retrieval).
* **Exact vs. Approximate:** **Approximate** (requires MRL-trained encoders).
* **Strong baseline:** Post-hoc PCA/SVD reduction or full-dimensional HNSW + PQ.
* **Primary failure modes:** First-stage recall ceiling—documents missed by the coarse prefix/binary shortlist cannot be recovered by rescoring; binary quantization degrades on uncentered/anisotropic embeddings.
* **Sources:** [Matryoshka Representation Learning (arXiv:2205.13147)](https://arxiv.org/abs/2205.13147).

#### 4.9.3 Clustered-Summary Inverted Indexes for Learned Sparse Retrieval (Seismic) `[New Finding]`
* **What runs / what is wasted:** Learned Sparse Retrieval (SPLADE) violates BM25/Zipfian term-weight distributions, loosening Block-Max WAND upper bounds and forcing massive posting scans.
* **Algorithmic/system mechanism:** **Seismic** (SIGIR 2024) statically prunes inverted lists, partitions them into geometrically coherent clusters, and stores compact $\alpha$-mass block summaries (or medoid IDs in its 2026 compressed variant) to skip whole blocks dynamically before forward-index scoring—outperforming NeurIPS BigANN sparse graph winners (PyAnn, GrassRMA) by up to $21\times$ on MS MARCO SPLADE, with 2026 medoid/JumpDot variants cutting RAM by $3\times\text{--}3.9\times$.
* **Exact vs. Approximate:** **Approximate** (static pruning + `heap_factor` relaxation; not certified exact top-$k$).
* **Strong baseline:** Block-Max WAND (PISA/Lucene) and sparse HNSW graphs (PyAnn, GrassRMA).
* **Primary failure modes:** Dual inverted + forward index RAM overhead; static pruning harms tail recall on rare vocabulary terms; poor dynamic-insert mutability.
* **Sources:** [Seismic (arXiv:2404.18812)](https://arxiv.org/abs/2404.18812); [Compressed Seismic / JumpDot (arXiv:2610.12300)](https://arxiv.org/abs/2610.12300).

#### 4.9.4 Multi-Vector Late-Interaction Indexing & Fixed-Dimensional Reduction (PLAID & MUVERA) `[New Finding]`
* **What runs / what is wasted:** Multi-vector models (ColBERTv2) compute token-level MaxSim (Chamfer) similarity across $100+$ vectors per passage, exploding index footprint ($B$) and random I/O.
* **Algorithmic/system mechanism:** **PLAID** maps centroids to unique passage IDs (cutting MS MARCO v2 inverted list from $71\text{ GB}$ to $27\text{ GB}$) and performs multi-stage centroid interaction/pruning before decompressing residuals only for final candidates. **MUVERA** (NeurIPS 2024; proof revised 2026) projects variable-length multi-vector sets into single **Fixed Dimensional Encodings (FDEs)** whose inner product approximates Chamfer similarity, letting standard single-vector MIPS/ANN indexes retrieve candidates before exact multi-vector rescoring.
* **Exact vs. Approximate:** **Approximate** (prior to final exact rescoring).
* **Strong baseline:** Brute-force/IVF ColBERTv2 or single-vector dense retrieval + cross-encoder reranker.
* **Primary failure modes:** PLAID still carries significant residual-code RAM/SSD footprint; MUVERA's FDE dimension scales steeply with tight tolerance $\epsilon$ ($d_{\text{FDE}} = O(m/(\epsilon\delta))^{O(1/\epsilon^2)}$ per the June 2026 correction), forcing larger rerank budgets on long documents.
* **Sources:** [PLAID (arXiv:2205.09707)](https://arxiv.org/abs/2205.09707); [MUVERA (arXiv:2405.19504)](https://arxiv.org/abs/2405.19504).

### 4.10 Diffusion, Vision/Video, Audio, and Scientific ML `[Prior Audit]` `[New Finding]`
* **Diffusion:** High-order ODE solvers (**DPM-Solver++**) and **progressive/consistency distillation** reduce the Number of Function Evaluations (NFE) from 50–1000 down to 4–20 (note: Classifier-Free Guidance doubles actual NFE per step). **TeaCache** reuses intermediate transformer features across adjacent timesteps when input deltas are small. *Failure modes:* complex compositional prompts, fine text rendering, and temporal flickering in video.
* **Vision/Video (ToMe):** Token Merging (ToMe) merges redundant visual patches early in ViTs. *Failure modes:* OCR, tiny objects, and fleeting single-frame events in video.
* **Scientific ML (FNO):** Fourier Neural Operators exploit the spectral basis via FFT ($O(N \log N)$) for PDEs. *Failure modes:* irregular/non-periodic geometries, sharp localized shocks/discontinuities, and failing to beat strong classical numerical solvers (e.g., GPU-accelerated AMG/multigrid or spectral element methods) at matched accuracy. **`[New Finding]` Hybrid Neural-Preconditioned Krylov Solvers** (using FNO as a coarse-grid preconditioner for GMRES/CG) preserve exact PDE convergence guarantees while accelerating classical solvers.

#### 4.10.1 Quantized + Online-Filtered Sparse Attention for Video & Diffusion (SageAttention2 & SpargeAttn) `[New Finding]`
* **What runs / what is wasted:** Video DiTs process $45\text{K}\text{--}128\text{K}$ spatiotemporal tokens per denoising step, wasting FLOPs and HBM/SRAM traffic on near-zero attention blocks and unquantized $QK^\top$ accumulations.
* **Algorithmic/system mechanism:** **SageAttention2** pairs channel-wise outlier smoothing with per-thread INT4 $QK^\top$ and FP8 $PV$ inside a FlashAttention-style tiled kernel. **SpargeAttn** adds a training-free two-stage online filter (compressed block cosine-similarity + `TopCdf` masking to skip $Q_i K_j^\top$ tiles, and online softmax-aware skipping of $\tilde{P}_{ij} V_j$ tiles)—cutting Mochi video generation on L40 from $1897\text{ s}$ to $1037\text{ s}$ ($1.83\times$ end-to-end; $2.5\times\text{--}5\times$ kernel speedup).
* **Exact vs. Approximate:** **Approximate**.
* **Strong baseline:** FlashAttention-2/3 (dense exact), MInference, FlexPrefill.
* **Primary failure modes:** Aggressive `TopCdf` thresholds degrade cross-frame object tracking, small text, and fine textures; filtering overhead erodes gains on short sequences ($N < 4\text{K}$).
* **Sources:** [SageAttention2 (arXiv:2411.10958)](https://arxiv.org/abs/2411.10958); [SpargeAttn (arXiv:2502.18137)](https://arxiv.org/abs/2502.18137).

#### 4.10.2 Hardware-Aligned Spatiotemporal Sparse Attention (Sliding Tile Attention & Radial Attention) `[New Finding]`
* **What runs / what is wasted:** Arbitrary 3D sliding windows misalign with 2D GPU FlashAttention tiles (wasting masked compute inside partial blocks), while dense attention wastes $O(N^2)$ FLOPs on distant frames.
* **Algorithmic/system mechanism:** **Sliding Tile Attention (STA)** aligns 3D windows to hardware tile boundaries so every tile is $100\%$ dense or $100\%$ skipped ($58.79\%$ MFU on Hopper; cutting HunyuanVideo latency from $945\text{ s}$ to $685\text{ s}$ training-free and $268\text{ s}$ / $3.53\times$ fine-tuned at $0.09\%$ VBench drop). **Radial Attention** applies a static block-sparse mask whose spatial window shrinks exponentially with frame distance $|i-j|$, achieving $O(n \log n)$ scaling in video length ($1.9\times$ training-free on 117-frame 768p HunyuanVideo; up to $3.7\times$ inference / $4.4\times$ training speedup at $4\times$ length with LoRA).
* **Exact vs. Approximate:** **Approximate**.
* **Strong baseline:** FlashAttention-3 dense attention and TeaCache (orthogonal/composable across timesteps).
* **Primary failure modes:** Hard scene cuts, rapid global pans, and long-range character re-entry break local/decaying spatiotemporal priors; Radial Attention stays quadratic in spatial resolution.
* **Sources:** [Sliding Tile Attention (arXiv:2502.04507)](https://arxiv.org/abs/2502.04507); [Radial Attention (arXiv:2506.19852)](https://arxiv.org/abs/2506.19852).

#### 4.10.3 VLM Visual Token Pruning & Naive Dynamic Resolution (FastV, VisionZip, SIEVE, Qwen2-VL) `[New Finding]`
* **What runs / what is wasted:** High-res images and video inflate VLM prompts to $64\%\text{--}95\%$ visual tokens, dominating prefill FLOPs and KV cache; fixed-grid tiling (AnyRes) pads non-square images into redundant crops.
* **Algorithmic/system mechanism:** **Naive Dynamic Resolution** (Qwen2-VL) uses variable-resolution ViT tokenization with Multimodal RoPE (M-RoPE) proportional to pixel area. Post-encoding, **FastV** prunes $50\%$ of visual tokens after shallow LLM layer $K=2$ ($45\%$ FLOPs cut); **VisionZip** prunes/merges tokens *before* the LLM via encoder attention dominance (up to $8\times$ prefill speedup at $95\%$ retained score on LLaVA-NeXT-7B); **SIEVE** (2026) retains $11.1\%$ of visual tokens by measuring cross-modal residual energy ($97.5\%$ accuracy, $3.62\times$ prefill speedup, $6.02\times$ KV reduction).
* **Exact vs. Approximate:** **Approximate** (Naive Dynamic Resolution is **architectural**).
* **Strong baseline:** Full-token FlashAttention VLM prefill and ToMe.
* **Primary failure modes:** Dense OCR, tiny-object counting, chart extraction, and multi-turn VQA referencing details pruned in Turn 1; FastV conflicts with fused FlashAttention unless a dedicated attention-score extraction pass is run at layer $K$.
* **Sources:** [FastV (arXiv:2403.06764)](https://arxiv.org/abs/2403.06764); [VisionZip (arXiv:2412.04467)](https://arxiv.org/abs/2412.04467); [SIEVE (arXiv:2608.10489)](https://arxiv.org/abs/2608.10489); [Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191).

#### 4.10.4 Low-Frame-Rate Semantic-Acoustic Audio Codecs (Mimi 12.5 Hz) `[New Finding]`
* **What runs / what is wasted:** Standard neural audio codecs (EnCodec, DAC) tokenize at $50\text{--}86\text{ Hz}$ across multiple RVQ streams, inflating speech-LLM sequence lengths ($N$) and decode steps ($E$).
* **Algorithmic/system mechanism:** **Mimi** (Kyutai Moshi) uses strided causal convolutions to compress 24 kHz audio to **$12.5\text{ Hz}$** ($80\text{ ms}$ frame stride) while distilling semantic features into the first RVQ level, cutting autoregressive sequence length by $\ge 4\times$ while preserving streaming causality.
* **Exact vs. Approximate:** **Approximate / Architectural**.
* **Strong baseline:** EnCodec / DAC ($50\text{--}86\text{ Hz}$) or continuous mel-spectrogram adapters.
* **Primary failure modes:** Acoustic fidelity degrades below $1\text{ kbps}$ on non-speech audio, overlapping multi-speaker music/noise, and rapid phonetic transients; $80\text{ ms}$ frame stride sets a hard lower bound on codec latency.
* **Sources:** [Moshi / Mimi (arXiv:2410.00037)](https://arxiv.org/abs/2410.00037); [Low-Frame-Rate Speech Codecs (arXiv:2505.13000)](https://arxiv.org/abs/2505.13000).

### 4.11 Post-Training, RLHF & RLVR Efficiency `[New Finding]`
* **Critic-Free RLVR (GRPO):** Standard PPO maintains a Value (Critic) network matching Policy size, doubling HBM and burning backward FLOPs on sparse outcome rewards. **GRPO** drops the critic by sampling $G$ rollouts per prompt and computing group-relative normalized advantages (paired with rule-based verifiable rewards in DeepSeek-R1). *Exactness:* Changes RL objective/variance estimator. *Failure modes:* Shifts bottleneck to long-tail 32K–64K autoregressive rollouts; zero-advantage collapse when all $G$ rollouts share identical binary rewards; response-length bias if unnormalized. ([DeepSeekMath, arXiv:2402.03300](https://arxiv.org/abs/2402.03300); [DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/html/2501.12948v2))
* **Colocated vs. Disaggregated RL Rollout Engines (veRL/HybridFlow, StreamRL, SeamlessFlow):** Naive RL pipelines waste up to $36.4\%$ of step time resharding actor weights between training and vLLM/SGLang rollout engines plus idle bubbles waiting on long-tail CoTs. **HybridFlow/veRL** time-multiplexes training and rollout on the same GPUs via zero-redundancy in-place resharding ($1.53\times\text{--}20.57\times$ over earlier RLHF baselines; on-policy exact). **StreamRL** and **SeamlessFlow** decouple rollout/training into continuous streaming pools with partial rollouts ($1.55\times\text{--}2.0\times$ over veRL on long-CoT/64K agentic RL; introduces bounded off-policy staleness). *Failure modes:* Colocated engines cannot exploit heterogeneous GPU pools; disaggregated engines bubble when rollout/train wall-time ratios drift or diverge if staleness is unbounded. ([HybridFlow, arXiv:2409.19256](https://arxiv.org/abs/2409.19256); [StreamRL, arXiv:2504.15930](https://arxiv.org/html/2504.15930v1); [SeamlessFlow, arXiv:2508.11553](https://arxiv.org/html/2508.11553v1))
* **PEFT & Fused Adapter Kernels (LoRA/DoRA/QLoRA/LoRAFusion/AQLoRA):** **QLoRA** saves VRAM but slows training to $0.7\times\text{--}0.8\times$ FP16 LoRA due to repeated NF4 weight dequantization; **DoRA** adds per-column norm overhead; eager LoRA launches separate memory-bound kernels per adapter op. **LoRAFusion** fuses memory-bound adapter ops and shared-input projections in Triton ($1.27\times$ avg / $1.39\times$ peak on H100; exact when `lora_dropout=0`). **AQLoRA** runs a 5–37s data-free pass to keep top-$K$ NF4-sensitive layers in FP16. *Failure modes:* Low-rank adapters underperform full SFT on heavy knowledge injection; QLoRA dequant tax negates memory wins when FP16 LoRA already fits. ([LoRAFusion, arXiv:2510.00206](https://arxiv.org/html/2510.00206v1); [AQLoRA, arXiv:2608.23816](https://arxiv.org/html/2608.23816v2); [DoRA, arXiv:2402.09353](https://arxiv.org/abs/2402.09353))

### 4.12 Checkpointing, Straggler Mitigation & Fast Elastic Fault Recovery `[New Finding]`
* **Asynchronous Tiered & In-Memory Checkpointing (ByteCheckpoint, Gemini):** At $10\text{K}+$ GPU scale, daily hardware faults make synchronous multi-TB checkpoint flushes prohibitive. **Gemini** replicates checkpoints in peer host/GPU RAM for near-instant recovery; **ByteCheckpoint** decouples D2H snapshots from async storage writes with online automatic resharding across arbitrary TP/PP/DP/ZeRO topologies (cutting save stalls up to $529\times$ and load cost up to $3.51\times$; bit-exact). *Failure modes:* Naive high-frequency async checkpointing triggers severe PCIe/host-RAM backpressure (up to $+656.7\%$ latency overhead in 2026 benchmarks when save cadence exceeds disk drain); in-memory replication cannot survive correlated rack/power failures alone. ([ByteCheckpoint, arXiv:2407.20143](https://arxiv.org/html/2407.20143v1); [FailBench, arXiv:2610.07688](https://arxiv.org/html/2610.07688v1))
* **Fast Elastic Recovery & Dynamic Communicator Rebinding (MegaScale, TorchFT, ElasWave, AccelPact):** Standard NCCL aborts the entire communicator on a single worker crash, forcing multi-minute cold restarts. **MegaScale** pairs automated straggler diagnosis with elastic recovery; **TorchFT** isolates DP-replica faults (approximate if global batch/data order shifts); **ElasWave** resizes microbatches across surviving ranks to keep global batch exact ($1.60\times$ throughput over TorchFT, $<1\text{ s}$ comm recovery); **AccelPact** rebuilds NCCL communicators and rebinds FSDP's internal process groups in-situ while preserving `torch.compile` graphs for zero-I/O recovery at committed optimizer boundaries. *Failure modes:* Mid-step crashes still require checkpoint replay; microbatch resizing fails without HBM headroom; silent data corruption (SDC) bypasses crash detectors. ([MegaScale, arXiv:2402.15627](https://arxiv.org/abs/2402.15627); [ElasWave, arXiv:2510.00606](https://arxiv.org/html/2510.00606v3); [AccelPact, arXiv:2609.18178](https://arxiv.org/html/2609.18178v2))

### 4.13 Agentic & Compound AI System Efficiency `[New Finding]`
* **Learned Model Routing & Cascading (RouteLLM, FrugalGPT):** Sending every sub-query to frontier models wastes $10\times\text{--}50\times$ cost. **RouteLLM** trains lightweight preference routers ($>2\times$ cost cut at matched quality); **FrugalGPT** runs sequential cascades escalating only when a verifier score falls below threshold ($80\%\text{--}98\%$ cost cut on HEADLINES). *Exactness:* Approximate. *Failure modes:* Cascades inflate tail latency on hard queries; confident hallucinations fool verifiers; router calibration drifts on OOD tool outputs or model updates. ([RouteLLM, arXiv:2406.18665](https://arxiv.org/abs/2406.18665); [FrugalGPT, arXiv:2305.05176](https://arxiv.org/abs/2305.05176))
* **Workflow-Aware Multi-Agent Scheduling (Parrot):** Opaque serving engines scatter multi-agent calls sharing large prefixes across GPUs, thrashing KV caches. **Parrot** exposes application dataflow via Semantic Variables to deduce the workflow DAG, co-locate shared prefixes, and prioritize critical-path Reduce calls ($2.38\times$ lower latency on chain summarization, up to $11.7\times$ over latency-centric baselines on multi-agent coding; exact). *Failure modes:* Dynamic unpredictable tool control-flow breaks static DAG deduction; aggressive prefix co-location hot-spots individual replicas. ([Parrot, arXiv:2405.19888](https://arxiv.org/abs/2405.19888))
* **Parallel Tool-DAG Compilation & Speculative Tool Execution (LLMCompiler, PASTE):** Serial ReAct loops are bound by tool I/O barriers ($S$). **LLMCompiler** streams a tool dependency DAG to execute independent tools concurrently (up to $3.7\times$ latency / $6.7\times$ cost savings over ReAct). **PASTE** (2026) exploits tool transition locality (e.g., `file_editor` $\to$ `pytest`) to speculatively run predicted read-only tools concurrently with LLM generation ($48.5\%$ lower task completion time, $1.8\times$ tool throughput). *Exactness:* Exact only for pure/idempotent tools (LLMCompiler trajectory is behaviorally approximate). *Failure modes:* Non-idempotent side effects cannot be rolled back; wasted API quota when speculation misses; invalid planner DAGs force replanning. ([LLMCompiler, arXiv:2312.04511](https://arxiv.org/abs/2312.04511); [PASTE, arXiv:2603.18897](https://arxiv.org/abs/2603.18897))
* **Context Compaction & Task-Agnostic Prompt Compression (LLMLingua-2):** Multi-turn tool logs bloat prompts quadratically. **LLMLingua-2** distills extractive token pruning onto a small bidirectional encoder ($1.6\times\text{--}2.9\times$ latency speedup at $2\times\text{--}5\times$ compression; approximate). *Failure modes:* **Prefix-cache invalidation**—mutating earlier turns invalidates the entire downstream KV prefix cache, often costing *more* TTFT than keeping the cached prefix unless amortized over many turns; extractive pruning silently drops negations, IDs, or stack-trace line numbers. ([LLMLingua-2, arXiv:2403.12968](https://arxiv.org/abs/2403.12968))

---

## 5. Arithmetic, Compilers, and Hardware–Software Co-Design

### 5.1 Winograd and Structured Linear Operators `[Prior Audit]`
* **Winograd Convolution ($F(2 \times 2, 3 \times 3)$):** Reduces multiplications from $36$ to $16$ ($2.25\times$ reduction) per $2 \times 2$ output tile at the cost of extra input/output transform additions.
* **Where It Wins & Fails:** Wins on FP32/FP16 $3 \times 3$ convolutions with stride 1 and large channel counts. Fails for larger tile sizes (e.g., $F(4 \times 4, 3 \times 3)$) in FP16/BF16 due to **exponentially growing condition numbers** of the Vandermonde transform matrices causing severe numerical error, and is largely obsolete for modern $1 \times 1$ / depthwise / attention-heavy models.
* **Structured Operators (Butterfly, Monarch, Block-Circulant/FFT):** These operators run in $O(N \log N)$ or $O(N^{3/2})$, but **must be trained from scratch** (or distilled). Arbitrary pretrained dense weight matrices do *not* admit an exact low-error fast factorization post-hoc.

### 5.2 T-MAC / LUT Arithmetic, Extreme Quantization, Megakernels & Modern Compiler Stacks `[Prior Audit]` `[New Finding]`
* **T-MAC (Lookup-Table Arithmetic):** For low-bit weights (1–4 bit) multiplied by high-precision activations, T-MAC precomputes small lookup tables of activation partial sums and uses weight bit-patterns as indices, replacing MACs with table lookups + additions.
* **Critical Distinction:** T-MAC lookup tables are **ephemeral, activation-dependent arithmetic caches**, completely distinct from **Engram's learned, persistent semantic memory tables**.
* **Fair Evaluation:** Must compare equal weight formats and charge for LUT construction, bit-packing, dequantization, and cache transfers.
* **Compiler Superoptimization (Mirage):** Mirage searches over algebraic + layout + schedule transformations at the kernel/threadblock/thread level, verifying mathematical equivalence via probabilistic/symbolic checking. Scoring must measure *actual HBM/SRAM traffic, live register/shared-memory footprint, numerical error, and wall-clock runtime*—not FLOPs.

#### 5.2.1 Extreme Quantization: 1.58-Bit Ternary, Rate-Distortion Trellis/Lattice Quantization & Learned Rotations `[New Finding]`
* **Native Ternary / 1.58-Bit Architectures (BitNet b1.58 2B4T):** Trains weights natively to $\{-1, 0, +1\}$ ($\log_2 3 \approx 1.58$ bits) with INT8 per-token activations and $\text{ReLU}^2$ FFNs, collapsing multiplications into signed adds / LUTs (`bitnet.cpp`). *Exactness:* Architectural QAT (must train from scratch). *Failure modes:* Commodity GPU Tensor Cores lack native ternary MACs, so bit-unpacking overhead loses to FP4/FP8 Tensor Cores in compute-bound batches; post-training conversion collapses. ([BitNet b1.58 2B4T, arXiv:2504.12285](https://arxiv.org/abs/2504.12285))
* **Shannon Rate-Distortion Wall & Sub-3-Bit Vector/Lattice/Trellis Quantization (AQLM, QuIP#, QTIP, CurveTQ, CPTC):** By Shannon's Gaussian rate-distortion bound ($D \ge 4^{-K}$), any scalar 4-bit quantizer (INT4/FP4/MXFP4) tops out at **$K_{\text{eff}} \le 3.36$ effective bits**, permanently wasting $>0.64$ bits/weight ($>2.4\times$ higher MSE). **AQLM** (multi-codebook VQ) and **QuIP#** (Hadamard + E8P lattice) recover shaping gain, while **Trellis-Coded Quantization** (**QTIP**, **CurveTQ**, **CPTC**) achieves ultra-high-dimensional quantization via offline Viterbi search and lookup-free register bitshift decoding ($\le 4$ GPU instructions/weight). **CurveTQ** (Oct 2026) folds the Hessian LDL diagonal into the Viterbi metric, eliminating runtime random orthogonal rotations across batches $1\text{--}128$. *Exactness:* Approximate. *Failure modes:* Small-model Pareto trap (at 2 bits, PTQ often loses to a smaller 3–4-bit model unless $\ge 30\text{B}\text{--}70\text{B}$); high offline calibration/Viterbi cost restricts TCQ to static weights (not dynamic KV/activations); dequantization starves Tensor Cores in compute-bound prefill. ([AQLM, arXiv:2401.06118](https://arxiv.org/abs/2401.06118); [QuIP#, arXiv:2402.04396](https://arxiv.org/abs/2402.04396); [QTIP, arXiv:2406.11235](https://arxiv.org/abs/2406.11235); [CurveTQ, arXiv:2610.09212](https://arxiv.org/abs/2610.09212); [CPTC, arXiv:2611.22019](https://arxiv.org/abs/2611.22019))
* **Outlier Migration & Learned Orthogonal Rotations (SmoothQuant, AWQ, SpinQuant):** **SmoothQuant (W8A8)** migrates activation outliers into weights via folded per-channel scaling ($1.56\times$ speedup); **AWQ (W4A16)** protects the $\sim 1\%$ salient weight channels via activation-magnitude scaling ($>3\times$ over FP16); **SpinQuant (W4A4KV4)** replaces QuaRot's random Hadamard matrices with Cayley-optimized learned orthogonal rotations ($R_1\dots R_4$), cutting the accuracy gap on Llama-3-8B by $45.1\%$ vs. QuaRot. *Exactness:* Invariant pre-quantization algebra; quantized output is approximate. *Failure modes:* Unfused online rotations ($R_3, R_4$) cause total generation collapse if deployed in inference engines lacking online hooks; calibration domain shift re-exposes unsmoothed outliers. ([SmoothQuant, arXiv:2211.10438](https://arxiv.org/abs/2211.10438); [AWQ, arXiv:2306.00978](https://arxiv.org/abs/2306.00978); [SpinQuant, arXiv:2405.16406](https://arxiv.org/abs/2405.16406))

#### 5.2.2 Persistent Megakernels (MPK) & Piecewise CUDA Graphs `[New Finding]`
* **Whole-Model Persistent Megakernels (Mirage Persistent Kernel / MPK):** Standard inference flushes activations to HBM and forces global grid barriers across hundreds of discrete kernels. **MPK** lowers an entire multi-GPU forward pass into an SM-level task graph compiled into **one persistent GPU megakernel** with an in-kernel decentralized scheduler overlapping compute and NVLink collectives—cutting end-to-end latency up to $1.7\times$ (exact up to FP reassociation). *Failure modes:* Severe register spills and SMEM contention from packing heterogeneous ops; rigid static-shape specialization breaks under dynamic ragged batching or LoRA switching. ([MPK, arXiv:2512.22219](https://arxiv.org/abs/2512.22219))
* **Piecewise CUDA Graphs:** Monolithic CUDA Graphs fail on mixed prefill/decode or dynamic attention grids. vLLM V1 / TensorRT-LLM split `torch.compile` FX graphs at dynamic attention boundaries, capturing static linear/norm segments as **Piecewise CUDA Graphs** while running variable attention eagerly (bit-exact). *Failure modes:* Bucket padding waste (e.g., padding 4,160 to 5,120 tokens wastes $18.7\%$ compute), per-bucket VRAM pool bloat, and slow cold-start capture hurting serverless autoscaling. ([vLLM torch.compile Blog, Aug 2025](https://vllm.ai/blog/2025-08-20-torch-compile))

#### 5.2.3 Modern Tile-Centric Kernel DSLs & Cluster-Level Hardware Primitives `[New Finding]`
* **Tile-Centric DSLs (TileLang, ThunderKittens/HIPKittens, CUTLASS 4.x CuTe DSL):** High-level compilers (`torch.compile`/Inductor, vanilla Triton) often leave $15\%\text{--}40\%$ performance on the table on complex fused ops (MLA, dequant GEMM). **TileLang** decouples dataflow tile ops from layout/pipeline scheduling; **ThunderKittens/HIPKittens** standardize warp-level $16\times 16$ tiles with bank-conflict-free SMEM layouts; **CUTLASS 4.x CuTe DSL** exposes Blackwell `tcgen05` 5th-gen Tensor Cores, dedicated **Tensor Memory (TMEM)** accumulators, and 2-CTA cooperative MMAs in Python (exact). *Failure modes:* Rapid microarchitecture churn (Hopper WGMMA/SMEM $\to$ Blackwell TMEM/2-CTA $\to$ AMD CDNA/RDNA) breaks portability; brittle auto-tuning on dynamic shapes. ([TileLang, arXiv:2504.17577](https://arxiv.org/html/2504.17577v2); [ThunderKittens, arXiv:2410.20399](https://arxiv.org/html/2410.20399v1); [HIPKittens, MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/file/bc75fa9843a7905bbed9d83895a88f7f-Paper-Conference.pdf); [CUTLASS 4.x Docs](https://docs.nvidia.com/cutlass/latest/overview.html))
* **Distributed Shared Memory (DSM) & Thread Block Clusters:** Co-scheduling CTAs within a GPC enables direct SM-to-SM SMEM reads (bypassing L2) and TMA multicast (exact). *Failure modes:* **Floorsweeping occupancy loss**—2026 microbenchmarks show $>2$-CTA clusters frequently *degrade* wall-clock latency because chip-specific floorsweeping disables asymmetric TPCs across GPCs, stranding SMs that cannot form full clusters. ([TMA Characterization, arXiv:2610.34907](https://arxiv.org/html/2610.34907v1); [DSM Cluster Scaling, arXiv:2610.37466](https://arxiv.org/html/2610.37466))

### 5.3 NPUs, Dataflows, Open vs. Closed Silicon & Alternative Architectures `[Prior Audit]` `[New Finding]`
NPUs are not a monolithic architecture. Key architectural axes include:
* **Dataflow:** Weight-Stationary (WS, e.g., TPU systolic arrays), Output-Stationary (OS), Input-Stationary (IS), or Row-Stationary (Eyeriss).
* **Memory & Interconnect:** On-chip SRAM banking (bank conflicts), DMA engines with double-buffering, multicast NoCs, and local vector/reduction units (for softmax/LayerNorm).
* **Batch-1 Decode vs. Prefill Utilization:** Large systolic arrays (e.g., $128 \times 128$) suffer catastrophic underutilization ($<1\%$) during batch-1 decode unless augmented with small reconfigurable sub-arrays, native gather/reduction/dequantization units, or 2:4 structured sparsity support.
* **Editable Hardware vs. Closed Tooling:**
  * *Editable RTL / Open Hardware:* **Gemmini** (UC Berkeley, BSD-3, RoCC systolic array generator in Chisel), **Google Coral NPU / Kelvin** (open-source RISC-V + vector/ML core), **NVIDIA NVDLA** (open-source Verilog, though older/less maintained for modern LLM ops).
  * *Closed Silicon / Software-Only Layers:* **Apple Core ML / ANE** (API/graph compiler only), **Qualcomm Hexagon** (Hexagon SDK / QNN compiler tooling), **Intel NPU** (Linux VPU driver + OpenVINO).
* **Simulation Limits (Timeloop / Accelergy):** Analytical energy/latency mappers like Timeloop/Accelergy are invaluable for early dataflow exploration, but they **do not model cycle-accurate NoC congestion, dynamic DRAM refresh/row-buffer misses, or host-driver launch jitter**.

#### 5.3.1 Energy, Thermal & Alternative Silicon Co-Design `[New Finding]`
* **SLO-Aware DVFS & Power-Capping (DynamoLLM & Kernel-Level DVFS):** Running GPUs at $700\text{ W}$ peak TDP during memory-bound decode wastes dynamic power ($P \propto CV^2f$) on idle SMs. **DynamoLLM** (HPCA'25) jointly tunes instance pools, TP degree, and GPU frequency under TTFT/TBT SLOs ($52\%$ energy / $38\%$ carbon reduction); **kernel-level DVFS** lowers SM clocks on memory-bound kernels while holding memory clocks high ($\sim 15\%$ energy cut at $0\%$ latency penalty; bitwise exact). *Failure modes:* Sharp latency knee under aggressive throttling ($36.9\%$ max energy cut incurs $84\%$ slowdown); driver frequency-switching latency; diminishing headroom when speculative decoding raises arithmetic intensity. ([DynamoLLM, HPCA '25](https://jovans2.github.io/files/DynamoLLM_HPCA2025.pdf); [Kernel-Level DVFS, arXiv:2601.08539](https://arxiv.org/html/2601.08539v1))
* **SRAM-Only & Wafer-Scale Silicon (Groq LPU, Cerebras WSE-3):** Keeping weights in on-die SRAM collapses the ridge point from $I^* \approx 412\text{--}626$ (H200/B200) to $6\text{--}9$, saturating compute at 1–2 users and delivering $\sim 400\text{--}3{,}000\text{ tok/s}$ on 70B–120B models (exact). *Failure modes:* **Capacity & CapEx-per-GB wall**—SRAM's extreme compute-to-memory ratio ($817\text{--}2{,}841\text{ TFLOPS/GB}$ vs. $7\text{--}12.5\text{ TFLOPS/GB}$ on H200/B200) forces chaining hundreds of chips for frontier models/long KV caches, losing cost-per-million-tokens to high-batch GPUs whenever ultra-low single-user latency is not mandatory. ([Economics of AI Decoding Chips, arXiv:2607.13068](https://arxiv.org/html/2607.13068))
* **Heterogeneous HBM-PIM (AttAcc, PAPI, TokenStack):** Embedding SIMD/FPU logic beside DRAM banks exploits $4\times\text{--}8\times$ internal bank bandwidth for memory-bound decode GEMV/attention while keeping compute-bound prefill on the GPU (exact digital arithmetic). *Failure modes:* Bank-level PIM logic consumes $\sim 50\%$ of DRAM die area (halving capacity); prefill (channel-interleaved) vs. PIM decode (column-major per-bank) layout mismatch forces costly reshuffling; thermal stacking limits. ([AttAcc!, ASPLOS '24](https://scale.snu.ac.kr/papers/2024-04-Conference-ASPLOS-AttAcc.pdf); [TokenStack, arXiv:2605.05639](https://arxiv.org/html/2605.05639v1); [PAPI, arXiv:2502.15470](https://arxiv.org/html/2502.15470v1))
* **Photonic & Analog Accelerators (Real Physical Limits):** Encoding weights/activations in optical phase/amplitude or analog conductance promises ultra-low core MAC energy (inherently approximate due to shot/thermal noise and mismatch). *Failure modes:* **DAC/ADC energy & area wall** scaling exponentially with Effective Number of Bits (ENOB) every time partial sums exit fixed-size arrays to digital SRAM; **non-reverting thermal/phase drift** requiring continuous closed-loop calibration; $\mu\text{m}$-scale optical waveguides capping weight density. ([Harnessing Photonics, arXiv:2604.10841](https://arxiv.org/html/2604.10841v1); [LightMat-HP, arXiv:2604.12278](https://arxiv.org/html/2604.12278v1))

### 5.4 Cross-Disciplinary Mathematical & CS Baselines `[New Finding]`
* **Randomized Numerical Linear Algebra (RandNLA) Sketching:** Computing exact $O(mn\min(m,n))$ SVDs or full Gram/Hessian matrices for low-rank compression, LoRA init, or GPTQ/GaLore wastes FLOPs and HBM passes. Classical **RandNLA** (Gaussian, SRHT $O(mn \log k)$, CountSketch) computes near-optimal rank-$k$ SVDs and leverage-score preconditioners in 1–2 streaming passes with $(1\pm\epsilon)$ subspace guarantees (exact when used as a Krylov preconditioner). *Failure modes:* Flat singular spectra in dense transformer weights require $q \ge 2$ power iterations; sparse/SRHT sketches underutilize Tensor Cores unless fused. ([Martinsson & Tropp, arXiv:2002.01387](https://arxiv.org/abs/2002.01387))
* **Streaming Heavy-Hitter & Frequency Sketches (Count-Min Sketch & CountSketch):** Tracking exact access frequencies for dynamic MoE hot-expert replication (EPLB), Engram hot-row prefetching, or KV-cache heavy-hitter selection naively requires $O(N)$/$O(|V|)$ hash tables and sorting. **Count-Min Sketch with Conservative Updates (CMS-CU)** and **CountSketch** track heavy hitters in $O(1)$ update time and sublinear $O(\frac{1}{\epsilon}\log\frac{1}{\delta})$ space with provable $\ell_1/\ell_2$ frequency bounds. *Exactness:* Approximate (one-sided overestimation in CMS; unbiased with variance bound in CountSketch). *Failure modes:* Hash collisions inflate estimates on flat (non-skewed / non-Zipfian) access distributions; sketches cannot enumerate keys without pairing with a small top-$k$ heap.

---

## 6. Deep-Dive Case Study: DeepSeek Engram Memory

### 6.1 Architecture & Exactness Audit `[Prior Audit]` `[Verified]`
* **Structure:** In the DeepSeek V4.1 Flash 1214 reference implementation ([HuggingFace Repo](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/inference); [Engram Paper, arXiv:2601.07372](https://arxiv.org/abs/2601.07372)), the model uses **2 Engram layers** with **8 hash heads per $n$-gram order** for $n \in \{2, 3, 4\}$, yielding:
  $$2 \text{ layers} \times 3 \text{ orders} \times 8 \text{ heads} = 48 \text{ row IDs per token position}$$
* **Pipeline Decomposition:**
  1. **ID Calculation:** Deterministic $n$-gram hashing + modulo table size (`% P`).
  2. **Row Fetch:** Gathering 48 learned embedding rows from HBM, Host DRAM, RDMA, or NVMe.
  3. **Gating / Fusion:** Combining fetched embeddings with hidden states via learned gating.
* **Exact vs. Approximate Optimization:**
  * *Exact:* Constant-divisor reciprocal multiplication (Barrett/Lemire reduction) instead of integer `%`, kernel dispatch fusion, prefetch scheduling, within-batch row deduplication, and coalesced gathers—all keeping row IDs, order, and values **bit-identical**.
  * *Approximate (Separate Experiment):* Quantizing Engram rows, changing hash collisions, or dropping low-gate rows.

### 6.2 TensorRT-LLM Dispatch Fusion & NVMe Offload `[Prior Audit]` `[Correction]`
* **TensorRT-LLM Draft PR (`#20609` / Issue `#20604`):** A collaborator reported replacing **~150 eager kernel launches** with **3 fused launches + 1 H2D copy**, preserving bit-identical hash outputs and reducing decode step time from **$10.51\text{ ms} \to 9.73\text{ ms}$ ($7.4\%$ speedup)** on a **Vera Rubin TP4/EP4, batch-1, 32K-context speculative decoding** setup ([Issue #20604](https://github.com/NVIDIA/TensorRT-LLM/issues/20604); [PR #20609](https://github.com/NVIDIA/TensorRT-LLM/pull/20609)).
* **Audit Caveat:** This is a specific systems-overhead win (eliminating CPU launch latency $S$) under a specific hardware/batch-1 regime. It is *not* a universal $7.4\%$ speedup across large batches or other frameworks.
* **NVMe Offload Preprint (`arXiv:2611.13413`):** Exploits the fact that the two Engram layers sit at different depths in the transformer, giving them **different prefetch deadlines** (the deeper layer has more preceding transformer compute to hide PCIe/NVMe read latency). *Hardware assumption:* Requires sufficient PCIe Gen5/Gen6 lanes and direct-to-GPU (GPUDirect Storage) bandwidth; fails if batch size grows so large that random 4KB NVMe IOPS saturate.

### 6.3 Proposed Weights-Free CPU Trace Experiment `[Prior Audit]` `[Proposed — Not Run]`
To isolate Engram's memory-locality and dispatch properties without needing full model weights:
* **Workload:** Public prose (e.g., WikiText-103) and code (e.g., The Stack subset), comparing **repeated-turn dialogue** (high $n$-gram locality) vs. **shuffled token controls** (worst-case random access).
* **Setup:** Match exact row width, 48 IDs/token, and fixed L3/DRAM cache budget. Time **ID calculation**, **deduplication/coalescing**, and **row fetch** separately.
* **Parity Gates:** Test sequence boundaries, masked tokens, split-prefill chunks, and speculative-decoding rollback/rewind to guarantee bit-identical IDs.
* **Constraint:** Do *not* extrapolate end-to-end GPU model latency from a CPU trace alone.

---

## 7. Compact Scannable Audit Table

| Area / Technique | Tag | What Is Wasted | Exact? | Strong Baseline | Primary Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AlphaEvolve (48-mul $4\times 4$)** | Prior / Corr. | Algebraic scalar muls | Exact (ring) | Strassen / cuBLAS | High constants, numerical instability |
| **FlashAttention-3/4** | Prior / New | $O(N^2)$ HBM R/W + SFU stall | Exact (FP tol.) | FlashAttention-2 | Still $O(N^2)$ FLOPs at long $N$ |
| **MLA / GQA / Paged KV** | Prior / New | HBM KV capacity & BW | MLA/GQA: Arch. | vLLM / SGLang | Disaggregation fails on slow interconnects |
| **KV Eviction / Quest / KIVI / CLA** | New Finding | Linear-$N$ KV HBM BW & capacity | Approx. (CLA: Arch.) | FP8 PagedAttention / MLA | NIAH recall collapse; Quest keeps full capacity; LUT ALU tax |
| **EAGLE-3 / Lookahead / BD3-LM** | New Finding | Serial AR decode steps ($E$) | Exact (EAGLE/Lookahead) | Vanilla SpecDec / SGLang | Compute saturation at large batch; joint-token incoherence (BD3) |
| **2:4 Sparsity / Deja Vu / MoD / LayerSkip** | New Finding | Dense FFN/layer compute on easy tokens | LayerSkip-spec: Exact | Dense W4A16 / Native MoE | Batch-size union collapse; MoD KV holes; 2:4+INT4 accuracy drop |
| **s1 Budget Forcing / Coconut** | New Finding | Overthinking / discrete CoT tokens | Approx. / Arch. | Standard CoT + BoN | Context plateau / second-guessing (s1); opaque latent training |
| **Sorting-Free Top-$p$** | Prior | $O(V \log V)$ logit sort | Exact | FlashInfer | Negligible win if $V$ is small |
| **Fused Cross-Entropy** | Prior | $[B \times L \times V]$ HBM logits | Exact | Liger-Kernel / CCE | Minimal win if $V$ is small |
| **Muon / SOAP / Schedule-Free** | New Finding | Slow diagonal-step convergence | Approx. (traj.) | Tuned ZeRO AdamW | Extra TP/DP gather (Muon); HBM eigenbasis (SOAP); large-batch cliff |
| **DualPipe / ZB-V / Ring-Ulysses / Flux** | New Finding | PP bubbles, long-ctx HBM, TP comms | Exact (FP tol.) | 1F1B / Megatron-LM | $2\times$ weight HBM (DualPipe); $CP \le H_{\text{kv}}$ (Ulysses); arch churn |
| **DiLoCo / DeMo / PowerSGD** | New Finding | Step-wise global All-Reduce BW | Approx. (traj.) | Sync AdamW-DDP | Outer-LR/cadence tuning; DeMo unproven at $>100\text{B}$ |
| **GRPO / StreamRL / Fused LoRA** | New Finding | Critic HBM, rollout bubbles, NF4 dequant | veRL/LoRAFusion: Exact | PPO / veRL / FP16 LoRA | Long-tail CoT stragglers; off-policy drift; QLoRA $0.7\text{--}0.8\times$ slowdown |
| **ByteCheckpoint / AccelPact** | New Finding | Sync I/O stalls & NCCL cold restarts | Exact (state) | Sync DCP / TorchFT | Host-RAM/disk backpressure on excessive async save cadence |
| **DeepEP / EPLB (MoE)** | Prior | All-to-All & hot experts | Exact (EPLB) | DeepEP | Replication increases HBM footprint |
| **Block-Max WAND Hybrid** | Prior | Scoring low-rank docs | Exact top-$k$ | Lucene / Pisa | Loose dense bounds kill pruning |
| **RaBitQ / MRL / Seismic / PLAID-MUVERA** | New Finding | Oversampled rerank, RAM, sparse/multi-vec I/O | Approx. (RaBitQ: bounded) | IVF-PQ / HNSW / WAND | First-stage recall ceiling; high FDE dim at tight $\epsilon$ |
| **SageAttn2 / STA / Radial / SIEVE / Mimi** | New Finding | 3D video attn, padded VLM/audio tokens | Approx. (Mimi: Arch.) | FA-3 / TeaCache / ToMe | Scene cuts & OCR loss; low-bitrate non-speech degradation |
| **RouteLLM / Parrot / PASTE / LLMLingua-2** | New Finding | Over-provisioned models, serial tool I/O, KV thrash | Parrot/read-only PASTE: Exact | Frontier ReAct / vLLM APC | Cascade tail latency; non-idempotent side effects; KV-cache invalidation |
| **Winograd $F(2\times 2, 3\times 3)$** | Prior | $3\times 3$ conv muls | Exact (real) | cuDNN | FP16/BF16 numerical instability |
| **T-MAC (LUT Arithmetic)** | Prior | Low-bit dequant + MACs | Exact (quant) | llama.cpp / BitNet | LUT build overhead at large batch |
| **BitNet 1.58 / QTIP-CurveTQ / SpinQuant** | New Finding | Scalar rate-distortion gap & outlier clamping | Approx. (BitNet: QAT) | AWQ / QuaRot / MXFP4 | No native GPU ternary MAC; unfused $R_3/R_4$ collapse; Viterbi offline cost |
| **MPK / Piecewise CUDA Graphs** | New Finding | Host launch ($S$) & cross-kernel HBM R/W | Exact | vLLM / TRT-LLM eager | Register spills (MPK); bucket padding & VRAM bloat (Graphs) |
| **TileLang / CuTe DSL & DSM** | New Finding | Manual PTX scheduling & L2 tile reloads | Exact | cuBLAS / FA-3 / Triton | GPC floorsweeping hurts $>2$-CTA clusters; arch churn |
| **Mooncake / CXL / KTransformers** | New Finding | Idle host DRAM/CPU & PCIe/RDMA hops | Exact (KV/KT) | GPU-only vLLM / llama.cpp | Slow link > recompute; CXL coherence gaps; large-batch CPU wall |
| **DVFS / SRAM Silicon / HBM-PIM / Photonics** | New Finding | Idle TDP, HBM pin BW, CMOS MAC energy | Exact (digital) / Approx. (analog) | Batched H200/B200 FP8/FP4 | Latency knee; $/GB SRAM wall; PIM 50% area tax; DAC/ADC ENOB wall |
| **Engram Dispatch Fusion** | Prior / Corr. | ~150 eager launches | Bit-identical | TRT-LLM PR #20609 | Smaller % win at large batch sizes |
| **MXFP4 + Hadamard (QuaRot)** | New Finding | FP16 weight/act BW | Approx. | FP8 / AWQ | Outlier-heavy layers / extreme tasks |
| **Hybrid FNO + Multigrid** | New Finding | Slow PDE convergence | Exact (solver) | Pure FNO / AMG | Overhead on tiny grids |

---

## 8. Ranked Research & Engineering Bets

### 1. Best Cheap CPU Project: Weights-Free Engram Locality, Coalescing & Reciprocal-Hash Benchmark
* **Hypothesis:** Combining constant-divisor reciprocal reduction (replacing `%`), SIMD-vectorized $n$-gram hashing, and cross-head/within-batch row deduplication reduces Engram CPU/DRAM fetch latency by $>35\%$ on multi-turn prose/code workloads while remaining bit-identical.
* **Strong Baseline:** Naive C++/Python `%` hashing + uncoalesced `memcpy` gathers.
* **Dataset / Trace:** 100K-token traces from WikiText-103, GitHub code, and ShareGPT multi-turn dialogues vs. uniform-random shuffled control.
* **Test Matrix:** Table sizes $10^6\text{--}10^8$, row widths $64\text{--}512$ B, batch sizes $1, 8, 32$, cold vs. warm L3 cache.
* **Metrics:** Latency ($\mu\text{s}$/token) split by ID calc, dedup, and fetch; L3/DRAM cache miss rate (`perf stat`).
* **Correctness Gate:** $100\%$ bit-identical row IDs and gathered outputs across split-prefill and speculative-rollback edge cases.
* **Falsifying Result:** Deduplication hash-table overhead exceeds DRAM fetch savings at batch sizes $\le 8$.
* **Compute Required:** Single modern x86/ARM laptop or desktop CPU (< 2 hours).
* **Next Step:** Implement the standalone C++20 trace harness with `perf` counters and parity unit tests.

### 2. Best Practical GPU Project: Fused Sorting-Free Top-$p$ + Grammar-Mask Sampling Kernel
* **Hypothesis:** Fusing XGrammar's bitmask application directly into FlashInfer's sorting-free pivot-based top-$p$ sampling kernel eliminates an extra HBM pass over the $128\text{K}\text{--}256\text{K}$ logit vector, cutting constrained-decoding sampling latency by $>40\%$ at batch sizes $1\text{--}64$.
* **Strong Baseline:** Separate XGrammar mask kernel + FlashInfer top-$p$ kernel (or PyTorch `sort` + `cumsum`).
* **Dataset / Trace:** Real logit distributions from Llama-3-8B / Qwen-2.5 on JSON-schema extraction prompts.
* **Test Matrix:** Vocab sizes $32\text{K}, 128\text{K}, 256\text{K}$; $p \in \{0.5, 0.9, 0.99\}$; mask sparsity $1\%\text{--}99\%$.
* **Metrics:** Kernel wall-clock time ($\mu\text{s}$), HBM bytes read/written (Nsight Compute), exact distribution match (KS-test / TVD $= 0$).
* **Correctness Gate:** Exact match of filtered probability mass and token support against FP64 reference.
* **Falsifying Result:** Warp divergence from sparse bitmasks degrades pivot selection below separate-kernel latency.
* **Compute Required:** 1× consumer or datacenter GPU (RTX 4090 / H100), ~1 week engineering.
* **Next Step:** Profile existing XGrammar + FlashInfer separate kernels with Nsight Compute to confirm HBM-boundness.

### 3. Best Open-NPU / FPGA / Simulation Project: Reconfigurable Sub-Array & Native Dequantization in Gemmini
* **Hypothesis:** Modifying Gemmini's systolic array to support dynamic partitioning into smaller sub-arrays paired with on-the-fly INT4-to-BF16/FP16 dequantization at the SRAM-to-array boundary increases batch-1 LLM decode utilization by $>3\times$ with $<10\%$ area overhead.
* **Strong Baseline:** Unmodified Gemmini $16 \times 16$ / $32 \times 32$ weight-stationary systolic array running FP16/INT8 GEMV.
* **Dataset / Trace:** Layer shapes from Llama-3-8B / Gemma-2-2B (prefill $T=512$ vs. decode $T=1$).
* **Test Matrix:** Array sizes $16 \times 16, 32 \times 32$; weight formats INT4 vs. FP16; Timeloop analytical sweep validated against Verilator RTL cycle counts.
* **Metrics:** Cycles/token, MAC utilization %, energy/token (Accelergy), and synthesis area overhead (OpenROAD/Yosys).
* **Correctness Gate:** Bit-exact numerical match against software quantized GEMV reference.
* **Falsifying Result:** Dequantization + sub-array muxing critical path drops clock frequency by $>20\%$, negating utilization gains.
* **Compute Required:** Standard Linux workstation (Verilator + Chipyard/Gemmini), 2–4 weeks.
* **Next Step:** Run Timeloop/Accelergy roofline sweep on Gemmini decode shapes before touching Chisel RTL.

### 4. Best Pure-Math Research Bet: Tight Certified Upper Bounds for Hybrid Sparse+Dense Top-$k$ Retrieval
* **Hypothesis:** Co-clustering document collections jointly by lexical posting blocks and quantized dense centroids yields a mathematically certified, tight upper bound on $s(q, d) = \alpha s_{\text{sparse}} + (1-\alpha) s_{\text{dense}}$ that enables Block-Max WAND to skip $>70\%$ of documents while guaranteeing $100\%$ exact top-$k$.
* **Strong Baseline:** Exhaustive hybrid scoring or unclustered Block-Max WAND with trivial dense bound ($\|q\|\|d\| \le 1$).
* **Dataset / Trace:** BEIR / MS MARCO with BM25/SPLADE + BGE/E5 dense embeddings.
* **Test Matrix:** $\alpha \in [0.1, 0.9]$, $k \in \{10, 100\}$, varying cluster granularities.
* **Metrics:** Fraction of documents skipped, exact top-$k$ recall (must be $1.000$), p95 query latency, index memory overhead.
* **Correctness Gate:** Formal proof of upper-bound validity + empirical $100\%$ exact rank/tie match on 10K queries.
* **Falsifying Result:** Lexical and dense geometries are too orthogonal for joint clustering, leaving upper bounds loose ($<20\%$ skip rate).
* **Compute Required:** Single CPU/GPU server, 2–4 weeks.
* **Next Step:** Measure empirical bound tightness of Cauchy–Schwarz / triangle-inequality bounds on MS MARCO clusters.

### 5. Best High-Risk / High-Upside Bet: Native MXFP4 Training with Online Hadamard Transforms & Stochastic Rounding
* **Hypothesis:** Training a 1B–7B transformer natively in OCP MXFP4 (weights, activations, and gradients) using fused online Walsh–Hadamard transforms ($O(d \log d)$) to suppress outliers and hardware-emulated stochastic rounding matches BF16 validation loss within $0.5\%$ at $\sim 2\times$ lower energy per token.
* **Strong Baseline:** Standard BF16 and FP8 (Transformer Engine) training runs on identical token budgets.
* **Dataset / Trace:** FineWeb-Edu (10B–50B tokens).
* **Test Matrix:** 350M $\to$ 1.5B parameter scaling; with vs. without Hadamard transforms; with vs. without stochastic rounding.
* **Metrics:** Validation loss vs. wall-clock time and Joules; downstream zero-shot accuracy (MMLU, GSM8K, HumanEval).
* **Correctness Gate:** No loss spikes or late-training divergence; downstream accuracy within $0.5\%$ of BF16.
* **Falsifying Result:** Gradient quantization noise in MXFP4 causes irreversible loss-floor degradation beyond 10B tokens regardless of Hadamard rotation.
* **Compute Required:** 8× H100/B200 node for 3–7 days.
* **Next Step:** Run a 350M-parameter ablation in simulated MXFP4 with Triton fused Hadamard kernels.

---

## 9. Coverage Checklist (Prior Audit Inventory + Four-Track Gap Audit)

- [x] AlphaEvolve (23% kernel, ~1% training, 48-mul $4 \times 4$ complex) & OpenAI $9/4$ Lean formalization
- [x] Exact attention (FlashAttention 1–4, online softmax, I/O lower bounds, bitwise vs. mathematical)
- [x] Decode/serving (KV paging, prefix reuse, layout, ragged batches, GQA, KV quant, DeepSeek CSA/HCA/MLA, disaggregation, chunked prefill, TTFT vs. ITL)
- [x] KV eviction/selection, sub-4-bit asymmetric KV quant, cross-layer sharing & tiered fabrics (StreamingLLM, H2O, SnapKV, DuoAttention, Quest, KIVI, KVQuant, CLA, YOCO, xKV, Mooncake, LMCache, NVLink-C2C/Coda, CXL, KTransformers, PowerInfer)
- [x] Sequence alternatives, sparsity & dynamic compute (local/sparse, SSMs, 2:4 structured sparsity, Deja Vu/TurboSparse, Mixture-of-Depths, LayerSkip)
- [x] Generation & test-time compute (speculative decoding, EAGLE-3, Medusa, Lookahead, LLaDA/BD3-LM, sorting-free top-$p$ / FlashInfer, XGrammar, s1 budget forcing, Coconut)
- [x] Training & optimizers (fusion, chunked cross-entropy, sequence packing, checkpointing vs. reversible, ZeRO, Adafactor, GaLore, Muon, SOAP, Distributed Shampoo, Schedule-Free AdamW)
- [x] Distributed, RL post-training & fault tolerance (DualPipe/ZB-V, Ring/Ulysses CP, Flux TP+GEMM overlap, DiLoCo/DeMo/PowerSGD, DeepEP/EPLB, 2.5D matmul, gradient coding, GRPO, veRL/StreamRL/SeamlessFlow, LoRAFusion/AQLoRA, ByteCheckpoint/AccelPact/ElasWave)
- [x] Data/learning (dedup, curriculum, selection, distillation) & Tokenization (Unicode, WordPiece, BPE, speed vs. fertility)
- [x] Embeddings/retrieval (HNSW, IVF/PQ, DiskANN, reranking limit, Block-Max WAND hybrid bounds, RaBitQ, MRL, Seismic, PLAID, MUVERA)
- [x] Diffusion/vision/video/audio/SciML (DPM-Solver, distillation, TeaCache, ToMe, SageAttention2, SpargeAttn, STA, Radial Attention, FastV/VisionZip/SIEVE/Qwen2-VL, Mimi 12.5 Hz, FNO + Multigrid)
- [x] Agentic & compound AI systems (RouteLLM, FrugalGPT, Parrot DAG scheduling, LLMCompiler, PASTE, LLMLingua-2)
- [x] Arithmetic, compilers & hardware (Winograd, structured ops, T-MAC vs. Engram, BitNet 1.58, QTIP/CurveTQ/CPTC rate-distortion bounds, SmoothQuant/AWQ/SpinQuant, Mirage/MPK megakernels, Piecewise CUDA Graphs, TileLang/ThunderKittens/CuTe DSL, DSM clusters, NPU dataflows, DVFS/DynamoLLM, SRAM/wafer-scale, HBM-PIM, photonic/analog limits, RandNLA & Count-Min Sketch)
- [x] Engram case study (DeepSeek V4.1 48 IDs, TRT-LLM PR #20609, NVMe preprint `2611.13413`, CPU trace proposal)
- [x] Ranked picks with hypotheses, baselines, gates, and falsification criteria

---

## 10. Empirical Lab Verdicts & Graveyard Registry

> **Coordinator Synthesis (Waves 1–3, 13 Autonomous Research Labs):** Full code, proofs, unit tests, and structured failure reports live in each problem directory and `knowledge/ledgers/*.md` (indexed in `knowledge/INDEX.md` and `knowledge/BOARD.md`).

### High-Confidence `[PROMISING]` Empirical Findings
- **Hybrid Retrieval (`hybrid-wand-bounds/`):** Compiled C++20 AVX-512 Hybrid BMW with Certified INT8 Rank-4 Subspace Envelopes (`10.94 B/doc`) + Bădoiu–Clarkson MEB 1-center + Dense-Guided Warm-Start achieves **40.2×–115.8× p50 speedup** at $N=100	ext{K}$ (`0.24–0.59 ms` vs. AVX-512 brute-force) with **100.0% exact recall (0 false skips)**.
- **KV-Cache Compression (`kv-eviction-quant-lab/`):** **Zero-Extra-Metadata KIVI + Quest Fusion** (setting KIVI Key group size $G = P$ so FP16 `(k_min, scale)` doubles as Quest's `(k_min, k_max)` envelope) delivers **5.71× HBM capacity compression AND +96.11% HBM bandwidth reduction** at `1.00` NIAH recall.
- **Matrix-Preconditioned Optimizers (`muon-vs-adamw-opt/`):** BF16-safe **Polar-Express 3-step Muon** reaches AdamW target validation loss in **2.10× faster wall-clock / 1.78× fewer FLOPs** (`45%` less state memory); **Int8 Block-64 Momentum Muon** (`7.53×` less memory than FP32 AdamW) matches FP32 Muon within `+0.0001 nats`.
- **FP4 Native Training (`mxfp4-hadamard-training/`):** **NVFP4 (Block-16 FP8-E4M3)** (`+0.35%` vs. BF16) and **2D Block-32×32 Weight Scaling + Dual-Axis Hadamard** (`+0.34%` vs. BF16, zero Fprop/Dgrad weight mismatch) with asymmetric `Fprop RTNE + Bwd-SR` clear the `<0.5%` BF16 parity gate.
- **Pipeline Parallelism (`dualpipe-zbv-scheduler/`):** **DualPipeV** achieves **1.330×–1.439×** speedup over `ZB-V` under MoE All-to-All at `1.0×` weight memory; critical-path + local-search auto-scheduling beats `ZB-H1` by **+3.0%–5.2%** under tight HBM caps.
- **RLVR Rollout Scheduling (`rlvr-rollout-scheduling/`):** **EAGLE-3 speculative rollout decoding** yields **2.44×–2.51× exact on-policy** speedup on 128× H100 veRL; **StreamRL** ($	au_{\max}=2$) yields **2.07×–2.41×** with bounded staleness.
- **Video Sparse Attention (`video-sparse-attn-lab/`):** **Hybrid STA/Radial + 3%–5% `DualRep` anchors** (`max(mean-dot, peak-dot)`) cuts re-entry `StrL2` **16.9×** and hard-cut `StrL2` **7.8×** at `3.81×` FLOP reduction (`6.43×–7.27×` H100x with SageAttention2).
- **Megakernels & CUDA Graphs (`mpk-megakernel-sched/`):** Exact $O(KM\log M)$ D&C DP bucketization cuts Piecewise CG padding waste to **11.21%–14.57%** (vs. `30.86%` Power-of-2 / `20.88%` vLLM-Heuristic); H100 4-way Attn-safe sub-megakernels capture **73.3%–81.0%** of idealized MPK gain with 0 spills.
- **Agentic Serving (`agentic-cache-speculation/`):** Coordinated `bounded_p2c` + tail-only pruning + confidence-gated read-only PASTE cuts p99 task latency **1.48×** and p99 TTFT **3.04×** with 0 prefix invalidations.
- **Rate-Distortion Quantization (`trellis-rate-distortion/`):** C++ $L=8$ lookup-free bitshift TCQ achieves $K_{	ext{eff}} = 3.796$ at 4 bits (`2.57×` lower MSE than MXFP4) in 4–5 SASS instructions.

### Verified `[NOT PROMISING]` / Graveyard Dead Ends (Do Not Repeat Without Changing `breaks_at`)
- **Full-Prefix Context Compaction Below $R^*$ (`agentic-cache-speculation/`):** Strictly worse than keeping cached KV when remaining turns $R < R^*$ (`5.19` turns H100 BF16 / `11.61` turns H200 FP8 at $
ho=0.5$); naively stacking all 3 agentic papers regresses p99 by **1.79×**.
- **Monolithic MPK Above $R^* = 184$ Regs/Thread on H100 (`mpk-megakernel-sched/`):** Collapses **3.4×–6.1×** vs. Piecewise CUDA Graphs once register spills thrash L1/HBM.
- **Low-Rank Projected Muon / GaLore-Muon (`muon-vs-adamw-opt/`):** Wipes out **80%** of Muon's gain while using *more* memory than Int8 Muon (`1.50` vs. `1.06 B/param`) because low-rank truncation discards the tail singular directions Muon equalizes.
- **All-SR, FWHT+RTNE Alone, & Wider Decoupled FWHT ($B=64/128$) (`mxfp4-hadamard-training/`):** `All-SR` degrades `+3.88%` via Jensen bias; `FWHT+RTNE` pushes small gradients into the E2M1 zero dead-zone; wider $B=64/128$ bleeds outliers into clean block-32 E8M0 scales.
- **2-Bit PTQ in Small-Model Regimes (`trellis-rate-distortion/`):** Loses to 4-bit smaller layers in **20/20** iso-byte budget cells; `CurveTQ-LDL` without rotation collapses **25.1×** on $\pm 12\sigma$ extreme weight outliers.
- **Permanent KV Eviction on NIAH/Multi-Turn & Unfused `xKV` (`kv-eviction-quant-lab/`):** StreamingLLM/H2O/SnapKV hit `0.00` NIAH recall; unfused `xKV` suffers decode BW inversion (`-103%` at $r=256$).
- **Original `DualPipe` on Dense Models & Big-M MILP Beyond $M=12$ (`dualpipe-zbv-scheduler/`):** `DualPipe` runs `0.950×` vs. `ZB-V` at `2.0×` weight memory with no EP comm; Big-M MILP times out at $M \ge 12$.
- **Static Disaggregated RL Pools, Off-Policy Staleness $	au \ge 8$, & Low-FLOP H20 Rollouts (`rlvr-rollout-scheduling/`):** Static pools gain only `1.02×–1.09×` (same 64K straggler barrier); $	au \ge 8$ hits a sharp convergence cliff; H20 turns compute-bound at $B \ge 16$.
- **Token-Level 3D Video Windows & Unsmoothed SageAttention2 (`video-sparse-attn-lab/`):** Token-level 3D windows waste `62.5%–80.3%` masked MACs; unsmoothed Sage2 degrades `5.3×`.
- **Full-$m$ Residual Box & Adaptive Per-Block Rank in Hybrid Retrieval (`hybrid-wand-bounds/`):** Full box loses `2.30×` to Euclidean ball in $m=128$; adaptive rank loses on P95 excess and memory vs. fixed INT8 $r=4$.
### Wave 4 Empirical Additions (2026-12-18)
- **`diloco-demo-comms/` (Sec 4.6.3):** `[PROMISING]` DeMo (1D/2D ortho DCT top-$k$ + EF) beats SyncDDP by `-0.0896` to `-0.1032` nats (`5.1×–20.4×` comm cut, `14.78×` 10G WAN speedup); DiLoCo-INT8/INT4-EF ($H=200$, `387.8×–711.1×` comm cut, `21.12×` 10G WAN speedup) breaks the 40 ms WAN RTT wall ($B^*_{\text{WAN}}=2.25\text{–}11.04$ Gbps vs. $\infty$ for $H=1$). `[NOT PROMISING]` DeMo without EF (`+0.38–0.41` nats), PowerSGD without 1D/emb bypass or EF (`+0.29` nats), 400G IB codec overhead (`0.95×–0.96×`), and whole-model stale-1 StreamingDiLoCo (`+0.42` nats).
- **`dvfs-energy-pareto/` (Sec 5.3.1):** `[PROMISING]` Phase-aware and Dual-Slack SLO-aware SM DVFS cut J/out_tok by `25.09%–28.16%` (H100) and `29.19%` (B200) at zero SLO loss (`40.94%` zero-latency decode headroom on H100); exact SpecDec root proves $\alpha^*_{\text{energy}} > \alpha^*_{\text{lat}}$ for all $B \ge 4$. `[NOT PROMISING]` Static `nvidia-smi -pl` caps (collapses H100 joint SLO `93.9% -> 9.4%`), SM underclocking below $f_{\text{ridge}}$ (`+8.44%` J/tok inversion), and high-$B$/high-$K$ SpecDec (`\alpha^*_{\text{energy}}=0.838` vs. DVFS-AR at $B=64, K=8$).
- **`rabitq-seismic-retrieval/` (Sec 4.9.1–4.9.4):** `[PROMISING]` 1-bit RaBitQ + FastScan (`0.690` pure / `1.000` rerank@100 Recall@10, `28.44×` compression, `0.0032%` Lévy-bound violation) and 4-bit RaBitQ (`0.936` Recall@10, zero FP32 access); Seismic (`0.999` head / `0.980` tail, `70.4%` block skip); MUVERA FDE (`d=1024` + rerank@50: `0.955` Recall@10, `5.69×` p50 speedup). `[NOT PROMISING]` Unrotated 1-bit binary quantization on anisotropic embeddings (`0.207` Recall@10), naive MRL truncation without rescoring (`0.030` tail), aggressive Seismic pruning (`L=40, α=0.10`), and low-dim `d_FDE=32` (`0.190` Recall@10).
- **`vlm-token-pruning-lab/` (Sec 4.10.3):** `[PROMISING]` Window-Novelty HF-Anchor + SIEVE (`100.0%` Turn-1 OCR survival) + Pre-LLM ViT-Embedding Offload (`64.0×` less host RAM than full-KV offload, `5.25 ms` Turn-2 re-prefill, `100.0%` Turn-2 BG survival, `88.1%` FLOPs cut at $R=10\%$). `[NOT PROMISING]` VisionZip pure CLS pruning (`1.0%–2.0%` OCR), irreversible FastV/SIEVE (`0.0%` Turn-2 BG at $R=10\%$), aggressive ToMe (`45.0%` OCR at $R=10\%$), and naive 4-neighbor Laplacian HF anchors (`0.0%–3.0%` OCR).
- **`cross-problem-verifier/` (Cross-Cutting):** Independent verification confirmed **13/13** Wave 1–3 parity suites pass (0 mismatches; 2 shared-CPU runtime-budget flags noted), backfilled Wave-1 ledgers + all `claim.json` contracts, and established `knowledge/COMPOSITION.md` (multiplicative training `2.79×–7.55×`, decode `2.49×` latency × `5.71×` KV, and 5 destructive-collision guardrails C1–C5).
### Wave 5 / Loop 1 Empirical Additions (2026-12-18)
- **`mla-nsa-attention-lab/` (Sec 4.1–4.3):** `[PROMISING]` Absorbed MLA (`3.56×` KV cut vs GQA-8, `8.33e-16` FP64 parity) + Hybrid MLA+NSA (`47.91×` @ 128K / `54.34×` @ 512K attn speedup, `41.64×` full-layer @ `B=128`, `1.00` NIAH recall; 4×16-head subgroups preserve `1.00` 4-needle recall). `[NOT PROMISING]` Naive materialized MLA (`0.07×` vs GQA-8), coupled RoPE inside MLA latent (`1.0921` commutator error), ungrouped per-head NSA (`7.15×` HBM block blowup), pure SWA-512 (`0.00` out-of-window NIAH).
- **`disaggregated-pd-routing/` (Sec 4.2):** `[PROMISING]` Layer-wise pipelining (`+34%` goodput on 100G Eth RAG), MLA + pipelining (`7.7×` goodput vs blocking GQA BF16 on 100G Eth B200), Mooncake + transfer-vs-recompute gating (`90.8%` SLO on 8× B200 RAG, `5.09×` diurnal gain over Static PD 4:4), and `cp_512` (`98.6%` diurnal SLO). `[NOT PROMISING]` Static PD under diurnal shifts (`0.2%–17.1%` SLO), blocking 100G Eth GQA transfer (`13.0%` SLO), chunk budgets $C \le 128$ or $C \ge 2048$, and ungated Mooncake fetch on 100G Eth.
- **`ssm-hybrid-state-routing/` (Sec 4.3):** `[PROMISING]` Exact Mamba-2 SSD & Gated DeltaNet WY chunkwise dualities (`9.77e-15`), Gated DeltaNet `1.000` variable-overwrite accuracy, and uniform interleaved Jamba-12.5% (`8.0×` HBM cut @ 1M) / Zamba Shared-KV (`31.8×` HBM cut) restoring `1.000` MQAR, NIAH, and 2-hop recall. `[NOT PROMISING]` Pure additive SSD past $M>d_s$ (`0.44–0.73` MQAR, `0.01–0.03` 8K NIAH), scalar-decay/no-overwrite tracking (`0.00–0.20`), and final-only/clustered hybrid attention placement (`0.500` 2-hop recall).
- **`moe-ep-alltoall-overlap/` (Sec 4.3, 4.6):** `[PROMISING]` Aux-loss-free dynamic bias ($\gamma=0.02$: `3.67× -> 1.27×`, `0%` drops, `0.000` grad conflict), Node-Limited routing (`-30.1%` to `-46.5%` remote RDMA), bit-exact EPLB (`1.00×` imbalance at `+12.5%` HBM), and DeepEP hierarchical ping-pong + FP8-dispatch/BF16-combine (`4.20×` @ $EP=32$). `[NOT PROMISING]` Hard $C=1.0$ (`36%–59%` drops), strong aux-loss $lpha \ge 1.0$ (`grad_cos=-0.92`), unconstrained $EP=64$ RDMA (`10.7%` MFU), large bias rate $\gamma \ge 0.50$, and FP8 combine.
- **`speculative-tree-medusa-eagle/` (Sec 4.2, 4.4):** `[PROMISING]` Exact tree-attention & rejection-sampling parity (`TVD <= 2.28e-16`), Sequoia DP (`+72.6%` over chain @ low $lpha$, `+92.9%` over Medusa @ high $lpha$), EAGLE-2/3 dynamic reranking (`+17.0%` bimodal), and hardware-aware $N^*(B)$ (`4.99×` @ $B=1 	o 1.78×$ @ $B=128$). `[NOT PROMISING]` Fixed $N=64$ static trees at $B \ge 16$ (`0.73×` down to `0.14×`), uncalibrated draft entropy (`-55.3%`), and Medusa independent-head correlation loss (`-8.6%` to `-16.3%`).
### Wave 6 / Loop 2 Empirical Additions (2026-12-18)
- **`ttc-budget-forcing-lab/` (Sec 4.4):** `[PROMISING]` Compute-optimal difficulty router matches `BoN-Majority(16)` at `6.15×` fewer FLOPs (`0.9826` at `Maj-8` budget); KV-shared `PRM-Beam(4,4)` hits `0.9876` on Hard (`2.55×` KV savings); confidence early-exit cuts FLOPs `-28.5%`. `[NOT PROMISING]` Over-forcing s1 past overthinking cliff (`-60.4 pp` on Easy), noisy reward-hacking PRM (`-18.0 pp` vs Majority), uniform fixed-$N$ BoN (`91.2%` wasted Easy FLOPs), sequential MCTS (`12.2×–23.9×` slower).
- **`latent-reasoning-coconut/` (Sec 4.4):** `[PROMISING]` Curriculum Coconut hits `100.0%` on ProsQA DAGs (`+40.0 pp` vs Greedy CoT, `8.20×` fewer LM-head calls than DFS-CoT); RMSNorm+Residual anchor preserves `95.7%` effective rank through $K=32$; periodic discrete readout ($p=2$) keeps `100.0%` carry-chain accuracy at `-50%` LM-head calls. `[NOT PROMISING]` Direct latent training without curriculum (`53.5%`), unnormalized/RMSNorm-only rollouts ($K \ge 16$ rank collapse), pure latent carry chains (`8.5%`), Coconut below $R^*=4.17	imes	ext{–}5.41	imes$ vs CoT+EAGLE-3.
- **`async-checkpoint-recovery/` (Sec 4.12):** `[PROMISING]` Exact Renewal-Reward & Lambert-$W$ $	au^*$ (`<1e-12`); Elastic Hot-Spare + In-Memory P2P + Straggler Eviction sustains `98.00%` (16K) to `92.66%` (100K) ETTR (`2.86×` Sync PFS at 100K). `[NOT PROMISING]` Sync PFS at 32K–100K GPUs (`32.43%`), every-step unthrottled async (`1.03%–2.16%`), naive async D2H without CoW (`75%` torn layers), P2P without cold PFS tier (`1.44%–7.42%`), naive elastic shrinking without LR rescaling.
- **`activation-checkpointing-dp/` (Sec 4.5):** `[PROMISING]` Exact Selective DP cuts FLOP overhead `8,650×` vs full checkpointing at 15% over HBM (`+0.0037%` vs `+32.01%`) and `4.1×–5.0×` at 128K; Hybrid Selective-Recompute + Async-Offload hits `+4.3%` @ 20 GiB H100 PCIe5 and `0.00%` @ 140 GiB B200 NVLink-C2C. `[NOT PROMISING]` Full layer checkpointing under moderate HBM pressure, sync PCIe5 offload (`2.54×–2.93×` stall), naive async full-layer offload (OOMs 60 GiB @ 128K), recomputing FlashAttention at 128K.
- **`context-parallel-ring-attn/` (Sec 4.1, 4.6):** `[PROMISING]` Zig-Zag Ring (`1.0000×` balance, `1.87×–1.98×` over Naive Ring), USP 2D Hybrid ($U=8$ NVLink × RDMA Ring cutting GQA-8 RDMA $(L/CP)^*$ `8×`, `6.11×` faster @ 32K/CP=64), MLA Latent Ring (`70.0%` peak FA3 MFU across 32K..1M), and Varlen Per-Doc Zig-Zag (`1.0000×` balance). `[NOT PROMISING]` Naive Contiguous Ring (`1.75×–1.98×` imbalance), Ulysses beyond $CP > H_{kv}$, Pure Ring over 400G RDMA below $(L/CP)^*$, naive global Zig-Zag on skewed varlen docs.
### Wave 7 / Loop 3 Empirical Additions (2026-12-18)
- **`byte-latent-tokenizer-lab/` (Sec 4.8):** `[PROMISING]` Exact BLT vs BPE crossover root ($\bar{P}^*=4.21\text{--}4.39$ vs BPE-128K); BLT Monotonic-Relative + Floor/Cap Guard (`min=3, max=16`) cuts 70B FLOPs/B `1.45×–1.94×` and B1 decode `1.42×–1.88×` while eliminating `-3.41 GB` vocab HBM. `[NOT PROMISING]` Unguarded global-threshold BLT (`4.78×` FLOP / `8.44×` B64 blowup on base64), $V=512\text{K}$ on 1B–3B (`+51.3%` B1 latency), fixed-stride byte patching (`50.8%` broken UTF-8), unconstrained SuperBPE (`12.5%` arithmetic/code-edit corruption).
- **`distill-onpolicy-logit-lab/` (Sec 4.7):** `[PROMISING]` On-Policy GKD (Mixed $\lambda=0.5$, JSD) cuts exposure-bias drift `3.01×` and off-manifold tokens `8.0×`; Top-$K$ + 2-byte FP16 tail-mass bucket yields `0.00e+00` gradient bias (`36.5×` lower FKL, `333×–5,130×` storage cut), with offline Top-64 caching breaking even at $E^*=1.015\text{--}1.086$ (`33%–82%` cost cut). `[NOT PROMISING]` Off-policy FKL (`56.2%` bridge hallucination), pure RKL (`25%` mode recall), full-vocab 128K caching (`256 PB`), naive renormalized top-$K$, offline caching at $E=1$.
- **`data-mixing-scaling-laws/` (Sec 4.7):** `[PROMISING]` Exact marginal quality-vs-quantity crossover $E^*_{\text{marg}}(q)=1+R_D^*\ln(1/q)$; RegMix smooth 10×–100× transfer (`1.57×–1.61×` speedup); Accumulation bounds drift below $\pi^2/(6n)$ (`13.0×` lower than Replacement); 25% real-anchor + formal verification prevents collapse. `[NOT PROMISING]` Repetition past 4 epochs, uncalibrated DoReMi (`0.24×–0.28×` eff), small-proxy RegMix across emergent transitions (`cos=-0.359`), pure-replacement synthetic training (even 100%-precision biased verifier extinguishes rare tail `602×` by $g=20$).
- **`diffusion-caching-step-distill/` (Sec 4.10):** `[PROMISING]` Stride-aligned TaylorSeer ($m=2, N=4$) hits `3.79×` (`3.04×` lower FID vs TeaCache @ 13 NFE); curvature-protected TaylorSeer cuts FID `4.59×`; Consistency Distillation dominates $>4\times$ (`6.25×–12.50×`), and 2-Reflow + TaylorSeer hits `6.23×` at zero FID loss. `[NOT PROMISING]` Uniform stride $S \ge 5$ (`654×` FID blowup), high-order TaylorSeer $m \ge 3$ (`126×–297×` noise amp), stacking TeaCache on 4-step distilled flows (`13.0×` worse FID).
- **`speech-codec-streaming-lab/` (Sec 4.10.4):** `[PROMISING]` Mimi `12.5 Hz / Q=8` split semantic-acoustic + Moshi Depth Transformer (`96.0%` RVQ-1 phoneme acc, `93.75 MiB/min` KV = `54.0×` less than flattened `75 Hz × 9`, `p95=171.7–251.7 ms` PASS 300 ms SLO); Hybrid `25 Hz / Q=8` + Depth passes 200 ms SLO (`p95=131.7 ms`). `[NOT PROMISING]` Flattened `75 Hz × 9` (`RTF=4.49×`), non-causal lookahead `>100 ms`, dropping semantic distillation, zero-delay parallel codebooks, MusicGen linear delay at 12.5 Hz.
### Wave 8 / Loop 4 Empirical Additions (2026-12-18)
- **`tmac-lut-gemv-kernel/` (Sec 5.2):** `[PROMISING]` C++20 AVX-512BW+VNNI T-MAC Bit-Serial Transposed Split-Byte INT16 LUT beats Dequant-FMA by `13.17×` (`1-bit`), `5.82×` (`1.58-bit ternary`), `5.77×` (`INT2`), and `3.28×` (`INT4`) on `4096×4096` (`40.63×–54.43×` vs FP32 SIMD on `1-bit`, `0` exact int err across `20/20` shapes). `[NOT PROMISING]` Un-transposed row-major weights (`15.22×` slowdown), 8-bit 256-entry LUT (`67.29×` slower vs VNNI), high-batch LUT-GEMV (VNNI wins at $B \ge 32$; AMX/H100 crossover $B^*=2\text{--}3$), and base-3 5-trit packing (`10.13×–51.25×` slower).
- **`structured-linear-monarch/` (Sec 5.1):** `[PROMISING]` Closed-form BF16 Monarch crossover $N^*_\infty = 501.9$ (SRAM-fused) vs `1003.8` (unfused) on H100 (`478.1 / 956.2` B200); at $B=1024$ H100, SRAM-fused Monarch hits `4.81×` ($N=4096$), `11.20×` ($8192$), and `24.80×` ($16384$); Winograd $F(2\times 2, 3\times 3)$ stays stable ($\kappa=52.0$, `0.08%` FP16 / `0.68%` BF16 err). `[NOT PROMISING]` Butterfly $O(N\log N)$ on Tensor Cores (`0.41×–0.92×` through $N=8192$), unfused Monarch at $B=1$ ($N^*=2688$ H100 / `3840` B200) or $N \le 1024$, Winograd $F(6\times 6, 3\times 3)$ ($\kappa=4.23\times 10^{17}$, `40.58%` FP16 / `354.9%` BF16 err), and post-hoc Block-SVD on dense Gaussian (`88.65%` rel. Fro err).
- **`fp8-fp4-microscaling-formats/` (Sec 4.5, 5.2):** `[PROMISING]` Blackwell NVFP4 (`4.50` eff bits, $B=16$ FP8-E4M3 + FP32) beats OCP MXFP4 (`4.25` bits) by `+1.71` to `+6.30 dB` (`+3.99 dB` from E4M3 scale alone on $\pm 12\sigma$ outliers); `MXFP6-E2M3` (`6.25` eff bits) hits best SQNR/bit (`4.95 dB/bit`, `30.92 dB` Gaussian, within `0.57 dB` of MXFP8-E4M3 at `-24.2%` BW). `[NOT PROMISING]` E8M0 power-of-two waste (`2.19–3.99 dB`), unrotated MXFP4 on $\pm 12\sigma$ outliers (`14.39 dB`, FWHT-32 recovers `+4.85 dB`), $B=8$ E8M0 (dominated by NVFP4), and wide-dynamic-range backward gradients in FP8-E4M3 (`35.39%` UF) or NVFP4 (`30.57%` total / `49.63%` small-row UF; FP8-E5M2/MXFP8-E4M3 keep `0.00%–0.01%` UF).
- **`wafer-sram-dataflow-sim/` (Sec 5.3):** `[PROMISING]` WSE-3 Pinned hits `0.40 ms` TPOT (`2,486 tok/s/u` @ $B=1$ 70B FP8) vs B200 `11.05 ms` & Groq `2.00 ms`; B200 already wins unconstrained `$/1M tok` at $B^*=1$ (`$0.201` @ $B=64$ vs WSE-3 `$1.129`, Groq `$9.251`) due to `193.9×–371.0×` SRAM CapEx/GB; H100 beats WSE-3 Pinned in `tok/s/kW` past $B^*(1\text{K})=34$ (70B) and $B^*(1\text{K})=17, B^*(32\text{K})=7$ (405B). `[NOT PROMISING]` SRAM-only long-ctx high-batch KV wall (Groq needs `2,251` chips @ $B=64, 32\text{K}$, `86.2×` costlier than 4× B200; `7,853` @ 128K), GPU $B=1$ HBM ceiling (`>2.5 ms`), and naive WSE-3 MemoryX streaming at $B=1$ (`59.27 ms`, `147.4×` slower than pinned).
- **`randomized-sketching-svd/` (Sec 5.4):** `[PROMISING]` HMT SVD ($q=2, p=16$) hits `1.0010×` Fro / `1.0008×` spectral excess on $\alpha=0.5$ (`42.9×–70.3×` faster than Exact SVD @ `1024²`); warm-started GaLore subspace iteration retains `97.9%` alignment at `4.02×` speedup; heavy-hitter-preconditioned CountSketch cuts KV needle error `0.3000 -> <0.0001` (`0%` failure) and runs `443.3×` faster than SRHT on `0.5%`-nnz `2048²`; on high-coherence attention ($\mu=32$), SRHT wins subspace recovery (`108×` vs Uniform) while fast approx leverage sampling wins $PV$ matmul (`4.6×` vs Uniform, `5.1×` vs SRHT). `[NOT PROMISING]` $q=0$ HMT on flat spectra/noisy gradients (`2.35×` spectral excess, `-41.9%` alignment), unpreconditioned CountSketch on sparse needles (`72.0%` failure), uniform column sampling on high-coherence attention (`15.68×` matmul blowup), and unfused SRHT vs BLAS3 Gaussian JL (`6.0×–25.7×` slower on `128²–1024²`).
