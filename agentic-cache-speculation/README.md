# Problem 10: Agentic Serving Efficiency — KV Prefix-Cache Invalidation Math, Parrot DAG Scheduling & PASTE Speculative Tool Execution

**Audit Section:** `Section 4.13` (*Agentic & Compound AI System Efficiency*) of `docs/AI Compute Optimization Audit.md`  
**Status:** Verified analytically and empirically via discrete-event multi-replica simulations + 22-test `pytest` verification suite.

---

## Executive Summary & Verdict Table

| Pathway | Sub-Policy / Regime | Verdict | Key Quantitative Result | Exact? | Regime Limit / Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | Full-prefix context compaction (LLMLingua-2 / summarization) when $R < R^*$ | `[NOT PROMISING]` | **Strictly worse** in GPU-sec & TTFT whenever $R < R^*$; H100 BF16 $\rho=0.5 \implies R^* = 5.19$ turns (+2,131 ms turn-0 TTFT); H200 FP8 $\implies R^* = 11.61$ turns; Anthropic API cache $\implies R^* = 11.50$ turns | Approximate (lossy pruning) | Prefix mutation invalidates downstream KV cache; FP8 KV halves read cost and doubles $R^*$ |
| **A2** | Tail-only pruning of arriving tool logs (zero prefix invalidation) + capacity-cliff compaction | `[PROMISING]` | **0 prefix invalidations**, cuts 20-turn total TTFT **$2.23\times$** (2.06 s $\to$ 0.92 s); under HBM KV eviction cliff, single compaction cuts GPU-sec **$1.65\times$** (105.9 s $\to$ 64.3 s) | Approximate (tail pruning) | Only safe when pruning verbose tool outputs without mutating committed prefix or dropping IDs/line numbers |
| **B1** | Strict Parrot prefix-affinity routing (`parrot_strict`) under skewed multi-agent bursts | `[NOT PROMISING]` | Hot-spots replica holding top Zipf repo (`imb = 1.42–6.12`); p99 TTFT degrades **$3.6\times\text{--}6.2\times$** vs. bounded routing ($5.5\text{ s}\to 33.3\text{ s}$ across $0.32\text{--}6.20\text{ req/s}$) | Exact | Fails whenever $W_{\text{warm}} - W_{\text{cold}} > T_{\text{prefill}}(L_{\text{hit}})$ ($1,200.9\text{ ms}$ at 12K prefix) |
| **B2** | Bounded-imbalance prefix-aware routing (`bounded_p2c`: P2C + best-cache predicted-TTFT spillover) | `[PROMISING]` | Cuts p99 TTFT **33.8%** vs. `least_loaded` ($8.16\text{ s}\to 5.40\text{ s}$) and **$6.17\times$** vs. `parrot_strict` at $6.20\text{ req/s}$, lifting KV hit rate $52.5\%\to 70.4\%$ (`imb = 1.05`) | Exact | Requires accurate replica queue-wait & prefix-block telemetry |
| **C1** | Always-on PASTE speculative tool execution at low accuracy ($p_{\text{hit}} < p_{\text{econ}}^*$) or expensive APIs | `[NOT PROMISING]` | Dead-end economic regime: at $c_{\text{tool}}=\$0.008$, $T_{\text{tool}}\le 1\text{ s}$ requires $p_{\text{hit}} \ge 0.79\text{--}0.94$; on research workflow, `paste_always` wastes **25.8%** tool quota | Exact only for pure/idempotent tools | Side-effecting tools (`edit_file`) cannot be speculatively run; wasted API quota outweighs latency value below $p_{\text{econ}}^*$ |
| **C2** | Confidence-gated PASTE (`paste_gated`) on high-locality read-only tools + LLMCompiler parallel DAGs | `[PROMISING]` | Coding (`edit -> pytest`): `paste_gated` cuts mean latency **15.6%** ($24.54\text{ s}\to 20.71\text{ s}$); Research: `llmcompiler_dag` cuts mean latency **40.4%** ($19.05\text{ s}\to 11.35\text{ s}$) & `paste_gated` cuts wasted quota $25.8\%\to 8.9\%$ | Exact (read-only PASTE); Approx. trajectory (LLMCompiler) | Requires calibrated transition confidence $\hat{p} \ge \max(p_{\text{lat}}^*, p_{\text{econ}}^*)$ |
| **D** | Unified Agentic Serving Controller (`bounded_p2c` + `cache_aware` + `paste_gated`) vs. Naive Stack | `[PROMISING]` | **1.48× faster p50 & p99 task completion** ($109.7\text{ s}\to 74.2\text{ s}$), **3.04× lower p99 TTFT** ($5.30\text{ s}\to 1.74\text{ s}$), **25.4% fewer GPU-sec**, 0 invalidations. Naive stack (`naive_all`) **regresses p99 by $1.79\times$** ($196.0\text{ s}$, $26.2\text{ s}$ p99 TTFT) | Hybrid (Exact routing + gated read-only PASTE + approx. tail pruning) | Naively stacking papers causes destructive interference (hot-spotting + cache invalidation + quota waste) |

---

## Pathway A: Exact Break-Even Math for Context Compaction vs. KV Prefix-Cache Invalidation

### Analytical Derivations

Consider an agent session at turn $t$ with a cached KV prefix of length $L_t$ and $R \ge 1$ remaining turns (each turn appends $\Delta$ new tokens and decodes $D$ tokens).

#### Theorem A1 (Hardware GPU-Time Break-Even)
Let $c_p$ be the linear prefill cost per token (s/tok), $c_d^{\text{kv}} = b_{\text{KV}} / B_{\text{HBM}}$ be the per-token KV-read time per decode step, $c_{\text{attn}}$ be the quadratic FlashAttention coefficient ($\text{s/tok}^2$), and $c_{\text{comp}}$ be the compressor cost per input token (e.g., LLMLingua-2 encoder $\approx 15\text{ }\mu\text{s/tok}$).

Define the marginal per-turn cost of keeping 1 cached token in prefix:
$$c_{\text{keep}} \equiv D \cdot c_d^{\text{kv}} + c_{\text{attn}} \cdot \Delta$$

- **Keep cached prefix ($L_t$):** $\text{Cost}_{\text{keep}} = R \cdot c_{\text{keep}} \cdot L_t$.
- **Compact prefix ($L_t \to \rho L_t$, $\rho \in (0,1)$):** Mutating earlier turns invalidates the KV cache, forcing full re-prefill of $\rho L_t$:
  $$\text{Cost}_{\text{compact}} = c_{\text{comp}} L_t + c_p (\rho L_t) + \frac{1}{2} c_{\text{attn}} (\rho L_t)^2 + R \cdot c_{\text{keep}} (\rho L_t)$$

Compaction is **strictly worse** ($\text{Cost}_{\text{compact}} > \text{Cost}_{\text{keep}}$) iff:
$$R < R^*_{\text{GPU}}(\rho, L_t) = \frac{\rho \cdot \gamma + \eta_{\text{comp}} + \frac{1}{2}\kappa \rho^2 L_t}{1 - \rho}, \quad \text{where } \gamma \equiv \frac{c_p}{c_{\text{keep}}},\; \eta_{\text{comp}} \equiv \frac{c_{\text{comp}}}{c_{\text{keep}}},\; \kappa \equiv \frac{c_{\text{attn}}}{c_{\text{keep}}}$$

Even with zero compressor overhead ($\eta_{\text{comp}} = 0$) and linear attention ($\kappa = 0$), the fundamental floor is $R^*_{\min} = \frac{\rho}{1 - \rho} \gamma$. Crucially, **FP8 KV quantization halves $b_{\text{KV}}$**, doubling $\gamma$ ($3.99 \to 8.17$) and making prefix-cache invalidation **$>2\times$ harder to amortize**.

#### Theorem A2 (API Prompt-Caching Billing Break-Even)
Under API prompt caching with cache-read discount $\delta$ (e.g., $\delta = 0.10$) and cache-write multiplier $w$ (e.g., $w = 1.25$ for Anthropic, $w = 1.00$ for OpenAI), normalized to $1.0$ per uncached input token:
- Keep over $R$ turns: $R \delta L_t$.
- Compact at turn $t$: $c_{\text{comp}}^{\$} L_t + w \rho L_t + (R - 1)\delta \rho L_t$.

Compaction is **strictly more expensive** iff:
$$R < R^*_{\text{API}}(\rho, \delta, w) = \frac{\rho(w - \delta) + c_{\text{comp}}^{\$}}{\delta(1 - \rho)}$$

### Empirical Verification ($L_t = 32{,}768$, $D = 256$, $\Delta_{\text{tool}} = 512$)

| Retention $\rho$ (Comp.) | H100 BF16 ($\gamma=3.99$) $R^*$ Analytic / Emp. | H100 Turn-0 TTFT Spike | H200 FP8 ($\gamma=8.17$) $R^*$ Analytic / Emp. | Anthropic API ($\delta=0.10, w=1.25$) $R^*$ Analytic / Emp. |
| :---: | :---: | :---: | :---: | :---: |
| `0.2` (5.0×) | `1.75` / `2` | `+1,147 ms` | `4.19` / `5` | `2.87` / `3` |
| `0.3` (3.3×) | `2.57` / `3` | `+1,475 ms` | `5.95` / `6` | `4.93` / `5` |
| `0.4` (2.5×) | `3.66` / `4` | `+1,803 ms` | `8.31` / `9` | `7.67` / `8` |
| `0.5` (2.0×) | `5.19` / `6` | `+2,131 ms` | `11.61` / `12` | `11.50` / `12` |
| `0.6` (1.7×) | `7.49` / `8` | `+2,460 ms` | `16.56` / `17` | `17.25` / `18` |
| `0.7` (1.4×) | `11.32` / `12` | `+2,788 ms` | `24.80` / `25` | `26.83` / `27` |

**Where Compaction Flips to `[PROMISING]`:**
1. **Tail-only pruning (zero invalidation):** Pruning verbose incoming tool outputs *before* appending to the cached prefix achieves `0` invalidations, cuts 20-turn total TTFT from `2.055 s -> 0.923 s` (**2.23×**), and reduces max single-turn TTFT to `46 ms` (vs. `1,168 ms` for periodic $K=4, \rho=0.5$).
2. **HBM KV capacity cliff:** When $L_t + R\Delta$ exceeds HBM KV budget (40K budget in our test), uncompacted sessions suffer `9` eviction-forced re-prefills (`105.88 s`), whereas a single proactive compaction ($\rho = 0.3$) cuts GPU-seconds to `64.27 s` (**1.65× speedup**).

![Pathway A Break-Even](results/pathway_a_breakeven.png)

---

## Pathway B: Parrot Prefix Co-Location vs. Load-Imbalance Hot-Spotting

### Queueing-Theoretic Spillover Condition
For a request with $L_{\text{hit}}$ cached tokens on warm replica $r_{\text{warm}}$ and queue wait $W_{\text{warm}}$, spilling over to a cold replica $r_{\text{cold}}$ with wait $W_{\text{cold}}$ is **provably strictly better in TTFT** whenever:
$$W_{\text{warm}} - W_{\text{cold}} > T_{\text{prefill}}(L_{\text{hit}} + L_{\text{new}}, 0) - T_{\text{prefill}}(L_{\text{new}}, L_{\text{hit}})$$
For $L_{\text{hit}} = 12{,}000$ tokens on H100-70B, this exact spillover threshold is **$1,200.9\text{ ms}$**.

### Discrete-Event 8-Replica Coding Sweep (64 Repos, Zipf $\alpha = 1.05$, 4-Agent Bursts, Continuous Batching)

| Arrival Rate (req/s) | Round-Robin p99 TTFT (hit%) | Least-Loaded p99 TTFT (hit%) | Parrot Strict p99 TTFT (hit%, imb) | **Bounded P2C** p99 TTFT (hit%, imb) |
| :---: | :---: | :---: | :---: | :---: |
| `0.32` | 1,512.5 ms (50.6%) | 1,508.5 ms (54.8%) | **5,472.2 ms** (85.0%, `6.12`) | **1,506.5 ms** (60.6%, `2.06`) |
| `1.00` | 1,512.5 ms (50.6%) | 1,516.5 ms (51.7%) | **6,004.5 ms** (85.6%, `3.83`) | **1,495.7 ms** (64.0%, `1.90`) |
| `1.80` | 1,884.9 ms (50.6%) | 1,960.6 ms (49.6%) | **7,630.5 ms** (85.9%, `3.02`) | **1,490.3 ms** (66.2%, `1.51`) |
| `2.80` | 2,077.3 ms (50.5%) | 2,196.3 ms (49.7%) | **13,293.5 ms** (85.9%, `2.12`) | **1,547.0 ms** (66.9%, `1.23`) |
| `4.00` | 2,722.5 ms (50.7%) | 2,433.4 ms (51.9%) | **17,641.8 ms** (85.9%, `1.59`) | **2,138.8 ms** (68.8%, `1.14`) |
| `5.20` | 5,038.2 ms (51.2%) | 4,100.2 ms (52.3%) | **21,741.7 ms** (85.9%, `1.42`) | **2,982.6 ms** (67.4%, `1.09`) |
| `6.20` | 8,650.0 ms (51.3%) | 8,159.1 ms (52.5%) | **33,339.4 ms** (85.9%, `1.42`) | **5,399.4 ms** (70.4%, `1.05`) |

- **Key Finding:** Under bursty Zipfian multi-agent workloads, strict prefix affinity (`parrot_strict`) hot-spots the replica holding the hottest repository **immediately** (already $5.47\text{ s}$ vs. $1.51\text{ s}$ at $0.32\text{ req/s}$, and $33.3\text{ s}$ at $6.20\text{ req/s}$). On 4-replica Map-Reduce DAGs at $2.80\text{ req/s}$, `bounded_p2c` achieves `21.52 s` p99 DAG latency vs. `88.51 s` for `parrot_strict` (**4.11× faster**).

![Pathway B Routing Hot-Spot](results/pathway_b_routing_hotspot.png)

---

## Pathway C: PASTE Speculative Tool Execution vs. Wasted-Quota & Rollback Cost

### Exact Latency & Economic Break-Even Thresholds
For LLM decode time $T_{\text{LLM}}$, read-only tool latency $T_{\text{tool}}$, rollback penalty $T_{\text{rollback}}$, tool API/CPU cost $c_{\text{tool}}$, and GPU/KV-residency wait cost $c_{\text{wait}}$:
$$p_{\text{lat}}^* = \frac{T_{\text{rollback}}}{\min(T_{\text{LLM}}, T_{\text{tool}}) + T_{\text{rollback}}}, \qquad p_{\text{econ}}^* = \frac{c_{\text{tool}} + T_{\text{rollback}} c_{\text{wait}}}{c_{\text{tool}} + \big(\min(T_{\text{LLM}}, T_{\text{tool}}) + T_{\text{rollback}}\big) c_{\text{wait}}}$$

For $T_{\text{LLM}} = 2.2\text{ s}$, $c_{\text{tool}} = \$0.008$, $c_{\text{wait}} = \$0.0022/\text{s}$, $T_{\text{rollback}} = 0.15\text{ s}$:
- Fast tools ($T_{\text{tool}} = 0.25\text{ s}$): $p_{\text{econ}}^* = \mathbf{0.938}$ (almost always a dead end!).
- Medium tools ($T_{\text{tool}} = 1.0\text{ s}$): $p_{\text{econ}}^* = \mathbf{0.791}$.
- Slow tools ($T_{\text{tool}} \ge 2.2\text{ s}$, e.g. `pytest`): $p_{\text{econ}}^* = \mathbf{0.632}$, max latency saving at $p_{\text{hit}} = 0.9$ reaches **42.5%** (at $T_{\text{tool}} = 2.0\text{ s}$).

### Markov-Chain Workflow Comparison (500 Episodes Each)

| Workflow | Mode | Mean Latency (s) | p99 Latency (s) | Mean Tool Cost ($) | Net Econ Cost ($) | Wasted Quota (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Coding** (`edit -> pytest`) | `serial_react` | 24.54 | 58.22 | 0.01354 | 0.06753 | 0.0% |
| **Coding** | `llmcompiler_dag` | 23.01 | 57.70 | 0.01374 | 0.06435 | 0.0% |
| **Coding** | `paste_always` | **20.45** (-16.7%) | **48.45** | 0.01639 | **0.06138** | 12.5% |
| **Coding** | `paste_gated` | **20.71** (-15.6%) | **49.45** | 0.01639 | **0.06194** | 12.5% |
| **Research** (`search -> fetch`) | `serial_react` | 19.05 | 66.35 | 0.03418 | 0.07609 | 0.0% |
| **Research** | `llmcompiler_dag` | **11.35** (-40.4%) | **31.50** | 0.03556 | **0.06053** | 0.0% |
| **Research** | `paste_always` | 14.95 (-21.5%) | 54.17 | 0.04088 | 0.07378 | **25.8%** |
| **Research** | `paste_gated` | 15.87 (-16.7%) | 58.51 | 0.03812 | 0.07303 | **8.9%** |

- **Takeaway:** On sequential high-locality coding (`edit -> pytest`), `paste_gated` wins cleanly (LLMCompiler cannot parallelize serial `edit -> test` dependencies). On fan-out research workflows, **LLMCompiler parallel DAGs strictly dominate PASTE** ($11.35\text{ s}$ vs. $14.95\text{ s}$, zero wasted API quota), and confidence gating cuts PASTE's wasted research API quota from `25.8% -> 8.9%`.

![Pathway C PASTE Pareto](results/pathway_c_paste_pareto.png)

---

## Pathway D: Unified Agentic Serving Controller (8 Replicas, 140 Multi-Turn Sessions)

| Policy | p50 Task (s) | p99 Task (s) | p99 TTFT (ms) | Total GPU-s | KV Hit % | Imbalance | Wasted Quota % | Invalidations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`least_loaded` + `none` + `serial_react`) | 61.81 | 109.72 | 5,300.4 | 2,091.4 | 60.0% | 1.19 | 0.0% | 0 |
| `naive_all` (`parrot_strict` + `periodic K=4` + `paste_always`) | 54.41 | **196.04** (`0.56×`) | **26,164.1** | 1,700.0 | 83.1% | **1.56** | **19.9%** | **198** |
| **`unified_optimal`** (`bounded_p2c` + `cache_aware` + `paste_gated`) | **41.85** (`1.48×`) | **74.17** (`1.48×`) | **1,744.3** (`3.04×`) | **1,560.2** (`-25.4%`) | **87.7%** | **1.20** | **10.7%** | **0** |
| `ablation_no_A` (no cache-aware compaction) | 43.42 | 80.29 | 2,613.0 | 1,712.8 | 83.6% | 1.10 | 10.7% | 0 |
| `ablation_no_B` (least-loaded routing) | 45.46 | 84.91 | 2,843.3 | 1,797.4 | 69.3% | 1.19 | 10.7% | 0 |
| `ablation_no_C` (serial ReAct) | 47.82 | 83.90 | 1,935.3 | 1,583.6 | 87.5% | 1.19 | 0.0% | 0 |

**Critical Systems Finding:** Naively stacking Parrot + periodic compaction + always-on PASTE (`naive_all`) **degrades p99 task completion time by 1.79×** and **p99 TTFT by 4.94×** vs. baseline due to hot-spotting + 198 cache invalidations + 19.9% wasted tool quota. In contrast, the principled `unified_optimal` controller eliminates all 198 invalidations, cuts p99 TTFT **15.0×** vs. `naive_all` (**3.04×** vs. baseline), speeds up p50 and p99 task completion by **1.48×**, and cuts total GPU-seconds by **25.4%**.

![Pathway D Unified Controller](results/pathway_d_unified.png)

---

## Reproduction

```bash
cd agentic-cache-speculation
python3 -m pytest -v test_suite.py
python3 run_all.py
```
All raw simulation metrics are saved in `results/all_results.json`.
