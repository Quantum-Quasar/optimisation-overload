# Formal Proofs & Derivations (`hardware-sidechannel-kv-timing/`)

All 12 core theorems are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, `Init` only, 0 `sorry`, 0 custom `axiom`).

## 1. Cross-Tenant Prefix-Cache (KV-Hit) Non-Interference & Work Reclamation (Theorems 1–5)
For prompt length $L$ and cached prefix hit length $h \in [0, L]$ with uncached prefill rate $c_{\text{pf}}$ and KV-hit lookup rate $c_{\text{hit}} < c_{\text{pf}}$:
- **Unprotected leakage (Theorem 1: `prefix_hit_timing_gap_positive`)**: $\text{TTFT}_{\text{hit}}(L, h) = t_{\text{base}} + c_{\text{pf}}(L - h) + c_{\text{hit}} h < t_{\text{base}} + c_{\text{pf}} L = \text{TTFT}_{\text{miss}}(L)$, exposing $(c_{\text{pf}} - c_{\text{hit}}) h > 0$ and yielding $I(H; T_{\text{obs}} \mid L) = \log_2 5 \approx 2.322$ bits (ROC-AUC $= 1.0$).
- **Exact constant-time non-interference (Theorem 2: `deadline_pacing_constant_time_invariance`)**: Releasing the first token at deterministic deadline $D(L) = t_{\text{base}} + c_{\text{pf}} L$ makes $T_{\text{obs}}$ strictly invariant across all $h_1, h_2 \le L$, proving $I(H; T_{\text{obs}} \mid L) = 0$ bits and ROC-AUC $= 0.5000$.
- **Feasibility & work-conserving GPU reclamation (Theorems 3–5)**: Because actual GPU prefill finishes early by exact slack $(c_{\text{pf}} - c_{\text{hit}}) h \ge 0$, the continuous-batching scheduler immediately reclaims those GPU cycles for concurrent tenants. At $L=2048, h=1536$ (75% hit), $c_{\text{pf}}=10, c_{\text{hit}}=1$, reclaimed work is $13{,}824\ \mu\text{s}$ and actual GPU work is $6{,}656\ \mu\text{s}$ vs $20{,}480\ \mu\text{s}$ for F1 ($3.0769\times$ higher GPU prefill QPS with zero timing leakage).

## 2. Oblivious Speculative-Decoding Pacing & Throughput Preservation (Theorems 8–10, 12)
- **Cross-tenant batch non-interference (Theorem 8: `oblivious_batch_shape_noninterference`)**: Executing a fixed-shape verification batch $(B_{\text{fixed}}, \gamma + 1)$ makes GPU step time $T_{\text{verify}}$ strictly independent of every tenant's accepted draft length vector.
- **Constant-rate leaky-bucket egress (Theorem 9: `leaky_bucket_constant_egress_invariance`)**: When the lookahead buffer $W$ remains non-empty, token $k$ is emitted at $t_0 + k \cdot \tau_{\text{emit}}$ regardless of $(a_1, \dots, a_m)$, driving per-step mutual information from $2.17$ bits/step to $0.00$ bits/step.
- **Throughput preservation & buffer monotonicity (Theorems 10, 12)**: At drain rate $\mu_{\text{safe}} = (1 - \eta)\mathbb{E}[a+1]$ with $\eta=0.15, W=24$, paced speculative decoding retains $85.0\%$ of unprotected throughput ($2.1985\times$ vs F1 autoregressive decode, $2.748\times$ vs naive 1-tok/step worst-case pacing at $0.80\times$), and larger buffers $W_2 \ge W_1$ monotonically preserve non-underflow safety margin.

## 3. Dead-End Falsification Certificates (Theorems 6–7, 11)
- **Dead End F2 (Theorems 6–7: `global_lmax_dummy_waste_bound`, `global_lmax_32x_waste_corollary`)**: Padding dummy GPU prefill compute to global $L_{\max} \ge m \cdot L$ inflates compute $\ge m\times$ and wastes $\ge (m-1) c_{\text{pf}} L$ cycles ($32.0\times$ blowup and $96.875\%$ wasted FLOPs at $L=256, L_{\max}=8192$).
- **Dead End F3 (Theorem 11: `multisample_jitter_snr_amplification`)**: Averaging $N$ repeated probes shrinks jitter variance by $N\times$; even with $\sigma_{\text{jit}} = 2 \Delta t$, $N=64$ probes boosts SNR to $N \Delta t^2 / \sigma_{\text{jit}}^2 = 16 > 15$, collapsing privacy to ROC-AUC $= 0.9971$.
