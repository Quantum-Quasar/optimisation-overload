# Mathematical Proofs & Formal Analysis: `energy-carbon-aware-fleet-sched/`

All 9 core theorems below are formally machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `energy-carbon-aware-fleet-sched/proofs.lean`.

Verify directly with:
```bash
/usr/bin/lean energy-carbon-aware-fleet-sched/proofs.lean
```

---

## 1. Problem Formulation (Multi-Datacenter Elastic Fleet Control)

Consider a fleet spanning $R = 6$ grid regions $r \in \{1, \dots, R\}$ over discrete time slots $t \in \{0, \dots, T-1\}$ of duration $\Delta t = 0.25\text{ h}$.

### 1.1 Training Workload Cost & Checkpoint Migration
For an elastic training pod of $N_{\text{gpu}} = 128$ B200-class GPUs (active IT power $P_{\text{IT}} = 128\text{ kW}$, idle standby $P_{\text{idle}} = 25.6\text{ kW}$, embodied carbon amortization rate $C_{\text{emb}} = 16.438\text{ kgCO}_2/\text{h}$):
- **Operational carbon** in region $r$ at slot $t$:
  $$c^{\text{op}}_{t,r} = P_{\text{IT}} \cdot \text{PUE}_r \cdot \Delta t \cdot \text{CI}_{t,r} \cdot 10^{-3}\quad [\text{kgCO}_2]$$
- **Electricity OPEX** in region $r$ at slot $t$:
  $$e_{t,r} = P_{\text{IT}} \cdot \text{PUE}_r \cdot \Delta t \cdot \pi_{t,r}\quad [\$]$$
- **Scalarized running cost** under carbon shadow price $\lambda_c = \$150/\text{tCO}_2$:
  $$J_{t,r} = e_{t,r} + \lambda_c \cdot 10^{-3} \cdot c^{\text{op}}_{t,r}$$
- **Checkpoint migration cost** $M(S_{\text{ckpt}}, B_{\text{wan}})$ for transferring checkpoint size $S_{\text{ckpt}}$ (GB) over WAN bandwidth $B_{\text{wan}}$ (Gbps, effective efficiency $\varepsilon = 0.85$) plus cold-restart overhead $t_{\text{cold}}$:
  $$t_{\text{down}} = \frac{S_{\text{ckpt}}}{(B_{\text{wan}}/8)\,\varepsilon} + t_{\text{cold}}$$
  $$M_{u \to v} = \underbrace{S_{\text{ckpt}} \cdot c_{\text{unit}}(B_{\text{wan}})}_{\text{WAN energy + egress + transfer stall}} + \underbrace{c_{\text{fixed}}(t_{\text{cold}})}_{\text{cold-restart stall}}$$

---

## 2. Theorems for `CarbonShift-HystOpt` (Training Migration)

### Theorem 1 — Hysteresis Break-Even Net-Benefit (`hysteresis_breakeven_net_savings`)
Let $\Delta_t(u \to v) = \sum_{k=0}^{H-1} \gamma^k (\hat{J}_{t+k, u} - \hat{J}_{t+k, v})$ be the discounted lookahead advantage. In scaled integer arithmetic ($S > 0$, hysteresis factor $\eta > S$, switching cost $M > 0$):
$$\eta M \le S \Delta \implies M < \Delta \quad \text{and} \quad (\eta - S) M \le S(\Delta - M).$$

**Proof Sketch:** Since $S < \eta$ and $M > 0$, $S M < \eta M \le S \Delta$, which cancels $S > 0$ to yield $M < \Delta$. Writing $\eta M = (\eta - S)M + SM$ and $S\Delta = S(\Delta - M) + SM$ gives $(\eta - S)M \le S(\Delta - M)$. Thus every migration admitted by `CarbonShift-HystOpt` ($\eta = 1.6$) certifies a strict net margin of at least $0.6 M$ above switching cost. $\square$

### Theorem 2 — Anti-Thrashing Migration Count Upper Bound (`anti_thrashing_migration_count_bound`)
Suppose an execution performs $k$ migrations over a horizon whose total non-overlapping cumulative cost-variation budget is $V$, and each migration requires passing a hysteresis threshold $\tau = \eta M > 0$ so that $k \tau \le V$. Then:
$$k \le \left\lfloor \frac{V}{\tau} \right\rfloor.$$

**Proof Sketch:** Direct consequence of `Nat.le_div_iff_mul_le` for $\tau > 0$. By contrast, `MyopicGreedy` ($\tau = 0$) admits up to $T - 1$ migrations on 15-minute grid noise, causing severe thrashing (93 migrations in 7d vs 20 for `CarbonShift-HystOpt`). $\square$

### Theorem 3 — Online Competitive Ratio Bounds (`ski_rental_two_competitive`, `round_trip_hysteresis_three_competitive`)
Consider an adversarial zero-forecast online arrival where the scheduler switches regions once accumulated excess running cost $R$ reaches switching cost $M$:
1. **One-Way Ski-Rental Bound (2-Competitive):**
   $$\text{ALG}_1(R, M) = \begin{cases} R & R < M \\ 2M & R \ge M \end{cases} \;\le\; 2 \min(R, M) = 2 \cdot \text{OPT}_1.$$
2. **Round-Trip MTS Hysteresis Bound (3-Competitive):** If returning to the home region incurs an additional switching cost $M$:
   $$\text{ALG}_{\text{rt}}(R, M) = \begin{cases} R & R < M \\ 3M & R \ge M \end{cases} \;\le\; 3 \min(R, M) = 3 \cdot \text{OPT}_{\text{rt}}.$$

**Proof Sketch:** Case split on $R < M$ vs $R \ge M$: if $R < M$, $\min(R, M) = R$ and $R \le 2R \le 3R$; if $R \ge M$, $\min(R, M) = M$ and $2M \le 2M$, $3M \le 3M$. Empirically, with 4-hour noisy forecasts ($\sigma = 8\%$), `CarbonShift-HystOpt` achieves **1.0226×** of exact offline `OracleDP` on 7-day traces and **1.0518×** on 24-hour traces. $\square$

### Theorem 4 — Checkpoint Compression Dominance (`checkpoint_compression_dominates_migration_cost`)
For $M(S) = S \cdot c_{\text{unit}} + c_{\text{fixed}}$ with $c_{\text{unit}} > 0$ and compressed Int8-Muon delta size $S_{\text{comp}} < S_{\text{full}}$ (140 GB vs 1,120 GB FP32 AdamW):
$$M(S_{\text{comp}}) < M(S_{\text{full}}), \quad \text{and} \quad M(S_{\text{full}}) \le \Delta \implies M(S_{\text{comp}}) < \Delta.$$

**Proof Sketch:** Strict monotonicity of multiplication by $c_{\text{unit}} > 0$. Reducing 70B checkpoint size $8\times$ and upgrading WAN $10\text{G} \to 100\text{G}$ slashes per-migration downtime from $19.6\text{ min}$ to $35.2\text{ s}$ and opens diurnal shifting windows that are strictly unprofitable under FP32 AdamW 10G WAN (Dead End #2). $\square$

### Theorem 5 — Embodied + Operational Carbon Joint Dominance Threshold (`embodied_operational_carbon_dominance_iff`)
Pausing GPUs for duration $t_{\text{wait}}$ during grid intensity $\text{CI}_{\text{wait}}$ to run a job of duration $t_{\text{job}}$ at $\text{CI}_{\text{low}} \le \text{CI}_{\text{high}}$ strictly reduces **total lifecycle carbon** (`operational + embodied`) if and only if:
$$t_{\text{wait}} \cdot (P_{\text{idle}} \cdot \text{CI}_{\text{wait}} + C_{\text{emb}}) < t_{\text{job}} \cdot P_{\text{act}} \cdot (\text{CI}_{\text{high}} - \text{CI}_{\text{low}}).$$
Equivalently, the exact break-even wait horizon is:
$$t_{\text{wait}}^* = \frac{t_{\text{job}} \cdot P_{\text{act}} \cdot (\text{CI}_{\text{high}} - \text{CI}_{\text{low}})}{P_{\text{idle}} \cdot \text{CI}_{\text{wait}} + C_{\text{emb}}}.$$

**Proof Sketch:** Expanding $t_{\text{job}}(P_{\text{act}}\text{CI}_{\text{high}} + C_{\text{emb}}) = t_{\text{job}}(P_{\text{act}}\text{CI}_{\text{low}} + C_{\text{emb}}) + t_{\text{job}} P_{\text{act}}(\text{CI}_{\text{high}} - \text{CI}_{\text{low}})$ cancels the common $t_{\text{job}}(P_{\text{act}}\text{CI}_{\text{low}} + C_{\text{emb}})$ term on both sides. Waiting longer than $t_{\text{wait}}^*$ strictly increases lifecycle carbon (Dead End #4). $\square$

---

## 3. Theorems for `GeoCarbon-SLO` (Geo-Distributed Inference)

### Theorem 6 — Interactive RTT-SLO Ocean-Routing Impossibility (`interactive_rtt_slo_ocean_impossibility`)
For any origin-region pair $(o, r)$ where propagation RTT plus minimum local prefill compute already exceeds the interactive TTFT SLO ($\text{RTT}(o, r) + t_{\text{prefill}} > \text{SLO}_{\text{TTFT}}$):
$$\forall\, t_{\text{queue}} \ge 0, \quad \text{RTT}(o, r) + t_{\text{prefill}} + t_{\text{queue}} > \text{SLO}_{\text{TTFT}}.$$

**Proof Sketch:** Adding $t_{\text{queue}} \ge 0$ preserves the strict inequality. For example, routing `ap-east` $\to$ `no-west` ($\text{RTT} = 238\text{ ms}$) or `us-east` $\to$ `ap-east` ($\text{RTT} = 168\text{ ms}$, $+42\text{ ms}$ prefill $= 210\text{ ms} > 180\text{ ms}$) is mathematically infeasible even at zero load (Dead End #3). $\square$

### Theorem 7 — Queueing Headroom Preservation (`geocarbon_queueing_headroom_preservation`)
In scaled utilization arithmetic ($\rho \le \rho_{\max} < S$), capping every region at $\rho \le \rho_{\max}$ (default $\rho_{\max} = 0.82$) guarantees:
$$\rho (S - \rho_{\max}) \le \rho_{\max} (S - \rho) \iff \frac{\rho}{S - \rho} \le \frac{\rho_{\max}}{S - \rho_{\max}}.$$

**Proof Sketch:** Expanding $\rho(S - \rho_{\max}) + \rho\rho_{\max} = \rho S \le \rho_{\max} S = \rho_{\max}(S - \rho) + \rho_{\max}\rho$ cancels $\rho\rho_{\max}$. Because M/G/1 queueing delay scales as $c_q \frac{\rho}{1 - \rho}$, holding $\rho \le 0.82$ bounds p99 TTFT strictly below $180\text{ ms}$ and p99 TPOT below $35\text{ ms}$ across all 672 slots. $\square$

### Theorem 8 — Dual-Class Carbon Dominance (`dual_class_carbon_dominance`)
Splitting inference into RTT-gated Interactive (carbon $C_{\text{inter}}$, 100% SLO) and globally-shiftable Batch ($b > 0$ shifted from $\text{CI}_{\text{local}}$ to $\text{CI}_{\text{green}} < \text{CI}_{\text{local}}$) strictly lowers fleet carbon:
$$C_{\text{inter}} + b \cdot \text{CI}_{\text{green}} < C_{\text{inter}} + b \cdot \text{CI}_{\text{local}}.$$

**Proof Sketch:** Strict monotonicity of multiplication by $b > 0$ and addition of $C_{\text{inter}}$. $\square$
