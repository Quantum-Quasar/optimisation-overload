# Formal Mathematical Proofs & Derivations (`vla-robotics-realtime-control`)

All 8 core theorems below are formalized and machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms) in [`proofs.lean`](proofs.lean). Verify with:

```bash
/usr/bin/lean vla-robotics-realtime-control/proofs.lean
```

---

## Theorem 1: Hard Real-Time Control-Loop SLA Invariance (`hard_realtime_sla_invariant`)

**Statement.** Let a decoupled dual-frequency VLA controller run its fast proprioceptive loop with per-tick execution budget
$$t_{\text{fast}} = t_{\text{sensor}} + t_{\text{blend}} + t_{\text{flow}} + t_{\text{act}},$$
reading action chunks asynchronously from a lock-free double buffer populated by a 7B VLM with arbitrary inference latency $L_{\text{VLM}} \in \mathbb{N}$. If $t_{\text{fast}} \le T_{\text{SLA}}$, then every control tick satisfies $t_{\text{fast}} \le T_{\text{SLA}}$ (0.0% deadline misses) independently of $L_{\text{VLM}}$.

**Concrete 200 Hz Instantiation (`hard_realtime_sla_concrete_200hz`).** With $T_{\text{SLA}} = 5000\,\mu\text{s}$ ($5.0\text{ ms}$), $t_{\text{sensor}} = 350\,\mu\text{s}$, $t_{\text{blend}} = 150\,\mu\text{s}$, $t_{\text{flow}} = 450\,\mu\text{s}$ (2-step Heun CFM residual head), and $t_{\text{act}} = 300\,\mu\text{s}$, we have $t_{\text{fast}} = 1250\,\mu\text{s} < 5000\,\mu\text{s}$ with $3750\,\mu\text{s}$ headroom for every $L_{\text{VLM}} \in \mathbb{N}$.

---

## Theorem 2: Falsification of Synchronous 7B VLM-in-the-Loop (`sync_vlm_always_misses_sla`)

**Statement.** In synchronous VLM-in-the-loop control, $t_{\text{sync}} = L_{\text{VLM}} + t_{\text{overhead}}$. Whenever 7B VLM inference satisfies $L_{\text{VLM}} \ge 40000\,\mu\text{s}$ ($40\text{ ms}$),
$$t_{\text{sync}} > 5000\,\mu\text{s} \quad (200\text{ Hz SLA}) \qquad \text{and} \qquad t_{\text{sync}} > 20000\,\mu\text{s} \quad (50\text{ Hz SLA}),$$
guaranteeing a **100.0%** hard real-time deadline miss rate across the entire $50\text{–}200\text{ Hz}$ control band.

---

## Theorem 3: Chunk-Horizon Latency-Hiding Lower Bound (`chunk_horizon_latency_hiding_lower_bound`)

**Statement.** Let the fast control loop run with period $\Delta t = 1/f_{\text{ctrl}} > 0$ and let worst-case 7B VLM inference latency (including jitter $\sigma_L$) be $L_{\max}$.
1. **Minimal Latency-Hiding Bound:** If $H \ge \lceil L_{\max} / \Delta t \rceil = \lceil L_{\max} f_{\text{ctrl}} \rceil$, then $H \Delta t \ge L_{\max}$.
2. **Full Non-Starvation Async Bound (`chunk_horizon_full_no_starvation`):** With slow replanning period $P_{\text{slow}} = \lceil T_{\text{slow}} f_{\text{ctrl}} \rceil$ ticks and $C^1$ blending window $W$ ticks, choosing
   $$H \ge d_{\max} + P_{\text{slow}} + W, \qquad d_{\max} = \lceil L_{\max} f_{\text{ctrl}} \rceil$$
   guarantees that for any actual delay $d_{\text{act}} \le d_{\max}$, the remaining unconsumed actions in the active chunk at arrival satisfy $H - (d_{\text{act}} + P_{\text{slow}}) \ge W$, ensuring zero buffer starvation and a complete $C^1$ blend window.
3. **Concrete 200 Hz Bound (`chunk_horizon_jitter_concrete`):** For $L_{\max} = 120\text{ ms}$, $\Delta t = 5\text{ ms}$ ($200\text{ Hz}$), $P_{\text{slow}} = 20$ ticks ($10\text{ Hz}$), $W = 8$ ticks: $d_{\max} = 24$ and $H = 56 \ge 24 + 20 + 8 = 52$.
4. **Converse Starvation Falsification (`insufficient_horizon_starves`):** If $H < \lceil L_{\max} / \Delta t \rceil$, then $H \Delta t < L_{\max}$, so the action buffer strictly starves under worst-case latency.

---

## Theorem 4: Latency-Jitter Phase Error vs Measured-Delay Alignment (`jitter_misalignment_phase_error`)

**Statement.** Suppose actual VLM inference delay is $d_{\text{act}} = \lceil L_k f_{\text{ctrl}} \rceil$ under stochastic latency jitter $\sigma_L > 0$.
- Aligning chunks with a fixed nominal delay $d_{\text{nom}}$ induces a strictly positive phase-index error $|d_{\text{act}} - d_{\text{nom}}| > 0$ whenever $d_{\text{act}} \ne d_{\text{nom}}$.
- Measured-delay predictive alignment ($j = t - t_k = d_{\text{act}}$ at arrival, `measured_delay_zero_phase_error`) yields exact zero phase-index error ($|d_{\text{act}} - d_{\text{act}}| = 0$).

---

## Theorem 5: Convex Blending Preserves Actuator Safety Bounds (`convex_blend_preserves_box_bounds`)

**Statement.** For any convex weight $w / W \in [0, 1]$ ($0 \le w \le W$) and any two feasible chunk commands $a_1, a_2 \in [u_{\min}, u_{\max}]$, the convexly blended command
$$a_{\text{blend}} = \frac{(W - w)\, a_1 + w\, a_2}{W}$$
strictly satisfies $u_{\min} \le a_{\text{blend}} \le u_{\max}$. Thus convex temporal ensembling never violates actuator position or torque box constraints.

---

## Theorem 6: Convex Temporal-Ensemble Jerk-Smoothing Bound (`convex_temporal_ensemble_jerk_smoothing_bound`)

**Statement.** Consider blending from an active chunk $a_1$ to an aligned incoming chunk $a_2$ over window $W > 0$ via linear ramp weights $w(s) = s / W$ ($0 \le s < W$). By the exact algebraic identity (`convex_blend_step_diff_identity`):
$$W \cdot (a_{\text{blend}}(s+1) - a_{\text{blend}}(s)) = (a_2(s+1) - a_1(s+1)) + (W - s)(a_1(s+1) - a_1(s)) + s(a_2(s+1) - a_2(s)).$$
If the chunk-seam discontinuity satisfies $|a_2(s+1) - a_1(s+1)| \le G$ and both individual chunks have smooth per-step increments $|\Delta a_1|, |\Delta a_2| \le V$, then by the triangle inequality:
$$|a_{\text{blend}}(s+1) - a_{\text{blend}}(s)| \le \frac{G}{W} + V.$$
Comparing against hard switching ($W = 1$, which suffers $G + V$), convex temporal ensembling attenuates the boundary discontinuity $G$ by an exact factor of **$1/W$** (e.g., $8\times$ attenuation for $W = 8$ at $200\text{ Hz}$). Raised-cosine weights $w(s) = \frac{1}{2}(1 - \cos(\pi s / W))$ additionally set $w'(0) = w'(W) = 0$ for $C^1$ endpoint continuity with peak slope $\frac{\pi}{2W}$.

---

## Theorem 7: Closed-Loop Disturbance Contraction & ISS Invariant Tube (`closed_loop_iss_tube_invariant`)

**Statement.** Under `FastFlow-Residual` ($200\text{ Hz}$ proprioceptive impedance control), the closed-loop tracking error norm $e_t \ge 0$ obeys the discrete-time contraction recurrence
$$q \cdot e_{t+1} \le p \cdot e_t + D, \qquad 0 < q, \; p < q \; (\rho = p/q < 1),$$
where $D \ge 0$ bounds the per-tick external disturbance impulse. Whenever the Input-to-State Stability (ISS) tube radius $E_{\max}$ satisfies $(q - p) E_{\max} \ge D$ (equivalently $E_{\max} \ge \frac{D / q}{1 - \rho}$) and $e_0 \le E_{\max}$, mathematical induction proves $e_t \le E_{\max}$ for all $t \in \mathbb{N}$—even throughout a $120\text{ ms}$ slow-VLM blind window.

---

## Theorem 8: Falsification of Open-Loop Long Chunking Under Disturbances (`open_loop_exceeds_safety_tube`)

**Statement.** Under open-loop action chunking ($p = q$, zero fast proprioceptive feedback across $K$ steps), a sustained external disturbance $D > 0$ accumulates linearly:
$$e_K = e_0 + K \cdot D.$$
Hence whenever $K \cdot D > E_{\max}$ (e.g., $K = 64$ open-loop ticks $= 320\text{ ms}$ at $200\text{ Hz}$), the open-loop controller strictly breaches the safety tube $E_{\max}$ regardless of initial error $e_0$.
