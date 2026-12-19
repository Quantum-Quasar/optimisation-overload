# Mathematical Derivations & Formal Proofs (`rocev2-pfc-ecn-dcqcn-tuning`)

## 1. BDP Headroom Inequality for Zero PFC Pauses
Let $B$ be the bottleneck egress link rate (Gbps), $T_{\text{rtt}}$ the fabric round-trip time ($\mu$s), and $\text{BDP} = B \cdot T_{\text{rtt}} \cdot 0.125\text{ KB}$. When an $N:1$ incast burst begins, senders cannot react to ECN/CNP notifications until one full RTT has elapsed. If ECN marking saturates ($P_{\text{mark}} = 1$) at $K_{\max}$ and unthrottled in-flight excess arrival over one RTT is $B_{\text{excess}}$, then the peak switch egress queue satisfies:
$$Q_{\text{peak}} \le K_{\max} + B_{\text{excess}}.$$
Therefore, a sufficient condition to guarantee **zero PFC XOFF frames** (and thus eliminate upstream HoL blocking and cyclic PFC deadlock risk) is:
$$K_{\max} + B_{\text{excess}} < Q_{\text{xoff}} \iff B_{\text{excess}} < Q_{\text{xoff}} - K_{\max}.$$
In `BDP-Aware-DualSlope-ECN`, we place $K_{\min} = 0.55\,\text{BDP}$ to prevent link starvation during normal microbursts and $K_{\max} = \max(K_{\min} + 200\text{ KB}, Q_{\text{xoff}} - 2.0\,\text{BDP})$ with a gentle first slope ($p_{\text{mid}} = 0.22$) followed by a steep second slope to $1.0$.

## 2. Predictive Queue-Slope Lead Control
In `Telemetry-QueueSlope-Predictive-DCQCN`, the switch computes an effective queue depth incorporating positive queue growth velocity:
$$Q_{\text{eff}}(t) = Q(t) + \tau_{\text{lead}} \max\!\left(0, \frac{dQ}{dt}\right), \quad \tau_{\text{lead}} = 1.25\,T_{\text{rtt}}.$$
Whenever an incast ramp causes $\dot{Q}(t) > 0$, $Q_{\text{eff}}(t) > Q(t)$ strictly preempts static queue-depth marking, emitting CNP feedback earlier in the burst ramp and cutting p99 switch buffer occupancy without sacrificing steady-state link utilization.

## 3. Lean 4.36.0 Machine-Checked Theorems (`proofs.lean`)
Verified with `/usr/bin/lean rocev2-pfc-ecn-dcqcn-tuning/proofs.lean` (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom `axiom`):
1. `headroom_prevents_pfc_xoff` — $K_{\max} + B_{\text{excess}} < Q_{\text{xoff}} \implies Q_{\text{peak}} < Q_{\text{xoff}}$.
2. `margin_exceeds_inflight_safe` — Equivalent headroom margin form $B_{\text{excess}} < Q_{\text{xoff}} - K_{\max}$.
3. `late_ecn_triggers_pfc` — Late ECN ($Q_{\text{xoff}} \le K_{\max} + B_{\text{excess}}$) inevitably crosses $Q_{\text{xoff}}$.
4. `predictive_queue_strictly_earlier` — Positive queue-slope lead term strictly increases effective queue metric.
5. `predictive_preempts_static_ecn` — Predictive lead triggers marking while static queue $Q < K_{\min}$ is still silent.
6. `pfc_pause_strictly_reduces_goodput` — Any positive PFC pause duty strictly lowers effective link goodput.
7. `incast_inflight_scales_with_fanin` — In-flight incast bytes scale linearly with fan-in $N$.
8. `dcqcn_halving_strictly_contracts` — DCQCN multiplicative rate decrease strictly contracts positive sender rate.
9. `valid_ecn_threshold_ordering` — $K_{\min} < K_{\max} < Q_{\text{xoff}}$ ensures positive marking ramp and PFC headroom.
10. `zero_pause_eliminates_deadlock_duration` — Zero pauses across cyclic hops yields zero deadlock pause duration.
