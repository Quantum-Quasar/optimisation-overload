# Direct-to-Chip Liquid-Cooling CDU Flow & Supply-Temperature Co-Optimization

Co-optimizes direct-to-chip (DLC) Coolant Distribution Unit (CDU) mass flow rate $\dot{m}(t)$ and coolant supply temperature $T_{\text{sup}}(t)$ under transient 96–140 kW AI rack loads to minimize total rack+chiller PUE with zero junction-temperature violations.

## Pathways Tested
- **Novel Algorithm 1 (`Coupled-KKT-FlowTemp-CoOpt`)**: Exact 1D-reduced KKT co-optimization jointly balancing cubic pump power ($k_p \dot{m}^3$) against chiller Carnot lift / free-cooling economizer activation.
- **Novel Algorithm 2 (`MPC-ThermalInertia-Feedforward`)**: Thermal-capacitance MPC exploiting package/cold-plate inertia $C_{\text{pkg}}$ with lookahead burst guarding to ride through short GEMM/MoE spikes without cubic pump spikes.
- **Dead End D1 (`Static-MaxFlow-ColdSupply`)**: Legacy constant max flow + 18°C cold supply.
- **Dead End D2 (`FlowOnly-FixedColdTemp`)**: Load-proportional flow scaling at fixed 20°C cold supply (forfeits free-cooling economizer savings).
- **Dead End D3 (`Naive-HotSupply-Underflow`)**: Aggressive 42°C supply + low flow without thermal-inertia checks (causes >15% junction thermal violations).

## Reproduction
```bash
python3 datacenter-cdu-coolant-flow-opt/verify.py
pytest -q datacenter-cdu-coolant-flow-opt/
/usr/bin/lean datacenter-cdu-coolant-flow-opt/proofs.lean
```
