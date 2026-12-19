# TorchInductor Epilogue & Reduction Fusion (`torch-inductor-epilogue-fusion`)

Quantifies DRAM pass elimination and kernel launch savings when fusing bias, activation, dropout mask, residual add, and RMSNorm reduction into a single persistent kernel (`Algo-A1`/`Algo-A2`), cutting DRAM traffic by >69% vs eager execution (`DeadEnd-D1`).
