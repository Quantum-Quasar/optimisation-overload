# `multi-tenant-mig-slice-binpack`

Online 2D vector bin-packing of NVIDIA MIG slices (`1g`/`2g`/`3g`/`4g`/`7g`) with bounded-cost live reconfiguration minimizing GPU fragmentation across mixed inference tiers.

## Pathways Tested
- **Algo 1 (`Alignment-Aware-2D-BestFit`)**: Hardware-alignment-preserving 2D vector Best-Fit (protects pristine `7g` GPUs and clean `4g` left quads by packing `1g` into orphan slot 6 and `2g` into `(4,5)`). Zero migrations.
- **Algo 2 (`Live-Reconfig-Defrag-MIG`)**: Adds on-demand surgical live reconfiguration (moving $\le 2$ migratable `1g`/`2g` tenants to existing holes on other GPUs) whenever a `3g`/`4g`/`7g` request is blocked by fragmentation.
- **F1 (`Static-Uniform-Partition-MIG`)**: Fixed pre-partitioned static MIG templates without dynamic re-slicing.
- **F2 (`Naive-Spread-NoAlign-MIG`)**: Default Kubernetes `LeastAllocated` spread placing `1g`/`2g` onto least-utilized GPUs (slot 0 first).
- **F3 (`Global-StopTheWorld-Repack`)**: Eager full-cluster stop-the-world repacking on every departure.

## Headline Results (16 GPUs, 600 dynamic mixed-tier requests)
| Pathway | Total Rej | Large (`3g/4g/7g`) Rej | GPU Util | External Frag | Migrations (Rate) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `Alignment-Aware-2D-BestFit`** | 5.50% | 11.36% | 73.47% | **40.02%** | **0 (0.0%)** | `[PROMISING]` |
| **Algo 2: `Live-Reconfig-Defrag-MIG`** | **4.00%** | **6.96%** | **75.83%** | 45.44% | **26 (4.51%)** | `[PROMISING]` |
| F1: `Static-Uniform-Partition-MIG` | 19.17% | 42.12% | 54.00% | 23.80%* | 0 (0.0%) | `[NOT PROMISING]` |
| F2: `Naive-Spread-NoAlign-MIG` | 17.00% | 37.36% | 54.40% | **95.35%** | 0 (0.0%) | `[NOT PROMISING]` |
| F3: `Global-StopTheWorld-Repack` | 4.17% | 6.96% | 76.60% | 19.80% | **5,631 (979.3%)** | `[NOT PROMISING]` |

## Reproduction
```bash
/usr/bin/lean multi-tenant-mig-slice-binpack/proofs.lean
python3 multi-tenant-mig-slice-binpack/verify.py
pytest -q multi-tenant-mig-slice-binpack/
```
