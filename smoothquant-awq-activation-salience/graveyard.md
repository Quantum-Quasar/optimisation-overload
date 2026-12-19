# Graveyard: Rejected Naive Quantization & Migration Designs

All failure modes below are deterministically reproduced by `sim.py` (`seed=42`, `num_tokens=128`, `in_features=512`, `out_features=256`, `group_size=128`) and asserted in `verify.py` / `test_joint_salience.py`.

---

## 1. `[NOT PROMISING]` Naive RTN Quantization (No Channel Migration, `s_j = 1`)
- **Idea:** Apply symmetric per-tensor INT8 activation quantization and per-group INT4/INT8 weight quantization directly to `X` and `W` without diagonal migration.
- **Why it breaks (`breaks_at`):** Systematic LLM outlier channels (`22x–42x` activation magnitude in ~2.3% of channels) stretch the shared INT8 per-tensor activation scale by `>30x`, crushing 97% of normal activation channels into a handful of integer levels.
- **Verified quantitative failure:**
  - `W4A8_ID`: MSE = `0.30804`, SQNR = `17.70 dB` (`3.80x` worse MSE / `-5.79 dB` vs `JointSalience-AWQ`).
  - `W8A8_ID`: MSE = `0.06885`, SQNR = `24.20 dB` (`25.3x` worse MSE / `-14.04 dB` vs `JointSalience-AWQ`).
  - `W8A8_OOD`: MSE = `0.11311`, SQNR = `26.62 dB` (`17.7x` worse MSE / `-12.47 dB` vs `JointSalience-AWQ`).

---

## 2. `[NOT PROMISING]` Unclamped Full Migration (`SmoothQuant alpha = 1.0`)
- **Idea:** Migrate 100% of activation outlier dynamic range into weights (`s_j = max(|X_j|) / 1`), completely flattening activations before INT8 quantization.
- **Why it breaks (`breaks_at`):** Produces extreme per-channel weight scales (`s_max = 56.96`, `s_min = 0.17`). In W4A8, the coarse 4-bit symmetric weight grid (`qmax = 7` vs `127` for INT8; formalized in `w4a8_asymmetric_grid_bound`) cannot absorb a `57x` per-channel stretch within a `group_size=128` block—all non-outlier weights in the group round to zero. Simultaneously, `s_min = 0.17` amplifies OOD spikes on quiet calibration channels by `5.88x`.
- **Verified quantitative failure:**
  - `W4A8_ID`: MSE = `0.58350`, SQNR = `14.92 dB` (worse than unmigrated RTN `17.70 dB`!).
  - `W4A8_OOD`: MSE = `51.91011`, SQNR = `0.00 dB`, cosine similarity = `0.00000` (complete signal annihilation).
  - `W8A8_OOD`: MSE = `43.92910`, SQNR = `0.72 dB`, cosine similarity = `0.41470`.

---

## 3. `[NOT PROMISING]` Uncalibrated AWQ Without Lower Clamp (`s_j = mean(|X_j|)^0.5 / gmean`)
- **Idea:** Scale weights purely by geometric-mean-normalized activation salience without enforcing `s_min >= 1.0` or an OOD spike guard.
- **Why it breaks (`breaks_at`):** Channels that happen to be quiet during calibration (`0.15x` base amplitude) receive `s_j < 0.5` (`s_min = 0.37`). When an OOD domain shift activates those channels (`28x–48x` spike), dividing by `s_j = 0.37` amplifies the OOD activation spike by `2.70x` (Theorem `calibration_shift_lower_clamp_bound`), blowing out the shared INT8 activation tensor scale.
- **Verified quantitative failure:**
  - `W4A8_OOD`: SQNR collapses from `21.77 dB` (ID) to `7.50 dB` (OOD), MSE = `9.22317` (`34.2x` worse MSE / `-15.35 dB` vs `JointSalience-AWQ`).
  - `W8A8_OOD`: SQNR collapses from `37.75 dB` (ID) to `16.58 dB` (OOD), MSE = `1.14126` (`178.3x` worse MSE / `-22.51 dB` vs `JointSalience-AWQ`).

---

## 4. `[NOT PROMISING]` Static SmoothQuant (`alpha = 0.5`) Under W4A8 & OOD Shift
- **Idea:** Use the canonical W8A8 heuristic `alpha = 0.5` (`s_j = max(|X_j|)^0.5 / max(|W_j|)^0.5`) statically across both W4A8 and OOD workloads.
- **Why it breaks (`breaks_at`):** Two compounding flaws: (a) `alpha = 0.5` ignores the `18.1x` grid-resolution asymmetry between INT4 weights (`qmax=7`) and INT8 activations (`qmax=127`), pushing `s_max = 14.51` and degrading W4A8 weight groups even in ID (`-1.75 dB` vs `JointSalience-AWQ`); (b) static calibration leaves `s_min = 0.82` and offers no protection against newly emerging OOD outlier channels.
- **Verified quantitative failure:**
  - `W4A8_OOD`: MSE = `8.87211`, SQNR = `7.67 dB` (`32.9x` worse MSE / `-15.18 dB` vs `JointSalience-AWQ`).
  - `W8A8_OOD`: MSE = `1.05986`, SQNR = `16.90 dB` (`165.6x` worse MSE / `-22.19 dB` vs `JointSalience-AWQ`).
