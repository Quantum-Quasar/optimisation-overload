# Graveyard: Rejected & Failed Designs

Quantitative record of naive polynomial-kernel sketching designs that fail on complexity, bias, or variance.

## 1. Materializing the Explicit Outer Product `x ⊗ y` Before CountSketch (`[NOT PROMISING]`)
- **Idea:** Compute `np.outer(x, y)` and apply a standard 2-universal CountSketch to the flattened $d^2$ (or $d^p$) vector.
- **Failure Mode:** Scales as $O(d^p)$ time and $O(d^p)$ memory. At $d = 2048, p = 2, D = 1024$, explicit sketching allocates **`32.0 MB` per vector** (`2,048×` more memory than TensorSketch's `16.0 KB`) and runs **`4,754.7×` slower** (`147.31 ms` vs `0.031 ms`). For $p = 3, d = 512$, it requires `1.0 GB` per vector (`43,691×` memory blowup) and `3,709.6×` more FLOPs.

## 2. Reusing the Same Hash `(h_1, s_1)` Across Both Factors of `x ⊗ x` (`[NOT PROMISING]`)
- **Idea:** Save one hash table and one FFT by setting $h_2 = h_1$ and $s_2 = s_1$ when computing $\text{TS}(x \otimes x)$.
- **Failure Mode:** Breaks 2-wise independence of the induced tensor hash! For diagonal elements $(i, i)$, $S(i, i) = s_1(i)^2 \equiv +1$ (always positive, never zero-mean), and off-diagonal pairs $(i, j)$ and $(j, i)$ ALWAYS collide in the exact same bucket $(h_1(i) + h_1(j)) \bmod D$ with identical sign $s_1(i) s_1(j)$, introducing systematic bias into $\mathbb{E}[\langle \text{TS}(x), \text{TS}(y) \rangle]$ and doubling off-diagonal variance. Independent hash pairs $(h_k, s_k)$ per factor $k = 1 \dots p$ are strictly mandatory.

## 3. Direct Time-Domain Circular Convolution Without FFT (`[NOT PROMISING]`)
- **Idea:** Avoid `np.fft.rfft`/`irfft` by computing the $D$-point circular convolution $(a *_D b)_r = \sum_u a_u b_{(r-u) \bmod D}$ directly in $O(D^2)$.
- **Failure Mode:** Replaces $O(D \log D)$ with $O(D^2)$. At $D = 1024$, time-domain circular convolution requires `1,048,576` multiply-adds vs `~10,240` for FFT (`> 100×` slower), completely negating the advantage whenever $D \approx d$.

## 4. Undersized Sketch Dimension `D << 64` for Degree `p >= 3` (`[NOT PROMISING]`)
- **Idea:** Pick tiny $D = 32$ to minimize FFT cost on degree-3 kernels.
- **Failure Mode:** TensorSketch variance scales as $\operatorname{Var}[\langle \text{TS}(x), \text{TS}(y) \rangle] = O(\|x\|^{2p} \|y\|^{2p} / D)$ (empirically `6.594` at `D=128` vs `0.401` at `D=2048`, a `16.4×` variance reduction). At $D = 32$ and $p = 3$, estimator standard deviation exceeds the signal magnitude, destroying downstream kernel classification/attention accuracy.
