# Sample-only MMD optimization

[Back to the README](../README.md) · [All experiments](experiments.md)

## The question

Suppose the target distribution is available as samples. Can we replace thousands of draws with a smaller cloud of equally weighted particles and retain the distribution's shape? This experiment fits 400 particles to 4,096 samples on the two-dimensional unit torus, then measures how well the smaller cloud represents independent samples from the same distribution.

## The objective

Maximum mean discrepancy (MMD) compares weighted differences between the Fourier coefficients of two distributions. On the torus, each coefficient measures an oscillation at a particular frequency. The Bessel kernel gives more weight to discrepancies at lower frequencies.

For a particle cloud $X=(x_1,\dots,x_N)$ and training draws $Y=(y_1,\dots,y_M)$, the truncated squared discrepancy sums over integer frequency vectors $k\in\mathbb{Z}^2$.

```math
D_R^2(X,Y)=
\sum_{0<\lVert k\rVert_\infty\le R}
\frac{\left\lvert
\frac{1}{N}\sum_{i=1}^N e^{-2\pi i k\cdot x_i}
-\frac{1}{M}\sum_{j=1}^M e^{-2\pi i k\cdot y_j}
\right\rvert^2}{\bigl(1+4\pi^2\ell^2\lVert k\rVert_2^2\bigr)^p}.
```

The code precomputes the target's empirical Fourier coefficients and gives L-BFGS the exact gradient of the scaled objective $N D_R^2/2$. L-BFGS updates the particle positions to minimize that objective. During its line search, coordinates can move across the edges of the periodic square. The final coordinates are wrapped back to the unit torus for evaluation. This run uses $R=16$, $p=3.5$, $\ell=0.2$, and a 500-iteration budget.

## Results

For each of three seeds, the benchmark draws 4,096 training and 16,384 independent test points from $1+0.8\cos(2\pi x)\cos(2\pi y)$. The optimizer starts from 400 uniform points and sees only training samples. The IID baseline is the first 400 training draws. The known density also provides a reference for the transport and density-discrepancy evaluations.

![Paired results for three seeds. Compared with IID subsampling, L-BFGS reduces mean held-out MMD squared from 4.19e-4 to 7.40e-5 and mean scaled squared transport cost from 0.582 to 0.225.](figures/sample_lbfgs_results.png)

Each row below reports a mean over the three seeds. The held-out discrepancy uses radius 64 and has a discarded tail bounded by $1.20\times10^{-9}$ for any two empirical measures in this comparison.

| 400-particle cloud | Training MMD² | Held-out MMD² | MMD² to density | Scaled squared transport cost to density |
| --- | ---: | ---: | ---: | ---: |
| Uniform start | 1.42e-3 | 1.42e-3 | 1.44e-3 | 1.332 |
| IID target subsample | 2.79e-4 | 4.19e-4 | 4.18e-4 | 0.582 |
| L-BFGS fit | 1.62e-9 | 7.40e-5 | 5.15e-5 | 0.225 |

The fit reduces held-out MMD² by **82%** and the measured transport cost by **61%** on average. Both improve in all three seeds. Training discrepancy falls much farther than held-out discrepancy, so the held-out result is the more informative comparison for approximating the underlying target. These measurements cover one synthetic density and one kernel.

Every run reaches the 500-iteration cap. With 2,000 iterations on seed 0, $N W_2^2$ decreases from 0.222 to 0.216. This records the effect of a larger budget in one run.

## Reproduce

From the repository root, install the `transport` and `figure` extras and run the compute and render stages.

```bash
python -m pip install -e '.[transport,figure]'
python examples/sample_lbfgs.py compute
python examples/sample_lbfgs.py render
```

The compute stage writes per-seed metrics and stored iterates under `runs/sample_lbfgs/`. The render stage generates the paired result chart and the animation. The animation shows target samples, accepted iterations from seed 0, and the training objective along those iterations. [Source](../examples/sample_lbfgs.py) · [Animation](figures/sample_lbfgs.gif) · [Numerical methods](methods.md#evaluate-saved-results)
