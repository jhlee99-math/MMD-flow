# MMD Flow

Approximate a probability distribution with a cloud of equally weighted particles on the 2D torus.

Coulomb dynamics + Bessel-kernel optimization · [Related preprint](https://arxiv.org/abs/2610.15950)

<table>
  <thead>
    <tr>
      <th width="50%">Coulomb flow</th>
      <th width="50%">Sample-based optimization</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="docs/figures/coulomb_flow.gif" width="380" alt="Coulomb flow toward a prescribed density."></td>
      <td align="center"><img src="docs/figures/sample_lbfgs.gif" width="380" alt="L-BFGS optimization against a cloud of target samples."></td>
    </tr>
  </tbody>
</table>

## Results

| | [Density-driven](docs/experiments.md#density-driven-dynamics) | [Sample-driven](docs/sample_lbfgs.md) |
| --- | --- | --- |
| Target | Known density | 4,096 training samples |
| Method | Coulomb particle flow · zero temperature | L-BFGS · Bessel-kernel MMD |
| Particles | 400 | 400 |
| Scaled transport cost $NW_2^2$ | **1.46 → 0.17** along the trajectory | **0.582 → 0.225** vs. IID subsampling |
| Held-out MMD² | — | **82% lower** vs. IID subsampling |

*Density-driven results are from one trajectory. Sample-driven results are three-seed means for one synthetic target. MMD is maximum mean discrepancy.*

## How it works

```math
\mathrm{d}X_i(t) =
-\bigl[\nabla K\ast(\mu_N(t)-\pi)\bigr]\bigl(X_i(t)\bigr)\,\mathrm{d}t
+ \sqrt{2\tau}\,\mathrm{d}B_i(t).
```

The drift descends the Coulomb interaction energy of the particle–target difference $\mu_N-\pi$, with particle self-interaction omitted. Temperature $\tau$ sets the noise level.

## Quick start

```bash
python -m pip install -e .
```

[Run a particle simulation and compare it with the mean-field PDE](docs/usage.md#run-a-first-covariance-comparison)

## Documentation

[Model](docs/model.md) · [Numerical methods](docs/methods.md) · [Fluctuations](docs/experiments.md#finite-particle-fluctuations) · [Stationary bias](docs/stationary.md) · [Usage and API](docs/usage.md)
