# MMD Flow

Particle-based approximation of probability distributions on the two-dimensional torus.

<table>
  <thead>
    <tr>
      <th width="50%">Density-driven dynamics</th>
      <th width="50%">Sample-driven optimization</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="docs/figures/coulomb_flow.gif" width="380" alt="Four hundred particles evolve toward a prescribed density."></td>
      <td align="center"><img src="docs/figures/sample_lbfgs.gif" width="380" alt="L-BFGS fits four hundred particles to a cloud of target samples."></td>
    </tr>
    <tr>
      <td align="center"><strong>1.46 → 0.17</strong><br><sub>Scaled squared Wasserstein distance · 400 particles</sub></td>
      <td align="center"><strong>82% lower</strong><br><sub>Held-out MMD² vs. IID subsampling · Mean over three seeds</sub></td>
    </tr>
    <tr>
      <td align="center"><a href="docs/experiments.md#density-driven-dynamics">Coulomb flow experiment</a></td>
      <td align="center"><a href="docs/sample_lbfgs.md">L-BFGS benchmark and comparison plot</a></td>
    </tr>
  </tbody>
</table>

## Overview

How can a finite set of particles represent a probability distribution? When the target density is known, Coulomb dynamics evolve the particles toward it. When only samples are available, direct kernel optimization fits a smaller set of equally weighted particles. The sample-driven experiment compresses 4,096 target draws into 400 representative points.

## Mathematical framework

In the density-driven model, the empirical measure $\mu_N$ interacts with the target density $\pi$ through a periodic Coulomb kernel $K$. The particles evolve according to

```math
\mathrm{d}X_i(t) =
-\bigl[\nabla K * (\mu_N(t)-\pi)\bigr]\bigl(X_i(t)\bigr)\,\mathrm{d}t
+ \sqrt{2\tau}\,\mathrm{d}B_i(t).
```

Here $\tau$ controls the thermal noise and the $B_i$ are independent Brownian motions. For the untruncated Coulomb kernel, the particle self-interaction is omitted. The [mathematical model](docs/model.md) introduces the mean-field PDE, covariance predictions, and the sample-only objective.

## Research findings

- **Distribution approximation.** L-BFGS reduced held-out MMD² and squared transport cost against an equal-size IID subsample in all three runs of a synthetic benchmark. [Sample-only benchmark](docs/sample_lbfgs.md)
- **Finite-particle fluctuations.** An ensemble of particle simulations tests how well a linearized mean-field model predicts fluctuations in Fourier coefficients. [Fluctuation experiment](docs/experiments.md#finite-particle-fluctuations)
- **Low-temperature equilibrium.** A finite Fourier cutoff constrains which target coefficients are matched. Bias can persist outside that band as the temperature approaches zero. [Stationary states](docs/stationary.md)

## Getting started

```bash
python -m pip install -e .
```

The `coulomb_flow` package requires Python 3.10+ and NumPy. The [quick start](docs/usage.md) runs a small particle and mean-field simulation, saves the results, and evaluates their covariance in a separate process.

## Documentation

- [Mathematical model](docs/model.md) · Particle dynamics, mean-field equation, and fluctuations
- [Numerical methods](docs/methods.md) · Force evaluation, time integration, and accuracy checks
- [Experiments](docs/experiments.md) · Results, interpretation, and reproduction commands
- [Usage and API](docs/usage.md) · Installation, runnable examples, and entry points
