# Numerical methods

[Project overview](../README.md) · [Mathematical model](model.md) · [Usage](usage.md)

The particle solver repeatedly evaluates a force and advances the positions. The mean-field and fluctuation solvers work with Fourier coefficients. Their numerical settings control the cost and accuracy of those approximations.

## Evaluate the particle force

Choose the interaction first, then its force backend.

| Interaction | Backend | How it evaluates the force |
| --- | --- | --- |
| Finite-Fourier Coulomb | `spectral` | Directly sums the force over the active Fourier modes. |
| Finite-Fourier Coulomb | `nufft` | Uses a nonuniform FFT to evaluate the same Fourier model at particle positions, to a specified tolerance. |
| Untruncated periodic Riesz, including Coulomb | `ewald` | Splits the force into a short-range real-space sum and a rapidly decaying Fourier sum. |

The finite-Fourier cutoff specifies the model. The NUFFT tolerance and the Ewald splitting and tail settings specify the calculation. The untruncated particle animation uses the Coulomb case `RieszInteraction(1)` with `ewald`.

[Force implementation](../src/coulomb_flow/solvers/forces.py) · [Independent force checks](../tests/test_ewald.py)

## Advance the particle positions

Euler–Maruyama and Heun use fixed time steps. At zero temperature, adaptive Dormand–Prince 5(4), selected with `integrator="dopri5"`, can adjust its step to resolve close particle encounters. For a fixed step on a singular interaction, the solver checks the proposed drift displacement against the nearest-pair distance. A triggered check means the time step needs refinement.

When checking stochastic time-step error, compare runs built from the same Brownian path. The `noise_substeps` setting lets a coarse increment be assembled from the increments of a fine run. Differences between the paths then measure the effect of the step size directly.

[Time stepping implementation](../src/coulomb_flow/solvers/particles.py) · [Refinement checks](../tests/test_numerics.py)

## Solve the mean-field equation and predict fluctuations

The mean-field solver uses a periodic FFT grid. It computes spatial derivatives in Fourier space, forms the nonlinear flux by multiplying fields on the grid, and applies two-thirds dealiasing. An integrating-factor Runge–Kutta scheme of order four handles diffusion through its exact Fourier decay factors. The solver retains the constant mode at unit mass and records a check on negative density.

The covariance calculation linearizes around the stored mean-field trajectory and integrates the resulting matrix equation. Its computation band controls how many coupled modes enter the prediction. The returned covariance may store a smaller band for comparison with the particle runs. Save mean-field states at the covariance step's half-step times to supply the Runge–Kutta stages directly.

For an equilibrium calculation at positive temperature, the [stationary solver](stationary.md) uses the zero-flux equation to find the limiting density with a finite Newton solve.

[Mean-field solver](../src/coulomb_flow/solvers/meanfield.py) · [Covariance solver](../src/coulomb_flow/solvers/linearized.py)

## Fit a cloud directly from samples

The [sample-only optimizer](sample_lbfgs.md) precomputes empirical Fourier coefficients from the training samples. L-BFGS adjusts particle positions using the analytic gradient of the finite-band MMD objective. The objective is periodic in each coordinate, so the line search can use unwrapped positions and the result can be mapped back into the unit square for evaluation.

## Evaluate saved results

The solver stores trajectories, Fourier modes, and covariance predictions. The evaluators read these records to compare particle runs with the density or fluctuation prediction. They can compute squared kernel discrepancies with a bound for the omitted Fourier modes, and can compute semi-discrete squared Wasserstein distance for the supported cosine-product target when positions are stored.

The two metrics answer different questions. Kernel discrepancy weights disagreements in Fourier coefficients. Wasserstein distance measures the transportation needed to match the masses.

[Kernel metrics](../src/coulomb_flow/evaluation/metrics.py) · [Transport cost](../src/coulomb_flow/evaluation/transport.py)
