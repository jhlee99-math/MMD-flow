# Mathematical model

[Project overview](../README.md) · [Numerical methods](methods.md)

How well can a finite cloud of points represent a probability distribution? In this project, the points live on the unit two-torus, the square $[0,1)^2$ with opposite edges identified. A cloud represents a distribution by placing equal mass at every point. The project studies how that distribution evolves and how well it approximates a target.

## From particles to a density

Let $X_i(t)$ be the position of particle $i$. Their empirical measure and dynamics are

```math
\begin{aligned}
\mu_N(t) &= \frac{1}{N}\sum_{i=1}^N \delta_{X_i(t)},\\
dX_i(t) &=
-\bigl[\nabla K\ast(\mu_N(t)-\pi)\bigr]\bigl(X_i(t)\bigr)\,dt
+\sqrt{2\tau}\,dB_i(t).
\end{aligned}
```

Here $\pi$ is a prescribed target density, $K$ is the periodic interaction kernel, and the $B_i$ are independent Brownian motions. The drift uses the difference between the current particle distribution and the target. The particle's self-interaction is omitted when evaluating the drift. The temperature $\tau$ controls the noise. At $\tau=0$, the positions evolve deterministically given their starting points.

The mean-field equation describes the density $\rho_t$ in the large-particle limit. It replaces the empirical measure in the drift by the evolving density, with diffusion contributed by the particle noise.

```math
\partial_t\rho_t
=\nabla\cdot\bigl(\rho_t\,\nabla K\ast(\rho_t-\pi)\bigr)
+\tau\Delta\rho_t.
```

Both the particles and the PDE start from the same prescribed initial law. The PDE provides a reference for the particle approximation and a way to examine long-time behavior. See the [low-temperature equilibrium](stationary.md) for an example where the long-time density can retain a bias relative to the target.

## Two Coulomb interactions

For a nonzero Fourier mode $k\in\mathbb Z^2$, write $\lambda_k=4\pi^2\lVert k\rVert_2^2$. The constant mode of the interaction is zero.

- **Finite-Fourier Coulomb.** The kernel coefficient is $\widehat K_k=\chi_k/\lambda_k$. A cutoff and an optional taper set the multiplier $\chi_k$ and determine which modes exert a force. This is the model implemented by `Interaction` and used by the mean-field, covariance, and stationary solvers.
- **Untruncated Coulomb.** The kernel coefficient is $\widehat K_k=1/\lambda_k$ on every nonzero mode. The density-driven animation uses this singular interaction, implemented as `RieszInteraction(1)`, with Ewald force evaluation.

Changing the finite-Fourier cutoff changes the interaction. Increasing a solver's grid or computation band refines the approximation of the chosen interaction.

## Fluctuations around the mean field

The density explains the average evolution. The fluctuation calculation asks how individual particle runs vary around it. For each recorded Fourier mode, the solver compares the particle coefficient with the corresponding PDE coefficient and rescales the difference by $\sqrt N$.

```math
\eta_{N,k}(t)=\sqrt N\bigl(\widehat{\mu_N}_k(t)-\widehat\rho_k(t)\bigr).
```

Linearizing the PDE about $\rho_t$ gives a drift matrix $L_t$ on a finite computation band. The resulting covariance prediction evolves from the covariance of independently sampled initial positions.

```math
\frac{dC_t}{dt}=L_t C_t+C_t L_t^*+Q_t.
```

The rate $Q_t$ comes from the Brownian noise. At zero temperature it vanishes, while variation from the sampled initial positions can still propagate through the dynamics. The [fluctuation experiment](experiments.md) compares this prediction with covariance measured across independent particle runs.

## When the target is available only as samples

With a prescribed density, the particle flow can evaluate the target contribution to the force from its Fourier coefficients. With samples, the direct optimization example estimates the target coefficients from the sample cloud and minimizes a weighted squared discrepancy against them. The weights define a Bessel kernel for the maximum mean discrepancy (MMD). The optimizer returns a representative cloud and its iterations track progress toward the sample objective.

The [sample-only experiment](sample_lbfgs.md) gives the objective, the independent holdout comparison, and a reproduction command.
