# Stationary states and low-temperature limits

[Project overview](../README.md) · [Mathematical model](model.md) · [Numerical methods](methods.md)

If the mean-field equation runs for a long time, does its density approach the prescribed target? In the finite-Fourier Coulomb model the answer depends on the temperature and on which Fourier modes the interaction can see. Cooling improves the match on those active modes, while a bias can persist on the inactive modes.

## Equilibrium at positive temperature

At a fixed temperature $\tau>0$, a smooth positive equilibrium $\rho_\infty$ has zero flux. The diffusion balances the interaction drift, giving

```math
K\ast(\rho_\infty-\pi)+\tau\log\rho_\infty
=\text{constant}.
```

Write $\rho_\infty=e^\phi/Z$, with $Z$ chosen so that the mass is one. With $\lambda_k=4\pi^2\lVert k\rVert_2^2$ and $\widehat K_k=\chi_k/\lambda_k$, the equation on every nonzero mode becomes

```math
\chi_k\bigl(\widehat\rho_{\infty,k}-\widehat\pi_k\bigr)
+\tau\lambda_k\widehat\phi_k=0.
```

An **active mode** has $\chi_k>0$. On any other nonzero mode the equation forces the coefficient of $\phi$ to vanish. Thus the logarithm of the equilibrium, up to an additive constant, is specified by finitely many coefficients. The density itself can have higher modes because exponentiating a Fourier polynomial creates new frequencies.

## What survives as the temperature goes to zero?

For a strictly positive target and a fixed active band, the positive-temperature equilibria approach the maximum-entropy density that matches the target's active Fourier coefficients. The interaction energy is minimized by matching those coefficients. The entropy term in the free energy selects one density among all the matches as the temperature tends to zero. The logarithm of the selected density stays in the finite active band up to its constant. The coefficients of $\phi$ therefore stay bounded as $\tau\downarrow0$, and for each active mode the equilibrium equation gives

```math
\widehat\rho_{\infty,k}-\widehat\pi_k
=-\frac{\tau\lambda_k}{\chi_k}\widehat\phi_k
=O(\tau).
```

If the logarithm of the target itself has modes outside that band, the limiting equilibrium differs from the target. This is a bias of the finite-Fourier interaction. Changing the numerical FFT grid does not remove it. At exactly zero temperature, every density with the target's active coefficients is stationary, so a zero-temperature calculation alone does not select an equilibrium.

For the `pi1` target with cutoff 6, lowering the temperature from $10^{-6}$ to $10^{-7}$ reduced the largest active-mode error by a factor of about 10. The largest measured off-band coefficient error stayed near $4.3\times10^{-6}$. The [stationary-state tests](../tests/test_stationary.py) check both effects.

## Discrete solver and verification

`solve_stationary` uses damped Newton iterations on the Fourier coefficients of $\phi$ for a positive temperature and a finite-Fourier interaction. The Newton residual on each active mode and its analytic derivative are

```math
\begin{aligned}
G_k(\phi)&=\widehat\rho_{\infty,k}-\widehat\pi_k+
\frac{\tau\lambda_k}{\chi_k}\widehat\phi_k,\\
J_{km}&=\widehat\rho_{\infty,k-m}
-\widehat\rho_{\infty,k}\widehat\rho_{\infty,-m}
+\frac{\tau\lambda_k}{\chi_k}\delta_{km}.
\end{aligned}
```

An FFT grid evaluates the coefficients of the normalized exponential. The solver reevaluates the density on a doubled grid to measure the grid sensitivity. `StationaryState` stores the coefficients of $\phi$, which specify the density at any resolution, as well as density coefficients on the requested storage band.

With `pi1`, cutoff 12, and the default taper, the reported zero-flux residual was about $4\times10^{-17}$ after four Newton iterations. Doubling the FFT grid from 64 to 128 changed stored coefficients by about the same amount. A separate mean-field time integration approached the Newton equilibrium from two initial densities. These checks address the numerical solve. The off-band discrepancy at low temperature measures the equilibrium's distance from the prescribed target.

[Run the solver](usage.md) · [Stationary solver source](../src/coulomb_flow/solvers/stationary.py)
