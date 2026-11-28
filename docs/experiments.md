# Experiments

[Back to the README](../README.md)

The experiments ask how well a small, equally weighted particle cloud represents a target distribution and how much runs of a particle system vary. All examples run on the two-dimensional unit torus, a square with periodic boundaries. [Mathematical model](model.md)

## Density-driven dynamics

**Question.** How close can particles started from the uniform distribution get to a prescribed density under Coulomb dynamics?

The target density is $1+0.8\cos(2\pi x)\cos(2\pi y)$. In this run, 400 particles follow the untruncated periodic Coulomb force at zero temperature. The solver uses Ewald summation and adaptive Dormand–Prince stepping. The animation tracks $N W_2^2$, the squared transport cost to the known density multiplied by the number of particles. It falls from **1.46 to 0.17** by the end of this single run. This measures the quality of that trajectory's particle approximation. [Animation](figures/coulomb_flow.gif) · [Numerical methods](methods.md)

Run from the repository root. The first command installs the numerical and rendering extras. The compute stage saves the trajectory and transport costs, and the render stage builds the GIF from those files.

```bash
python -m pip install -e '.[ewald,transport,figure]'
python examples/readme_figure.py compute
python examples/readme_figure.py render
```

## Sample-driven optimization

**Question.** Can 400 fitted particles represent a target better than 400 randomly selected target samples?

An L-BFGS optimizer fits the particle locations to 4,096 target samples. Across three seeds on the synthetic benchmark, the fit reduced mean MMD² on independently drawn test samples by **82%** relative to the equal-size IID subsample. The means were $4.19\times10^{-4}$ and $7.40\times10^{-5}$. The transport cost to the known density also decreased for each seed. The benchmark tests one target density and one discrepancy kernel. [Objective, paired results, and reproduction](sample_lbfgs.md)

The density-driven run uses a prescribed density and evolves particles in time. The sample-driven run fits a particle cloud by minimizing a discrepancy against an empirical target. Its animation shows optimizer iterations. Both runs start from uniform draws and report different metrics.

## Finite-particle fluctuations

**Question.** Does a covariance prediction from the mean-field equation have the right scale and structure for a finite particle system?

The pilot simulates 32 independent systems of 128 particles at positive temperature using a finite-Fourier Coulomb kernel. At each saved time, it centers the particle Fourier coefficients by the mean-field solution and compares the covariance across runs with the covariance obtained by linearizing the PDE. Dividing entrywise residuals by their estimated standard errors makes it possible to compare discrepancies across modes.

Taking the median over nonzero output times, the root mean square of these standardized residuals was **1.18** for diagonal entries and **1.08** for off-diagonal entries. Differences therefore had a scale comparable to the estimated sampling error in this pilot. The experiment uses one particle count, so it estimates no scaling rate in particle number. [Fluctuation model](model.md)

The compute command generates the pilot's inputs from scratch. The evaluation command reads those saved files and writes the covariance comparison, bootstrap tables and `report.md`.

```bash
python examples/stageA_pilot_compute.py --out runs/stageA_pilot
python examples/stageA_pilot_evaluate.py --run runs/stageA_pilot
```

## Low-temperature equilibrium

**Question.** Which features of the target are reproduced by a finite-Fourier model at equilibrium as the noise vanishes?

In the low-temperature limit, the equilibrium matches the target on the interaction's active Fourier modes under the conditions described in the stationary-state analysis. Fourier coefficients on the other modes may retain a bias. [Stationary states and low-temperature limits](stationary.md)
