# Usage and API

[Back to the README](../README.md) · [Mathematical model](model.md) · [Experiments](experiments.md)

## Install

From the repository root, install the core package with Python 3.10 or newer. The example below uses only NumPy at runtime.

```bash
python -m pip install -e .
```

An existing environment with NumPy can run the example from the repository root with `PYTHONPATH=src`. For additional features, install the corresponding extra.

| Extra | Enables |
| --- | --- |
| `ewald` | The untruncated Ewald force and the NUFFT backend for finite-Fourier forces |
| `transport` | Semi-discrete transport cost for the cosine-product target and the sample-only benchmark |
| `figure` | Rendering the two animations and the paired comparison figure |

For example, `python -m pip install -e '.[ewald,transport,figure]'` installs the dependencies for both animated experiments.

## Run a first covariance comparison

This example compares fluctuations in a finite particle system with a prediction from the linearized mean-field equation. It simulates 32 independent systems of 128 particles and stores the sampled Fourier coefficients. The evaluation step compares their covariance with the saved prediction. Run both files in the same working directory using separate Python processes.

### 1. Simulate, solve, and save

Save this example as `compute.py` and run `python compute.py`. It solves the mean-field equation, computes the predicted covariance, and saves the replicated particle trajectories as Fourier modes.

```python
from coulomb_flow.model import Interaction, Model, band4, pi1
from coulomb_flow.solvers import (
    CovarianceConfig, MeanFieldConfig, ParticleConfig,
    simulate_particles, solve_covariance, solve_meanfield,
)

model = Model(target=pi1(), initial=band4(), interaction=Interaction(force_cutoff=12), tau=0.01)

meanfield = solve_meanfield(model, MeanFieldConfig(horizon=0.5, dt=0.0025, store_dt=0.0025))
prediction = solve_covariance(model, meanfield, CovarianceConfig(computation_band=8, dt=0.005))
particles = simulate_particles(model, 128, range(32), ParticleConfig(horizon=0.5, dt=0.005))

meanfield.save("quickstart/meanfield.npz")
prediction.save("quickstart/covariance.npz")
particles.save("quickstart/particles.npz")
```

### 2. Evaluate the saved files

Save this example as `evaluate.py` and run `python evaluate.py`. It needs the three saved files from Step 1. The output gives summaries of the covariance differences in units of estimated sampling standard error. The assertion checks that evaluating the saved files stays independent of the solver package.

```python
import sys
from coulomb_flow.evaluation.fluctuations import compare_equal_time, pooled_z_summary
from coulomb_flow.trajectory import CovariancePrediction, MeanFieldTrajectory, ParticleModeTrajectory

comparison = compare_equal_time(
    ParticleModeTrajectory.load("quickstart/particles.npz"),
    MeanFieldTrajectory.load("quickstart/meanfield.npz"),
    CovariancePrediction.load("quickstart/covariance.npz"),
)
print(pooled_z_summary(comparison.rows))
assert not any(name.startswith("coulomb_flow.solvers") for name in sys.modules)
```

## API entry points

Start with a `Model` from `coulomb_flow.model`. It specifies the target, initial density, interaction, and temperature. Each solver takes its own numerical configuration.

| Task | Entry point |
| --- | --- |
| Simulate particles | `coulomb_flow.solvers.simulate_particles` with `ParticleConfig` |
| Solve the mean-field equation | `coulomb_flow.solvers.solve_meanfield` with `MeanFieldConfig` |
| Predict fluctuation covariances | `coulomb_flow.solvers.solve_covariance` with a stored mean-field trajectory and `CovarianceConfig` |
| Compute a stationary state | `coulomb_flow.solvers.solve_stationary` with `StationaryConfig` for a finite-Fourier model at positive temperature |
| Compare empirical and predicted covariance | `coulomb_flow.evaluation.fluctuations.compare_equal_time` |
| Measure squared kernel discrepancy | `coulomb_flow.evaluation.metrics.mmd_squared_to_target` |
| Measure squared transport cost | `coulomb_flow.evaluation.transport.semidiscrete_w2_squared` for the supported cosine-product target |

Particle runs store Fourier modes by default. To compute transport costs from a trajectory, set `store_positions=True` on `ParticleConfig` before simulating. To compare solver outputs, use the same model when producing the input files. [Force backends and numerical settings](methods.md)

## Find the code

| Path | Role |
| --- | --- |
| [`src/coulomb_flow/model`](../src/coulomb_flow/model/) | Target densities, Fourier conventions and interactions |
| [`src/coulomb_flow/solvers`](../src/coulomb_flow/solvers/) | Particle, mean-field, covariance and stationary solvers |
| [`src/coulomb_flow/trajectory.py`](../src/coulomb_flow/trajectory.py) | Saved result types and model metadata |
| [`src/coulomb_flow/evaluation`](../src/coulomb_flow/evaluation/) | Metrics, fluctuation comparisons and error checks |
| [`examples`](../examples/) | Complete compute and evaluation workflows |
| [`tests`](../tests/) | Numerical, API and documentation checks |

See the [experiment guide](experiments.md) for reproduction commands with inputs generated from scratch.
