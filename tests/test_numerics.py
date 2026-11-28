"""Numerical error controls: adaptive stepping, collision guard, paired
Brownian refinement, storage precision, interpolation and positivity refusals."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from coulomb_flow.evaluation.convergence import (  # noqa: E402
    meanfield_refinement_rows,
    particle_refinement_rows,
    reference_adequacy_rows,
)
from coulomb_flow.model import Interaction, Model, RieszInteraction, band4, pi1, uniform  # noqa: E402
from coulomb_flow.solvers import (  # noqa: E402
    CovarianceConfig,
    CovarianceSolver,
    MeanFieldConfig,
    ParticleConfig,
    StepSizeError,
    simulate_particles,
    solve_meanfield,
)

HAVE_EWALD = all(importlib.util.find_spec(m) is not None for m in ("finufft", "scipy"))
SMALL = Interaction(force_cutoff=6)


def torus_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    d -= np.round(d)
    return np.sqrt(np.sum(d * d, axis=-1))


class AdaptiveStepTests(unittest.TestCase):
    def test_dopri5_matches_fine_heun_and_tightens_with_tolerance(self) -> None:
        model = Model(pi1(), band4(), SMALL, tau=0.0)
        common = dict(horizon=0.5, output_dt=0.25, store_positions=True)
        heun = simulate_particles(model, 40, range(2), ParticleConfig(dt=0.0005, integrator="heun", **common))
        loose = simulate_particles(model, 40, range(2), ParticleConfig(integrator="dopri5", rtol=1e-5, atol=1e-8, **common))
        tight = simulate_particles(model, 40, range(2), ParticleConfig(integrator="dopri5", rtol=1e-10, atol=1e-13, **common))
        np.testing.assert_allclose(tight.times, heun.times)
        error_loose = float(np.max(torus_distance(loose.positions, tight.positions)))
        error_heun = float(np.max(torus_distance(heun.positions, tight.positions)))
        self.assertLess(error_loose, 1e-5)
        self.assertLess(error_heun, 1e-6)  # Heun at dt=5e-4 is O(dt^2)
        self.assertGreater(tight.solver["steps"], loose.solver["steps"])

    def test_dopri5_refuses_stochastic_model(self) -> None:
        model = Model(pi1(), band4(), SMALL, tau=0.01)
        with self.assertRaisesRegex(ValueError, "tau = 0"):
            simulate_particles(model, 8, range(1), ParticleConfig(integrator="dopri5", horizon=0.1, output_dt=0.1))


@unittest.skipUnless(HAVE_EWALD, "finufft/scipy not installed")
class CollisionGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = Model(pi1(), uniform(), RieszInteraction(1.0), tau=0.0)
        points = np.random.default_rng(0).random((1, 160, 2))
        points[0, 1] = points[0, 0] + np.array([2e-4, 0.0])  # one very close pair
        self.points = points
        self.common = dict(horizon=0.02, output_dt=0.02, force_backend="ewald", store_positions=True)

    def test_fixed_step_refuses_unresolved_close_pair(self) -> None:
        with self.assertRaisesRegex(StepSizeError, "smallest pair distance"):
            simulate_particles(self.model, 160, range(1), ParticleConfig(dt=0.01, integrator="heun", **self.common), initial_positions=self.points)

    def test_adaptive_step_resolves_it(self) -> None:
        traj = simulate_particles(self.model, 160, range(1), ParticleConfig(integrator="dopri5", **self.common), initial_positions=self.points)
        separation = torus_distance(traj.positions[0, -1, 0], traj.positions[0, -1, 1])
        self.assertGreater(float(separation), 10 * 2e-4)  # the pair repelled
        self.assertLess(traj.solver["min_step"], 1e-4)  # by taking small steps at first
        self.assertAlmostEqual(traj.diagnostics[0]["min_pair_distance"], 2e-4, delta=1e-6)

    def test_guard_can_be_disabled_explicitly(self) -> None:
        traj = simulate_particles(
            self.model, 160, range(1), ParticleConfig(dt=0.01, integrator="heun", collision_guard=0.0, **self.common), initial_positions=self.points
        )
        self.assertGreater(traj.solver["max_drift_over_min_pair"], 0.5)  # recorded, not hidden


class BrownianPairingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = Model(pi1(), band4(), SMALL, tau=0.05)
        self.common = dict(horizon=0.4, output_dt=0.2)

    def run_with(self, dt: float, substeps: int):
        return simulate_particles(self.model, 48, range(4), ParticleConfig(dt=dt, noise_substeps=substeps, **self.common))

    def test_paired_refinement_measures_strong_error(self) -> None:
        fine = self.run_with(0.0025, 1)
        e1 = particle_refinement_rows(self.run_with(0.01, 4), fine)[-1]["rms_eta_change"]
        e2 = particle_refinement_rows(self.run_with(0.005, 2), fine)[-1]["rms_eta_change"]
        # Additive noise: Euler-Maruyama is strong order 1.  Against the finest path the
        # error ratio lies between sqrt(0.01^2-0.0025^2)/sqrt(0.005^2-0.0025^2) = 2.24
        # (martingale part) and (0.01-0.0025)/(0.005-0.0025) = 3 (drift part).
        self.assertGreater(e1 / e2, 1.9)
        self.assertLess(e1 / e2, 3.3)
        # The same step sizes on a *different* Brownian path differ at the O(1)
        # fluctuation scale, so only the paired comparison isolates the dt error.
        unpaired = self.run_with(0.005, 1)
        scale = np.sqrt(fine.N)
        index = [int(np.argmin(np.abs(fine.times - t))) for t in unpaired.times]
        unpaired_rms = float(np.sqrt(np.mean((scale * np.abs(unpaired.mu_hat - fine.mu_hat[:, index])[:, -1]) ** 2)))
        self.assertLess(e2, 0.1 * unpaired_rms)

    def test_unpaired_runs_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "Brownian path"):
            particle_refinement_rows(self.run_with(0.005, 1), self.run_with(0.0025, 1))

    def test_default_substep_is_unchanged(self) -> None:
        a = self.run_with(0.005, 1)
        self.assertEqual(a.mu_hat.dtype, np.complex128)
        b = simulate_particles(self.model, 48, range(4), ParticleConfig(dt=0.005, record_dtype="complex64", **self.common))
        self.assertEqual(b.mu_hat.dtype, np.complex64)
        np.testing.assert_array_equal(a.mu_hat.astype(np.complex64), b.mu_hat)


class ReferenceControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = Model(pi1(), band4(), SMALL, tau=0.05)

    def meanfield(self, dt: float, grid: int = 32, **extra):
        return solve_meanfield(self.model, MeanFieldConfig(grid=grid, dt=dt, store_dt=dt, horizon=0.2, store_band=8, **extra))

    def test_covariance_refuses_silent_interpolation(self) -> None:
        coarse = self.meanfield(0.005)
        config = CovarianceConfig(computation_band=4, record_band=2, dt=0.005)
        with self.assertRaisesRegex(ValueError, "interpolated linearly"):
            CovarianceSolver(self.model, coarse, config)
        allowed = CovarianceSolver(self.model, coarse, CovarianceConfig(computation_band=4, record_band=2, dt=0.005, allow_interpolation=True)).solve()
        self.assertTrue(allowed.solver["meanfield_interpolated"])
        exact = CovarianceSolver(self.model, self.meanfield(0.0025), config).solve()
        self.assertFalse(exact.solver["meanfield_interpolated"])
        # The interpolation error is real and measurable.
        self.assertGreater(float(np.max(np.abs(allowed.covariance - exact.covariance))), 1e-9)

    def test_meanfield_refinement_and_reference_adequacy(self) -> None:
        coarse, fine = self.meanfield(0.005), self.meanfield(0.0025, grid=64)
        rows = meanfield_refinement_rows(coarse, fine)
        self.assertEqual(len(rows), len(coarse.times))
        self.assertLess(max(r["max_abs_rho_hat_change"] for r in rows), 1e-8)
        particles = simulate_particles(self.model, 64, range(8), ParticleConfig(dt=0.005, horizon=0.2, output_dt=0.1, record_band=2))
        adequacy = reference_adequacy_rows(particles, coarse, fine)
        self.assertLess(max(r["ratio"] for r in adequacy), 1e-5)

    def test_negative_density_is_refused(self) -> None:
        # Force the check: any density has negative mass >= 0 > -1.
        with self.assertRaisesRegex(FloatingPointError, "under-resolves"):
            self.meanfield(0.005, max_negative_mass=-1.0)


if __name__ == "__main__":
    unittest.main()
