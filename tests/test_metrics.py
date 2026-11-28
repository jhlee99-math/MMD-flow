"""Evaluation metrics: definitions, tail bounds, and baselines."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from coulomb_flow.evaluation.metrics import (  # noqa: E402
    BesselPotential,
    GaussianKernel,
    NegativeSobolev,
    centered_grid,
    density_grid,
    empirical_grid,
    error_decomposition_squared,
    iid_expected_squared,
    mmd_squared_along_trajectory,
    mmd_squared_to_target,
    squared_discrepancy_on_modes,
)
from coulomb_flow.model import Interaction, Model, band4, pi1, square_modes, uniform  # noqa: E402
from coulomb_flow.solvers import (  # noqa: E402
    MeanFieldConfig,
    ParticleConfig,
    empirical_coefficients,
    rejection_sample,
    simulate_particles,
    solve_meanfield,
)


def rng_points(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n, 2))


class DefinitionTests(unittest.TestCase):
    def test_empirical_grid_matches_solver_convention(self) -> None:
        x = rng_points(50)
        R = 7
        grid = empirical_grid(x, R)
        modes = square_modes(R, include_zero=True)
        np.testing.assert_allclose(grid[modes[:, 0] + R, modes[:, 1] + R], empirical_coefficients(x, modes), atol=1e-13)

    def test_gaussian_mmd_matches_real_space_kernel_sum(self) -> None:
        """Poisson summation: sum_k exp(-2pi^2 s^2 |k|^2) e^{2pi i k z} = sum_n exp(-|z+n|^2/2s^2) / (2 pi s^2)."""
        sigma, N = 0.15, 40
        x = rng_points(N, 1)
        diff = x[:, None, :] - x[None, :, :]
        shifts = np.array([(i, j) for i in range(-3, 4) for j in range(-3, 4)], dtype=float)
        z = diff[:, :, None, :] + shifts[None, None]
        periodic = np.exp(-np.sum(z * z, axis=-1) / (2 * sigma**2)).sum(-1) / (2 * math.pi * sigma**2)
        real_space = periodic.mean() - 1.0  # remove the k = 0 term; target uniform
        fourier = mmd_squared_to_target(x, uniform(), GaussianKernel(sigma))
        self.assertAlmostEqual(fourier.value_squared, real_space, places=11)
        low, high = fourier.distance_bracket
        self.assertLessEqual(low, math.sqrt(real_space) + 1e-12)
        self.assertGreaterEqual(high, math.sqrt(real_space) - 1e-12)

    def test_tail_bounds_are_valid(self) -> None:
        x = rng_points(64, 2)
        for kernel in (NegativeSobolev(1.5), BesselPotential(3.5, 0.2), BesselPotential(1.6, 0.1), GaussianKernel(0.05)):
            for target in (pi1(), band4()):
                small = mmd_squared_to_target(x, target, kernel, radius=8)
                large = mmd_squared_to_target(x, target, kernel, radius=200)
                omitted = large.value_squared - small.value_squared
                self.assertGreaterEqual(omitted, -1e-15)
                self.assertLessEqual(omitted, small.tail_bound_squared, kernel)

    def test_band4_target_outside_band_raises_tail_factor(self) -> None:
        kernel = BesselPotential(3.5, 0.2)
        x = rng_points(16)
        inside = mmd_squared_to_target(x, band4(), kernel, radius=4)
        outside = mmd_squared_to_target(x, band4(), kernel, radius=3)
        self.assertAlmostEqual(inside.tail_bound_squared, kernel.tail_sum_bound(4))
        self.assertAlmostEqual(outside.tail_bound_squared, (1.25) ** 2 * kernel.tail_sum_bound(3))

    def test_sobolev_s_le_1_is_band_limited_only(self) -> None:
        x = rng_points(32)
        with self.assertRaisesRegex(ValueError, "infinite"):
            mmd_squared_to_target(x, pi1(), NegativeSobolev(1.0))
        result = mmd_squared_to_target(x, pi1(), NegativeSobolev(1.0), radius=12)
        self.assertTrue(result.band_limited)
        self.assertTrue(math.isinf(result.distance_bracket[1]))

    def test_adaptive_radius_meets_requested_width(self) -> None:
        x = rng_points(200, 3)
        result = mmd_squared_to_target(x, pi1(), BesselPotential(3.5, 0.2), relative_width=1e-3, start_radius=8)
        low, high = result.distance_bracket
        self.assertLessEqual(high - low, max(1e-7, 1e-3 * low))

    def test_iid_expectation_matches_monte_carlo(self) -> None:
        kernel, N, reps = BesselPotential(2.5, 0.1), 64, 400
        expected = iid_expected_squared(kernel, pi1(), N)
        samples = rejection_sample(pi1(), N * reps, np.random.default_rng(11)).reshape(reps, N, 2)
        values = [mmd_squared_to_target(x, pi1(), kernel, radius=40).value_squared for x in samples]
        mean, se = float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(reps))
        self.assertLess(abs(mean - expected.value_squared), 4 * se + expected.tail_bound_squared + kernel.tail_sum_bound(40) * 4)

    def test_on_modes_matches_grid(self) -> None:
        x = rng_points(30)
        kernel = NegativeSobolev(1.5)
        R = 6
        modes = square_modes(R)
        diff = empirical_coefficients(x, modes) - pi1().hats(modes)
        self.assertAlmostEqual(
            squared_discrepancy_on_modes(diff, modes, kernel), mmd_squared_to_target(x, pi1(), kernel, radius=R).value_squared, places=13
        )


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = Model(pi1(), band4(), Interaction(force_cutoff=6), tau=0.01)
        config = dict(dt=0.01, horizon=0.2, output_dt=0.1, record_band=3)
        cls.modes_only = simulate_particles(cls.model, 48, range(3), ParticleConfig(**config))
        cls.with_positions = simulate_particles(cls.model, 48, range(3), ParticleConfig(store_positions=True, **config))
        cls.meanfield = solve_meanfield(cls.model, MeanFieldConfig(grid=32, dt=0.01, store_dt=0.01, horizon=0.2, store_band=8))

    def test_mode_only_trajectory_is_band_limited_on_record_band(self) -> None:
        kernel = BesselPotential(3.5, 0.2)
        modes = mmd_squared_along_trajectory(self.modes_only, kernel)
        full = mmd_squared_along_trajectory(self.with_positions, kernel)
        for a, b in zip(modes, full):
            self.assertEqual(a["source"], "recorded_modes")
            self.assertEqual(b["source"], "positions")
            self.assertEqual(a["mmd_radius"], 3)
            # The record-band value is a lower bound, and its bracket contains the full value.
            self.assertLessEqual(a["mmd_squared"], b["mmd_squared"] + 1e-7)
            self.assertLessEqual(b["mmd_distance_lower"], a["mmd_distance_upper"] + 1e-7)

    def test_decomposition_rows_and_triangle_inequality(self) -> None:
        rows = error_decomposition_squared(self.modes_only, self.meanfield, NegativeSobolev(1.5))
        self.assertEqual(len(rows), 3 * len(self.modes_only.times))
        for r in rows:
            total = math.sqrt(r["total_squared"])
            self.assertLessEqual(total, math.sqrt(r["particle_squared"]) + math.sqrt(r["meanfield_to_target_squared"]) + 1e-12)
        # rho_t moves from band4 toward pi1.
        relax = [r["meanfield_to_target_squared"] for r in rows if r["seed"] == 0]
        self.assertLess(relax[-1], relax[0])


if __name__ == "__main__":
    unittest.main()
