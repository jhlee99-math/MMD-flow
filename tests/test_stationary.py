"""Stationary mean-field density rho_infinity (direct Newton solve)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from coulomb_flow.evaluation.metrics import NegativeSobolev, error_decomposition_squared  # noqa: E402
from coulomb_flow.model import Interaction, Model, RieszInteraction, band4, pi1, uniform  # noqa: E402
from coulomb_flow.solvers import (  # noqa: E402
    MeanFieldConfig,
    ParticleConfig,
    StationaryConfig,
    simulate_particles,
    solve_meanfield,
    solve_stationary,
)
from coulomb_flow.trajectory import StationaryState  # noqa: E402

SMALL = Interaction(force_cutoff=6)


def rho_values(state: StationaryState, grid: int) -> np.ndarray:
    field = np.zeros((grid, grid), dtype=np.complex128)
    field[state.phi_modes[:, 0] % grid, state.phi_modes[:, 1] % grid] = state.phi_hat
    phi = np.fft.ifft2(field * grid * grid).real
    weight = np.exp(phi - phi.max())
    return weight / weight.mean()


class StationaryTests(unittest.TestCase):
    def test_converges_to_solver_precision(self) -> None:
        state = solve_stationary(Model(pi1(), pi1(), Interaction(force_cutoff=12), tau=0.01))
        self.assertLess(state.solver["max_abs_scaled_residual"], 1e-13)
        self.assertLess(state.solver["max_abs_identity_residual"], 1e-13)
        self.assertLess(state.solver["grid_refinement_change"], 1e-14)
        self.assertEqual(state.solver["phi_imaginary"], 0.0)
        self.assertGreater(state.solver["min_rho"], 0.0)
        self.assertAlmostEqual(complex(state.at(np.array([[0, 0]]))[0]), 1.0, places=14)

    def test_pde_time_stepping_converges_to_rho_infinity(self) -> None:
        """Independent check: the mean-field PDE reaches the Newton fixed point from two initial laws."""
        for initial in (pi1(), band4()):
            model = Model(pi1(), initial, SMALL, tau=0.05)
            state = solve_stationary(model, StationaryConfig(store_band=8))
            meanfield = solve_meanfield(model, MeanFieldConfig(grid=32, dt=0.005, store_dt=1.0, horizon=12.0, store_band=8))
            error = [float(np.max(np.abs(meanfield.rho_hat[i] - state.at(meanfield.modes)))) for i in range(len(meanfield.times))]
            self.assertLess(error[-1], 1e-9, initial.name)
            self.assertLess(error[-1], 1e-4 * error[2])

    def test_uniform_target_is_its_own_stationary_state(self) -> None:
        state = solve_stationary(Model(uniform(), uniform(), SMALL, tau=0.1))
        self.assertLess(float(np.max(np.abs(state.phi_hat))), 1e-15)
        nonzero = np.any(state.modes != 0, axis=1)
        self.assertLess(float(np.max(np.abs(state.rho_hat[nonzero]))), 1e-15)

    def test_small_tau_limit_is_entropy_selected_not_pi(self) -> None:
        """On active modes rho_inf - pi = O(tau); off them it tends to a nonzero limit.

        As tau -> 0+, rho_inf -> exp(phi_0)/Z with phi_0 band-limited and
        matching pi on the active modes.  That is not pi unless log pi is
        band-limited (for pi1 it is not).
        """
        active = {tuple(int(v) for v in m) for m in SMALL.active_modes()[0]}

        def bias(tau: float):
            state = solve_stationary(Model(pi1(), pi1(), SMALL, tau=tau))
            on = np.array([tuple(int(v) for v in m) in active for m in state.modes])
            nonzero = np.any(state.modes != 0, axis=1)
            d = np.abs(state.rho_hat - state.pi_hat)
            return float(d[on].max()), float(d[~on & nonzero].max())

        a6, i6 = bias(1e-6)
        a7, i7 = bias(1e-7)
        self.assertAlmostEqual(a6 / a7, 10.0, delta=0.01)  # linear in tau on active modes
        self.assertGreater(i7, 1e-6)  # does not vanish off the active band
        self.assertLess(abs(i6 - i7) / i7, 0.02)  # and has converged to its limit

    def test_refusals(self) -> None:
        with self.assertRaisesRegex(ValueError, "no unique stationary state"):
            solve_stationary(Model(pi1(), pi1(), SMALL, tau=0.0))
        with self.assertRaisesRegex(TypeError, "finite-Fourier"):
            solve_stationary(Model(pi1(), pi1(), RieszInteraction(1.0), tau=0.01))

    def test_round_trip(self) -> None:
        state = solve_stationary(Model(pi1(), band4(), SMALL, tau=0.05))
        with tempfile.TemporaryDirectory() as d:
            state.save(Path(d) / "s.npz")
            back = StationaryState.load(Path(d) / "s.npz")
        np.testing.assert_array_equal(back.rho_hat, state.rho_hat)
        np.testing.assert_array_equal(back.phi_hat, state.phi_hat)
        self.assertEqual(back.model_id, state.model_id)


class DecompositionWithStationaryTests(unittest.TestCase):
    def test_three_term_decomposition(self) -> None:
        model = Model(pi1(), band4(), SMALL, tau=0.05)
        particles = simulate_particles(model, 64, range(3), ParticleConfig(dt=0.01, horizon=2.0, output_dt=0.5))
        meanfield = solve_meanfield(model, MeanFieldConfig(grid=32, dt=0.01, store_dt=0.01, horizon=2.0, store_band=8))
        state = solve_stationary(model, StationaryConfig(store_band=8))
        rows = error_decomposition_squared(particles, meanfield, NegativeSobolev(1.5), stationary=state)
        self.assertEqual(len({r["stationary_bias_squared"] for r in rows}), 1)  # constant in time
        self.assertGreater(rows[0]["stationary_bias_squared"], 0.0)
        for r in rows:
            parts = [math.sqrt(r[f"{k}_squared"]) for k in ("particle", "relaxation", "stationary_bias")]
            self.assertLessEqual(math.sqrt(r["total_squared"]), sum(parts) + 1e-12)
        relaxation = [r["relaxation_squared"] for r in rows if r["seed"] == 0]
        self.assertLess(relaxation[-1], 1e-2 * relaxation[0])

    def test_stationary_of_another_model_is_refused(self) -> None:
        from coulomb_flow.trajectory import IncompatibleResultsError

        model = Model(pi1(), band4(), SMALL, tau=0.05)
        particles = simulate_particles(model, 16, range(2), ParticleConfig(dt=0.01, horizon=0.02, output_dt=0.01))
        meanfield = solve_meanfield(model, MeanFieldConfig(grid=32, dt=0.01, store_dt=0.01, horizon=0.02, store_band=8))
        other = solve_stationary(Model(pi1(), band4(), SMALL, tau=0.1), StationaryConfig(store_band=8))
        with self.assertRaises(IncompatibleResultsError):
            error_decomposition_squared(particles, meanfield, NegativeSobolev(1.5), stationary=other)


if __name__ == "__main__":
    unittest.main()
