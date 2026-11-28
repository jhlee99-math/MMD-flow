"""Behaviour of the stored-result contract on small, fast runs."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coulomb_flow.evaluation.fluctuations import compare_equal_time, compare_two_time  # noqa: E402
from coulomb_flow.model import Interaction, Model, band4, pi1, uniform  # noqa: E402
from coulomb_flow.solvers import (  # noqa: E402
    CovarianceConfig,
    CovarianceSolver,
    MeanFieldConfig,
    ParticleConfig,
    simulate_particles,
    solve_meanfield,
)
from coulomb_flow.trajectory import (  # noqa: E402
    CovariancePrediction,
    IncompatibleResultsError,
    MeanFieldTrajectory,
    MissingPositionsError,
    ParticleModeTrajectory,
    TwoTimePrediction,
)

INTERACTION = Interaction(force_cutoff=6)
MODEL = Model(target=pi1(), initial=band4(), interaction=INTERACTION, tau=0.01)
HORIZON = 0.1


def small_run(model=MODEL, store_positions=False):
    meanfield = solve_meanfield(
        model, MeanFieldConfig(grid=32, dt=0.0025, store_dt=0.0025, horizon=HORIZON, store_band=8)
    )
    solver = CovarianceSolver(
        model,
        meanfield,
        CovarianceConfig(computation_band=4, record_band=2, dt=0.005, output_dt=0.05, anchors=(0.05,)),
    )
    prediction = solver.solve()
    particles = simulate_particles(
        model,
        32,
        range(8),
        ParticleConfig(dt=0.005, horizon=HORIZON, output_dt=0.05, record_band=2, store_positions=store_positions),
    )
    return meanfield, solver, prediction, particles


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meanfield, cls.solver, cls.prediction, cls.particles = small_run()

    def test_round_trip_preserves_arrays_and_identity(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for obj, cls in (
                (self.meanfield, MeanFieldTrajectory),
                (self.prediction, CovariancePrediction),
                (self.particles, ParticleModeTrajectory),
            ):
                path = Path(d) / f"{cls.__name__}.npz"
                obj.save(path)
                back = cls.load(path)
                self.assertEqual(back.model_id, obj.model_id)
                self.assertEqual(back.convention, obj.convention)
                np.testing.assert_array_equal(back.times, obj.times)
            back = CovariancePrediction.load(Path(d) / "CovariancePrediction.npz")
            np.testing.assert_array_equal(back.anchors[0.05], self.prediction.anchors[0.05])

    def test_loading_wrong_type_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mf.npz"
            self.meanfield.save(path)
            with self.assertRaises(TypeError):
                CovariancePrediction.load(path)

    def test_mode_only_trajectory_refuses_position_request(self) -> None:
        self.assertIsNone(self.particles.positions)
        with self.assertRaises(MissingPositionsError):
            self.particles.require_positions()

    def test_positions_are_stored_on_request(self) -> None:
        particles = simulate_particles(
            MODEL, 16, range(2), ParticleConfig(dt=0.005, horizon=0.01, output_dt=0.005, store_positions=True)
        )
        self.assertEqual(particles.require_positions().shape, (2, 3, 16, 2))

    def test_evaluation_rejects_results_from_another_model(self) -> None:
        other = Model(target=uniform(), initial=band4(), interaction=INTERACTION, tau=0.01)
        other_meanfield = solve_meanfield(
            other, MeanFieldConfig(grid=32, dt=0.0025, store_dt=0.0025, horizon=HORIZON, store_band=8)
        )
        with self.assertRaises(IncompatibleResultsError):
            compare_equal_time(self.particles, other_meanfield, self.prediction)

    def test_covariance_solver_rejects_meanfield_of_another_model(self) -> None:
        other = Model(target=pi1(), initial=band4(), interaction=INTERACTION, tau=0.1)
        with self.assertRaises(ValueError):
            CovarianceSolver(other, self.meanfield, CovarianceConfig(computation_band=4, record_band=2))

    def test_covariance_solver_requires_wide_enough_meanfield_band(self) -> None:
        with self.assertRaisesRegex(ValueError, "store_band"):
            CovarianceSolver(MODEL, self.meanfield, CovarianceConfig(computation_band=5, record_band=2))

    def test_evaluation_runs_on_loaded_files(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.meanfield.save(Path(d) / "mf.npz")
            self.prediction.save(Path(d) / "cov.npz")
            self.particles.save(Path(d) / "p.npz")
            direct = compare_equal_time(self.particles, self.meanfield, self.prediction)
            loaded = compare_equal_time(
                ParticleModeTrajectory.load(Path(d) / "p.npz"),
                MeanFieldTrajectory.load(Path(d) / "mf.npz"),
                CovariancePrediction.load(Path(d) / "cov.npz"),
            )
            np.testing.assert_array_equal(direct.estimate.covariance, loaded.estimate.covariance)

    def test_two_time_prediction_starts_at_equal_time_covariance(self) -> None:
        two_time = self.solver.two_time(self.prediction, 0.05)
        anchor_index = int(np.argmin(np.abs(self.prediction.times - 0.05)))
        np.testing.assert_allclose(two_time.cross_covariance[0], self.prediction.covariance[anchor_index], atol=1e-13)
        rows = compare_two_time(self.particles, self.meanfield, two_time)
        self.assertEqual(len(rows), len(two_time.times))
        with tempfile.TemporaryDirectory() as d:
            two_time.save(Path(d) / "tt.npz")
            back = TwoTimePrediction.load(Path(d) / "tt.npz")
            np.testing.assert_array_equal(back.cross_covariance, two_time.cross_covariance)

    def test_uniform_closed_form_matches_ode(self) -> None:
        model = Model(target=uniform(), initial=uniform(), interaction=INTERACTION, tau=0.01)
        meanfield = solve_meanfield(
            model, MeanFieldConfig(grid=32, dt=0.0025, store_dt=0.0025, horizon=HORIZON, store_band=8)
        )
        solver = CovarianceSolver(model, meanfield, CovarianceConfig(computation_band=4, record_band=2, dt=0.005))
        closed = solver.solve()
        self.assertTrue(closed.solver["closed_form_uniform"])
        # Integrate the ODE directly by forcing the general path.
        covariance = np.eye(len(solver.operator.band), dtype=np.complex128)
        for step in range(int(round(HORIZON / 0.005))):
            covariance = solver._step(step * 0.005, covariance)
        block = covariance[np.ix_(solver.record_indices, solver.record_indices)]
        np.testing.assert_allclose(block, closed.covariance[-1], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
