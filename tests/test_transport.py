"""Semi-discrete W2^2 for the cos-cos target family.

Checks: exact lattice value, independent discrete LP, symmetries, Jacobian,
the target-family guard, and the stored-trajectory contract.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from coulomb_flow.model import Interaction, Model, band4, pi1, uniform  # noqa: E402
from coulomb_flow.trajectory import MissingPositionsError, ParticleModeTrajectory  # noqa: E402

HAVE_SCIPY = importlib.util.find_spec("scipy") is not None
HAVE_NUMBA = importlib.util.find_spec("numba") is not None

if HAVE_SCIPY:
    from coulomb_flow.evaluation.transport import (  # noqa: E402
        CosCosTarget,
        UnsupportedTargetError,
        equal_mass_lloyd,
        power_diagram,
        rosenblatt_map,
        semidiscrete_w2_squared,
        w2_squared_along_trajectory,
    )

B = 0.5


def lattice(q: int) -> np.ndarray:
    xx, yy = np.meshgrid((np.arange(q) + 0.5) / q, (np.arange(q) + 0.5) / q)
    return np.column_stack((xx.ravel(), yy.ravel()))


@unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
class TransportTests(unittest.TestCase):
    def test_square_lattice_uniform_is_exact(self) -> None:
        for q in (1, 2, 4):
            x = lattice(q)
            r = semidiscrete_w2_squared(x, CosCosTarget(0.0))
            exact = 1.0 / (6.0 * len(x))  # each cell is a square of side 1/q
            self.assertAlmostEqual(r.w2_squared, exact, places=11)
            self.assertLessEqual(r.w2_squared_lower, exact)
            self.assertGreaterEqual(r.w2_squared_upper, exact)

    def test_independent_discrete_lp(self) -> None:
        """Against an exact LP to a grid discretisation of the target (no POT needed)."""
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix

        n = 7
        x = np.random.default_rng(18).random((n, 2))
        r = semidiscrete_w2_squared(x, CosCosTarget(B))
        errors = []
        for g in (32, 64):
            z = (np.arange(g) + 0.5) / g
            xx, yy = np.meshgrid(z, z)
            y = np.column_stack((xx.ravel(), yy.ravel()))
            factor = np.sin(np.pi / g) / (np.pi / g)  # exact cell average of cos(2 pi t)
            nu = (1 + B * factor**2 * np.cos(2 * np.pi * y[:, 0]) * np.cos(2 * np.pi * y[:, 1])) / g**2
            diff = x[:, None] - y[None]
            diff -= np.rint(diff)
            cost = np.sum(diff * diff, axis=-1)
            m = len(y)
            rows = np.concatenate([np.repeat(np.arange(n), m), n + np.tile(np.arange(m), n)])
            cols = np.concatenate([np.arange(n * m), np.arange(n * m)])
            A = coo_matrix((np.ones(2 * n * m), (rows, cols)), shape=(n + m, n * m)).tocsr()
            lp = linprog(cost.ravel(), A_eq=A, b_eq=np.concatenate([np.full(n, 1.0 / n), nu]), bounds=(0, None), method="highs")
            self.assertTrue(lp.success, lp.message)
            errors.append(abs(lp.fun - r.w2_squared))
            self.assertLess(errors[-1], 2.0 / g**2)
        self.assertLess(errors[1], errors[0])

    def test_symmetries(self) -> None:
        x = rosenblatt_map(np.random.default_rng(5).random((11, 2)), CosCosTarget(B))
        a = semidiscrete_w2_squared(x, CosCosTarget(B)).w2_squared
        self.assertAlmostEqual(a, semidiscrete_w2_squared(x[:, ::-1], CosCosTarget(B)).w2_squared, places=11)
        self.assertAlmostEqual(a, semidiscrete_w2_squared((-x) % 1, CosCosTarget(B)).w2_squared, places=11)

    def test_rosenblatt_map_inverts(self) -> None:
        u = np.random.default_rng(5).random((50, 2))
        x = rosenblatt_map(u, CosCosTarget(B))
        v = x[:, 1] + B * np.cos(2 * np.pi * x[:, 0]) * np.sin(2 * np.pi * x[:, 1]) / (2 * np.pi)
        np.testing.assert_allclose(v, u[:, 1], atol=1e-14)

    def test_mass_jacobian(self) -> None:
        x = np.random.default_rng(2).random((8, 2))
        w = np.zeros(8)
        d = power_diagram(x, w, B, order=8)
        direction = np.random.default_rng(3).normal(size=8)
        eps = 1e-6
        fd = (power_diagram(x, w + eps * direction, B, order=8)["mass"] - power_diagram(x, w - eps * direction, B, order=8)["mass"]) / (2 * eps)
        np.testing.assert_allclose(fd, d["H"] @ direction, rtol=2e-5, atol=2e-7)

    def test_lloyd_decreases(self) -> None:
        x = rosenblatt_map(np.random.default_rng(19).random((16, 2)), CosCosTarget(B))
        r = equal_mass_lloyd(x, CosCosTarget(B), iterations=3)
        self.assertTrue(np.all(np.diff(r["w2_squared_history"]) <= 1e-10))

    # -- target family guard ------------------------------------------------

    def test_target_family_is_recognised_and_round_trips(self) -> None:
        for b in (0.0, 0.3, -0.7):
            self.assertAlmostEqual(CosCosTarget.from_density(CosCosTarget(b).to_density()).b, b, places=15)
        self.assertEqual(CosCosTarget.from_density(uniform()).b, 0.0)

    def test_other_targets_are_refused(self) -> None:
        for density in (pi1(), band4()):
            with self.assertRaises(UnsupportedTargetError):
                semidiscrete_w2_squared(lattice(2), density)
        with self.assertRaises(UnsupportedTargetError):
            CosCosTarget(1.0)

    # -- stored-trajectory contract ----------------------------------------

    def test_mode_only_trajectory_is_refused(self) -> None:
        from coulomb_flow.solvers import ParticleConfig, simulate_particles

        model = Model(CosCosTarget(B).to_density(), uniform(), Interaction(force_cutoff=6), tau=0.0)
        traj = simulate_particles(model, 16, range(1), ParticleConfig(dt=0.01, horizon=0.02, output_dt=0.01))
        with self.assertRaises(MissingPositionsError):
            w2_squared_along_trajectory(traj)

    def test_trajectory_w2_uses_model_target_and_decreases(self) -> None:
        from coulomb_flow.solvers import ParticleConfig, simulate_particles

        model = Model(CosCosTarget(B).to_density(), uniform(), Interaction(force_cutoff=6), tau=0.0)
        traj = simulate_particles(
            model, 32, range(2), ParticleConfig(dt=0.01, horizon=0.4, output_dt=0.2, store_positions=True)
        )
        rows = w2_squared_along_trajectory(traj)
        self.assertEqual(len(rows), 2 * 3)
        self.assertTrue(all(r["target_b"] == B for r in rows))
        for seed in traj.seeds:
            values = [r["w2_squared"] for r in rows if r["seed"] == int(seed)]
            self.assertLess(values[-1], values[0])  # the flow moves uniform points toward pi

    def test_trajectory_with_unsupported_model_target_is_refused(self) -> None:
        from coulomb_flow.solvers import ParticleConfig, simulate_particles

        model = Model(pi1(), uniform(), Interaction(force_cutoff=6), tau=0.0)
        traj = simulate_particles(model, 16, range(1), ParticleConfig(dt=0.01, horizon=0.01, output_dt=0.01, store_positions=True))
        with self.assertRaises(UnsupportedTargetError):
            w2_squared_along_trajectory(traj)

    def test_works_on_loaded_trajectory(self) -> None:
        import tempfile

        from coulomb_flow.solvers import ParticleConfig, simulate_particles

        model = Model(CosCosTarget(B).to_density(), uniform(), Interaction(force_cutoff=6), tau=0.0)
        traj = simulate_particles(model, 16, range(1), ParticleConfig(dt=0.01, horizon=0.01, output_dt=0.01, store_positions=True))
        with tempfile.TemporaryDirectory() as d:
            traj.save(Path(d) / "p.npz")
            loaded = ParticleModeTrajectory.load(Path(d) / "p.npz")
        a =[r["w2_squared"] for r in w2_squared_along_trajectory(traj)]
        b = [r["w2_squared"] for r in w2_squared_along_trajectory(loaded)]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
