"""NUFFT and Ewald force backends.

Skipped when finufft/scipy are absent.  Checks, in order of independence:

1. NUFFT spectral force == exact dense spectral force (same model).
2. Ewald force does not depend on the splitting parameter ``eta``.
3. Ewald force == direct Fourier sum of the untruncated kernel, for ``s``
   large enough that the direct sum converges quickly.
4. Model/backend mismatches and unreachable tolerances are refused.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from coulomb_flow.model import TWOPI, Interaction, Model, RieszInteraction, band4, pi1, uniform  # noqa: E402
from coulomb_flow.solvers import (  # noqa: E402
    CovarianceConfig,
    MeanFieldConfig,
    ParticleConfig,
    SpectralForce,
    make_force,
    simulate_particles,
    solve_meanfield,
)

HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("finufft", "scipy"))


def riesz_model(s: float, target=None) -> Model:
    return Model(target=target or pi1(), initial=uniform(), interaction=RieszInteraction(s), tau=0.0)


def random_positions(N: int, batch: int = 1, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((batch, N, 2))


def relative_max(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@unittest.skipUnless(HAVE_DEPS, "finufft/scipy not installed")
class NufftSpectralTests(unittest.TestCase):
    def test_nufft_matches_dense_spectral(self) -> None:
        for taper in ("cosine50", "hard", "hard_square"):
            model = Model(pi1(), band4(), Interaction(force_cutoff=12, taper=taper), tau=0.0)
            x = random_positions(300, batch=2)
            exact, _ = SpectralForce(model)(x)
            fast, residue = make_force(model, 300, "nufft", nufft_eps=1e-12)(x)
            self.assertLess(relative_max(fast, exact), 1e-9, taper)
            self.assertLess(residue, 1e-9)

    def test_nufft_particle_trajectory_matches_spectral(self) -> None:
        model = Model(pi1(), band4(), Interaction(force_cutoff=8), tau=0.01)
        common = dict(dt=0.005, horizon=0.05, output_dt=0.025)
        exact = simulate_particles(model, 64, range(2), ParticleConfig(**common))
        fast = simulate_particles(model, 64, range(2), ParticleConfig(force_backend="nufft", **common))
        # mu_hat is stored in complex64, so agreement is at single precision.
        self.assertLess(float(np.max(np.abs(exact.mu_hat - fast.mu_hat))), 1e-6)


@unittest.skipUnless(HAVE_DEPS, "finufft/scipy not installed")
class EwaldTests(unittest.TestCase):
    def test_force_is_independent_of_splitting(self) -> None:
        N = 400
        x = random_positions(N, seed=1)
        for s in (0.75, 1.0, 1.5, 2.0):
            model = riesz_model(s)
            a, _ = make_force(model, N, "ewald", ewald_eta_factor=0.25)(x)
            b, _ = make_force(model, N, "ewald", ewald_eta_factor=0.12)(x)
            self.assertLess(relative_max(a, b), 1e-9, f"s={s}")

    def test_matches_direct_fourier_sum_for_large_s(self) -> None:
        # Gradient coefficients decay like |k|^(1-2s); for s=3 a radius-150
        # direct sum has a relative tail ~1e-7.
        s, N, R = 3.0, 160, 150
        model = riesz_model(s)
        x = random_positions(N, seed=2)[0]
        ewald, _ = make_force(model, N, "ewald")(x[None])
        k = np.arange(-R, R + 1)
        mx, my = np.meshgrid(k, k, indexing="ij")
        modes = np.column_stack([mx.ravel(), my.ravel()])
        khat = model.interaction.symbol(np.sum(modes.astype(float) ** 2, axis=1))
        phase = np.exp(-1j * TWOPI * (x @ modes.T))
        diff = phase.mean(axis=0) - model.target.hats(modes)
        grad = np.column_stack(
            [(np.conjugate(phase) @ (1j * TWOPI * modes[:, d] * khat * diff)).real for d in (0, 1)]
        )
        self.assertLess(relative_max(ewald[0], -grad), 1e-6)

    def test_exact_target_gradient_includes_high_target_modes(self) -> None:
        # band4 has a |k|=4 target mode; a uniform configuration-independent check.
        model = riesz_model(1.0, target=band4())
        force = make_force(model, 256, "ewald")
        x = random_positions(256, seed=3)[0]
        expected = np.zeros_like(x)
        expected[:, 0] = (
            2.0 * (-TWOPI * 4.0) * 0.25 * model.interaction.symbol(np.asarray([16.0]))[0]
            * np.sin(TWOPI * 4.0 * x[:, 0])
        )
        np.testing.assert_allclose(force.target_gradient(x), expected, atol=1e-13)

    def test_ewald_particles_run_and_record(self) -> None:
        model = Model(pi1(), uniform(), RieszInteraction(1.0), tau=0.0)
        traj = simulate_particles(
            model, 200, range(2), ParticleConfig(dt=0.0025, horizon=0.01, output_dt=0.005, force_backend="ewald", integrator="dopri5")
        )
        self.assertEqual(traj.mu_hat.shape[:2], (2, 3))
        self.assertEqual(traj.solver["backend"], "ewald")
        self.assertEqual(traj.model_id["interaction"]["kernel"], "riesz")

    def test_model_backend_mismatches_are_refused(self) -> None:
        finite = Model(pi1(), band4(), Interaction(force_cutoff=8), tau=0.0)
        with self.assertRaisesRegex(TypeError, "different model"):
            make_force(finite, 256, "ewald")
        riesz = riesz_model(1.0)
        for backend in ("spectral", "nufft"):
            with self.assertRaisesRegex(TypeError, "finite-Fourier"):
                make_force(riesz, 256, backend)
        with self.assertRaisesRegex(TypeError, "finite-Fourier"):
            solve_meanfield(riesz, MeanFieldConfig(grid=32, horizon=0.01, dt=0.005, store_dt=0.005, store_band=8))

    def test_unreachable_tolerance_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "real-space cutoff"):
            make_force(riesz_model(1.0), 64, "ewald", ewald_eta_factor=0.25)
        make_force(riesz_model(1.0), 64, "ewald", ewald_eta_factor=0.1)  # allowed


if __name__ == "__main__":
    unittest.main()
