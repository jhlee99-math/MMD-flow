"""Pseudo-spectral solver for the mean-field PDE of the same model.

``d_t rho = div(rho grad K*(rho - pi)) + tau Lap rho`` with the model's
finite-Fourier kernel.  Integrating-factor RK4, two-thirds dealiasing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..model import Model, TWOPI, square_modes
from ..trajectory import FOURIER_CONVENTION, MeanFieldTrajectory


@dataclass(frozen=True)
class MeanFieldConfig:
    """Numerical choices only."""

    grid: int = 128
    dt: float = 0.0025
    store_dt: float = 0.005
    horizon: float = 3.0
    store_band: int = 20  # store coefficients for |k|_inf <= store_band
    # Largest tolerated integral of the negative part of rho.  A density that
    # undershoots is under-resolved (grid too coarse for its gradients).
    max_negative_mass: float = 1.0e-10


def fft_coefficients(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.fft.fft2(values) / float(values.size)


def values_from_coefficients(coefficients: np.ndarray) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.complex128)
    return np.fft.ifft2(coefficients * float(coefficients.size)).real


def fft_integer_mesh(grid: int) -> Tuple[np.ndarray, np.ndarray]:
    freq = np.fft.fftfreq(int(grid), d=1.0 / float(grid))
    return np.meshgrid(freq, freq, indexing="ij")


def coefficients_at_modes(coefficients: np.ndarray, modes: np.ndarray) -> np.ndarray:
    grid = int(coefficients.shape[-1])
    return np.asarray(
        [coefficients[int(m[0]) % grid, int(m[1]) % grid] for m in modes],
        dtype=np.complex128,
    )


class PseudoSpectralMeanField:
    def __init__(self, model: Model, config: MeanFieldConfig):
        self.model = model
        self.config = config
        self.grid = int(config.grid)
        cutoff = int(model.require_finite_fourier().force_cutoff)
        if self.grid < 4 * cutoff:
            raise ValueError("grid must be at least four times the force cutoff")
        self.mx, self.my = fft_integer_mesh(self.grid)
        self.laplacian = (TWOPI**2) * (self.mx * self.mx + self.my * self.my)
        chi = model.interaction.chi(np.stack([self.mx, self.my], axis=-1))
        chi[0, 0] = 0.0
        self.kernel_hat = np.zeros_like(self.laplacian, dtype=np.float64)
        nonzero = self.laplacian > 0.0
        self.kernel_hat[nonzero] = chi[nonzero] / self.laplacian[nonzero]
        keep = self.grid // 3
        self.dealias = (np.abs(self.mx) <= keep) & (np.abs(self.my) <= keep)
        self.dealias[0, 0] = True
        self.target_values = model.target.values(self.grid)
        self.pi_hat = fft_coefficients(self.target_values)
        self.pi_hat[~self.dealias] = 0.0
        self.pi_hat[0, 0] = 1.0 + 0.0j
        self.rho_hat = self.project(fft_coefficients(model.initial.values(self.grid)))
        linear = -float(model.tau) * self.laplacian
        h = float(config.dt)
        self.exp_half = np.exp(0.5 * h * linear)
        self.exp_full = np.exp(h * linear)
        for array in (self.exp_half, self.exp_full):
            array[~self.dealias] = 0.0
            array[0, 0] = 1.0

    def project(self, coefficients: np.ndarray) -> np.ndarray:
        out = np.asarray(coefficients, dtype=np.complex128).copy()
        out[~self.dealias] = 0.0
        out[0, 0] = 1.0 + 0.0j
        return out

    def nonlinear(self, rho_hat: np.ndarray) -> np.ndarray:
        rho_values = values_from_coefficients(rho_hat)
        potential_hat = self.kernel_hat * (rho_hat - self.pi_hat)
        grad_x = values_from_coefficients(1j * TWOPI * self.mx * potential_hat)
        grad_y = values_from_coefficients(1j * TWOPI * self.my * potential_hat)
        flux_x_hat = fft_coefficients(rho_values * grad_x)
        flux_y_hat = fft_coefficients(rho_values * grad_y)
        out = 1j * TWOPI * self.mx * flux_x_hat + 1j * TWOPI * self.my * flux_y_hat
        out[~self.dealias] = 0.0
        out[0, 0] = 0.0
        return out

    def step(self, rho_hat: np.ndarray) -> np.ndarray:
        h = float(self.config.dt)
        n1 = self.nonlinear(rho_hat)
        a = self.project(self.exp_half * (rho_hat + 0.5 * h * n1))
        n2 = self.nonlinear(a)
        b = self.project(self.exp_half * rho_hat + 0.5 * h * n2)
        n3 = self.nonlinear(b)
        c = self.project(self.exp_full * rho_hat + h * self.exp_half * n3)
        n4 = self.nonlinear(c)
        out = self.exp_full * rho_hat + (h / 6.0) * (
            self.exp_full * n1 + 2.0 * self.exp_half * n2 + 2.0 * self.exp_half * n3 + n4
        )
        return self.project(out)


def solve_meanfield(model: Model, config: MeanFieldConfig) -> MeanFieldTrajectory:
    if int(config.grid) <= 2 * int(config.store_band):
        raise ValueError("grid is too small to retain the requested store band")
    steps_float = float(config.horizon) / float(config.dt)
    steps = int(round(steps_float))
    if abs(steps - steps_float) > 1.0e-10:
        raise ValueError("horizon must be an integer multiple of the PDE step")
    store_float = float(config.store_dt) / float(config.dt)
    store_every = int(round(store_float))
    if store_every < 1 or abs(store_every - store_float) > 1.0e-10:
        raise ValueError("store_dt must be an integer multiple of the PDE step")

    modes = square_modes(int(config.store_band), include_zero=True)
    solver = PseudoSpectralMeanField(model, config)
    rho_hat = solver.rho_hat.copy()
    times: List[float] = []
    stored: List[np.ndarray] = []
    diagnostics: List[Dict[str, float]] = []
    for step in range(steps + 1):
        if step % store_every == 0 or step == steps:
            t = float(step) * float(config.dt)
            values = values_from_coefficients(rho_hat)
            diff = rho_hat - solver.pi_hat
            negative = float(np.mean(np.maximum(-values, 0.0)))
            if negative > float(config.max_negative_mass):
                raise FloatingPointError(
                    f"mean-field density is negative at t={t:g} (negative mass {negative:.3e}, "
                    f"min {float(np.min(values)):.3e}); grid {config.grid} under-resolves it. "
                    "Refine the grid, or raise max_negative_mass to accept it."
                )
            times.append(t)
            stored.append(coefficients_at_modes(rho_hat, modes))
            diagnostics.append(
                {
                    "t": t,
                    "mass_error": float(abs(rho_hat[0, 0] - 1.0)),
                    "min_rho": float(np.min(values)),
                    "max_rho": float(np.max(values)),
                    "negative_mass": float(np.mean(np.maximum(-values, 0.0))),
                    "rho_minus_pi_l2": float(np.sqrt(np.sum(np.abs(diff) ** 2))),
                    "rho_minus_pi_linf": float(np.max(np.abs(values - solver.target_values))),
                }
            )
        if step == steps:
            break
        rho_hat = solver.step(rho_hat)
        if not np.all(np.isfinite(rho_hat)):
            raise FloatingPointError(f"mean-field solve became non-finite at step {step}")
    return MeanFieldTrajectory(
        times=np.asarray(times, dtype=np.float64),
        modes=modes,
        rho_hat=np.asarray(stored, dtype=np.complex128),
        pi_hat=model.target.hats(modes),
        model_id=model.identity(),
        solver={
            "solver": "meanfield_pseudospectral",
            "scheme": "integrating_factor_rk4",
            "dealias": "two_thirds",
            **asdict(config),
        },
        diagnostics=diagnostics,
        convention=FOURIER_CONVENTION,
    )
