"""Direct solve for the stationary mean-field density ``rho_infinity``.

Stationarity of ``d_t rho = div(rho grad K*(rho - pi)) + tau Lap rho`` means
zero flux, ``K*(rho - pi) + tau log rho = const``.  Write
``rho = exp(phi) / Z``.  In Fourier, with ``K_hat = chi / lambda`` and
``lambda = |2 pi k|^2``::

    chi_k (rho_hat_k - pi_hat_k) + tau lambda_k phi_hat_k = 0,   k != 0.

Where ``chi_k = 0`` this forces ``phi_hat_k = 0``.  So ``phi`` lives exactly
on the finitely many *active* modes of the finite-Fourier interaction, and
the problem is a finite system.  It is solved by damped Newton on the
scaled residual

    G_k(phi) = rho_hat_k - pi_hat_k + (tau lambda_k / chi_k) phi_hat_k,

with the exact Jacobian ``J[k, m] = rho_hat_{k-m} - rho_hat_k rho_hat_{-m}
+ (tau lambda_k / chi_k) delta_{km}``.

The only numerical approximation is the FFT grid that maps ``phi`` to
``rho_hat`` (``exp`` is not band-limited).  The result records the change in
``rho_hat`` when that grid is doubled.

``tau = 0`` is refused: then any ``rho`` that matches ``pi`` on the active
modes is stationary, so ``rho_infinity`` depends on the initial law.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Dict, List, Tuple

import numpy as np

from ..model import Model, TWOPI, square_modes
from ..trajectory import FOURIER_CONVENTION, StationaryState
from .meanfield import fft_coefficients, values_from_coefficients


@dataclass(frozen=True)
class StationaryConfig:
    """Numerical choices only."""

    grid: int = 0  # 0: smallest power of two >= 4 * force_cutoff + 1 (at least 64)
    store_band: int = 24  # store rho_hat for |k|_inf <= store_band
    tolerance: float = 1.0e-13  # on max |G_k|
    max_iterations: int = 50


class _Problem:
    def __init__(self, model: Model, grid: int):
        interaction = model.require_finite_fourier()
        if not float(model.tau) > 0.0:
            raise ValueError(
                "tau = 0 has no unique stationary state: any rho matching pi on the active "
                "modes is stationary, so rho_infinity depends on the initial law"
            )
        minimum, _ = model.target.bounds(512)
        if minimum <= 0.0:
            raise ValueError(f"target {model.target.name} is not positive")
        self.model = model
        self.tau = float(model.tau)
        self.modes, self.chi = interaction.active_modes()
        cutoff = int(np.max(np.abs(self.modes)))
        if grid < 4 * cutoff + 1:
            raise ValueError(f"grid {grid} < 4 * active radius + 1 = {4 * cutoff + 1}")
        self.grid = int(grid)
        self.lam = (TWOPI**2) * np.sum(self.modes.astype(np.float64) ** 2, axis=1)
        self.stiffness = self.tau * self.lam / self.chi
        self.pi_hat = model.target.hats(self.modes)
        self.gx = self.modes[:, 0] % self.grid
        self.gy = self.modes[:, 1] % self.grid
        lookup = {(int(a), int(b)): i for i, (a, b) in enumerate(self.modes)}
        self.reflect = np.asarray([lookup[(-int(a), -int(b))] for a, b in self.modes], dtype=np.int64)
        difference = self.modes[:, None, :] - self.modes[None, :, :]
        self.dx = difference[..., 0] % self.grid
        self.dy = difference[..., 1] % self.grid

    def symmetrize(self, phi_hat: np.ndarray) -> np.ndarray:
        return 0.5 * (phi_hat + np.conjugate(phi_hat[self.reflect]))

    def rho_coefficients(self, phi_hat: np.ndarray, grid: int | None = None) -> np.ndarray:
        """Full FFT array of ``rho = exp(phi)/Z`` on a ``grid x grid`` mesh."""
        g = self.grid if grid is None else int(grid)
        field = np.zeros((g, g), dtype=np.complex128)
        field[self.modes[:, 0] % g, self.modes[:, 1] % g] = phi_hat
        phi = values_from_coefficients(field)
        weight = np.exp(phi - float(np.max(phi)))
        return fft_coefficients(weight / float(np.mean(weight)))

    def residual(self, phi_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rho = self.rho_coefficients(phi_hat)
        return rho[self.gx, self.gy] - self.pi_hat + self.stiffness * phi_hat, rho

    def jacobian(self, rho: np.ndarray) -> np.ndarray:
        rho_k = rho[self.gx, self.gy]
        rho_minus = rho[(-self.modes[:, 0]) % self.grid, (-self.modes[:, 1]) % self.grid]
        J = rho[self.dx, self.dy] - rho_k[:, None] * rho_minus[None, :]
        J[np.diag_indices_from(J)] += self.stiffness
        return J


def default_grid(model: Model) -> int:
    cutoff = int(model.require_finite_fourier().force_cutoff)
    grid = 64
    while grid < 4 * cutoff + 1:
        grid *= 2
    return grid


def solve_stationary(model: Model, config: StationaryConfig = StationaryConfig()) -> StationaryState:
    started = time.time()
    grid = int(config.grid) or default_grid(model)
    problem = _Problem(model, grid)
    # Initial guess: log pi projected onto the active modes.
    log_pi = fft_coefficients(np.log(model.target.values(grid)))
    phi_hat = problem.symmetrize(log_pi[problem.gx, problem.gy].copy())
    G, rho = problem.residual(phi_hat)
    history: List[Dict[str, float]] = [{"iteration": 0, "max_abs_G": float(np.max(np.abs(G))), "step": 0.0}]
    for iteration in range(1, int(config.max_iterations) + 1):
        if history[-1]["max_abs_G"] <= float(config.tolerance):
            break
        delta = problem.symmetrize(np.linalg.solve(problem.jacobian(rho), -G))
        base = float(np.linalg.norm(G))
        alpha = 1.0
        for _ in range(40):
            trial = phi_hat + alpha * delta
            G_trial, rho_trial = problem.residual(trial)
            if float(np.linalg.norm(G_trial)) < base * (1.0 - 1.0e-4 * alpha) or float(np.max(np.abs(G_trial))) <= float(config.tolerance):
                break
            alpha *= 0.5
        else:
            raise RuntimeError(f"stationary Newton line search failed at |G|_inf={history[-1]['max_abs_G']:.3e}")
        phi_hat, G, rho = trial, G_trial, rho_trial
        history.append({"iteration": iteration, "max_abs_G": float(np.max(np.abs(G))), "step": float(alpha)})
    else:
        if history[-1]["max_abs_G"] > float(config.tolerance):
            raise RuntimeError(f"stationary Newton did not converge: |G|_inf={history[-1]['max_abs_G']:.3e}")

    store = square_modes(int(config.store_band), include_zero=True)
    fine_grid = 2 * grid
    if fine_grid <= 2 * int(config.store_band):
        raise ValueError("store_band too large for the refinement grid")
    coarse = problem.rho_coefficients(phi_hat, grid)
    fine = problem.rho_coefficients(phi_hat, fine_grid)
    rho_store = fine[store[:, 0] % fine_grid, store[:, 1] % fine_grid]
    coarse_store = coarse[store[:, 0] % grid, store[:, 1] % grid] if grid > 2 * int(config.store_band) else None
    # Unscaled identity residual chi (rho_hat - pi_hat) + tau lambda phi_hat on the fine grid.
    identity = problem.chi * (fine[problem.modes[:, 0] % fine_grid, problem.modes[:, 1] % fine_grid] - problem.pi_hat) + problem.tau * problem.lam * phi_hat
    phi_values = values_from_coefficients(_embed(problem.modes, phi_hat, fine_grid))
    return StationaryState(
        modes=store,
        rho_hat=rho_store,
        pi_hat=model.target.hats(store),
        phi_modes=problem.modes.copy(),
        phi_hat=phi_hat,
        model_id=model.identity(),
        solver={
            "solver": "stationary_newton",
            **asdict(config),
            "grid": grid,
            "refinement_grid": fine_grid,
            "active_modes": int(len(problem.modes)),
            "iterations": int(history[-1]["iteration"]),
            "max_abs_scaled_residual": history[-1]["max_abs_G"],
            "max_abs_identity_residual": float(np.max(np.abs(identity))),
            "grid_refinement_change": float(np.max(np.abs(coarse_store - rho_store))) if coarse_store is not None else float("nan"),
            "phi_imaginary": float(np.max(np.abs(phi_hat - np.conjugate(phi_hat[problem.reflect])))),
            "min_rho": float(np.min(np.exp(phi_values - np.max(phi_values)) / np.mean(np.exp(phi_values - np.max(phi_values))))),
            "history": history,
            "elapsed_seconds": float(time.time() - started),
        },
        convention=FOURIER_CONVENTION,
    )


def _embed(modes: np.ndarray, coefficients: np.ndarray, grid: int) -> np.ndarray:
    field = np.zeros((grid, grid), dtype=np.complex128)
    field[modes[:, 0] % grid, modes[:, 1] % grid] = coefficients
    return field
