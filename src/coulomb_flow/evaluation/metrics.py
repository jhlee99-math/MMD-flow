"""Common evaluation metrics: kernel discrepancies on the torus.

One definition is used for every kernel::

    D_kappa(mu, nu)^2 = sum_{k != 0} kappa(|k|^2) |mu_hat[k] - nu_hat[k]|^2

It is **squared** and has **no 1/2** (the legacy "energy" is ``D^2 / 2``).
These *evaluation* kernels are independent of the *dynamics* kernel in
``coulomb_flow.model``, so different flows can be compared on one scale.

Truncation is always explicit.  A sum over ``|k|_inf <= R`` comes with a
rigorous upper bound on the omitted part, so every result is a bracket::

    value_squared <= D^2 <= value_squared + tail_bound_squared

The bound is ``(max |mu_hat - nu_hat| outside the band)^2 * sum_{|k|_inf > R} kappa``,
using ``|mu_hat[k]| <= 1`` for probability measures.

``NegativeSobolev(s)`` with ``s <= 1`` has an infinite tail for an empirical
measure in 2D (a Dirac mass is not in ``H^-1``).  Such a value is
band-limited by construction, and ``tail_bound_squared`` is ``inf`` to say so.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Sequence

import numpy as np

from ..model import TWOPI, TrigDensity
from ..trajectory import (
    MeanFieldTrajectory,
    ParticleModeTrajectory,
    StationaryState,
    mode_indices,
    require_compatible,
)

FOURPI2 = TWOPI * TWOPI


# --------------------------------------------------------------------------
# evaluation kernels (radial Fourier weights kappa(|k|^2), kappa(0) unused)


def _shell_tail(power_coefficient: float, decay_power: float, radius: int) -> float:
    """Bound ``sum_{m > R} 8 m * c m^(-2p)`` by ``8 c R^(2-2p) / (2p - 2)``."""
    if decay_power <= 1.0:
        return math.inf
    return 8.0 * power_coefficient * float(radius) ** (2.0 - 2.0 * decay_power) / (2.0 * decay_power - 2.0)


@dataclass(frozen=True)
class NegativeSobolev:
    """Homogeneous ``H^-s``: ``kappa = |2 pi k|^(-2 s)``; finite for empirical measures iff ``s > 1``."""

    s: float

    def weight(self, norm2: np.ndarray) -> np.ndarray:
        norm2 = np.asarray(norm2, dtype=np.float64)
        out = np.zeros_like(norm2)
        nonzero = norm2 > 0.0
        out[nonzero] = (FOURPI2 * norm2[nonzero]) ** (-float(self.s))
        return out

    def tail_sum_bound(self, radius: int) -> float:
        return _shell_tail(FOURPI2 ** (-float(self.s)), float(self.s), radius)

    def identity(self) -> Dict[str, Any]:
        return {"kernel": "negative_sobolev", "s": float(self.s), "weight": "|2 pi k|^(-2s)"}


@dataclass(frozen=True)
class BesselPotential:
    """Matern-type ``kappa = (1 + |2 pi length k|^2)^(-power)``; finite iff ``power > 1``.

    The legacy sample-flow MMD is ``BesselPotential(power=3.5, length=0.2)``.
    """

    power: float
    length: float

    def weight(self, norm2: np.ndarray) -> np.ndarray:
        norm2 = np.asarray(norm2, dtype=np.float64)
        out = (1.0 + FOURPI2 * float(self.length) ** 2 * norm2) ** (-float(self.power))
        out[norm2 == 0.0] = 0.0
        return out

    def tail_sum_bound(self, radius: int) -> float:
        a = FOURPI2 * float(self.length) ** 2
        return _shell_tail(a ** (-float(self.power)), float(self.power), radius)

    def identity(self) -> Dict[str, Any]:
        return {
            "kernel": "bessel_potential",
            "power": float(self.power),
            "length": float(self.length),
            "weight": "(1 + |2 pi length k|^2)^(-power)",
        }


@dataclass(frozen=True)
class GaussianKernel:
    """Periodised Gaussian of width ``sigma``: ``kappa = exp(-2 pi^2 sigma^2 |k|^2)``."""

    sigma: float

    def weight(self, norm2: np.ndarray) -> np.ndarray:
        norm2 = np.asarray(norm2, dtype=np.float64)
        out = np.exp(-2.0 * math.pi**2 * float(self.sigma) ** 2 * norm2)
        out[norm2 == 0.0] = 0.0
        return out

    def tail_sum_bound(self, radius: int) -> float:
        c = 2.0 * math.pi**2 * float(self.sigma) ** 2
        # f(m) = 8 m exp(-c m^2) decreases for m >= m0; sum shells explicitly up to there.
        m0 = max(int(radius) + 1, int(math.ceil(1.0 / math.sqrt(2.0 * c))))
        explicit = sum(8.0 * m * math.exp(-c * m * m) for m in range(int(radius) + 1, m0))
        return explicit + 8.0 * m0 * math.exp(-c * m0 * m0) + 4.0 * math.exp(-c * m0 * m0) / c

    def identity(self) -> Dict[str, Any]:
        return {"kernel": "gaussian", "sigma": float(self.sigma), "weight": "exp(-2 pi^2 sigma^2 |k|^2)"}


EvaluationKernel = NegativeSobolev | BesselPotential | GaussianKernel


# --------------------------------------------------------------------------
# results


@dataclass(frozen=True)
class SquaredDiscrepancy:
    """``value_squared <= D^2 <= value_squared + tail_bound_squared``."""

    value_squared: float
    tail_bound_squared: float
    radius: int

    @property
    def upper_squared(self) -> float:
        return self.value_squared + self.tail_bound_squared

    @property
    def distance_bracket(self) -> tuple[float, float]:
        """Bracket on the (unsquared) distance ``D``."""
        return math.sqrt(max(self.value_squared, 0.0)), math.sqrt(max(self.upper_squared, 0.0))

    @property
    def band_limited(self) -> bool:
        return not math.isfinite(self.tail_bound_squared)

    def row(self, prefix: str) -> Dict[str, float]:
        low, high = self.distance_bracket
        return {
            f"{prefix}_squared": self.value_squared,
            f"{prefix}_tail_bound_squared": self.tail_bound_squared,
            f"{prefix}_distance_lower": low,
            f"{prefix}_distance_upper": high,
            f"{prefix}_radius": int(self.radius),
        }


# --------------------------------------------------------------------------
# Fourier coefficients on a centered square grid


def centered_grid(radius: int):
    k = np.arange(-int(radius), int(radius) + 1, dtype=np.int64)
    mx, my = np.meshgrid(k, k, indexing="ij")
    return mx, my, (mx.astype(np.float64) ** 2 + my.astype(np.float64) ** 2)


def empirical_grid(positions: np.ndarray, radius: int) -> np.ndarray:
    """Exact ``mu_hat[k] = mean_j exp(-2 pi i k.x_j)`` on ``|k|_inf <= R``.

    ``positions`` has shape ``(..., N, 2)``; the result ``(..., 2R+1, 2R+1)``
    is indexed ``[kx + R, ky + R]``.  The phase factorises per axis, so this
    is one matrix product per configuration.
    """
    positions = np.asarray(positions, dtype=np.float64)
    k = np.arange(-int(radius), int(radius) + 1, dtype=np.float64)
    px = np.exp(-1j * TWOPI * positions[..., 0, None] * k)  # (..., N, 2R+1)
    py = np.exp(-1j * TWOPI * positions[..., 1, None] * k)
    return np.matmul(np.swapaxes(px, -1, -2), py) / float(positions.shape[-2])


def density_grid(density: TrigDensity, radius: int) -> np.ndarray:
    out = np.zeros((2 * int(radius) + 1, 2 * int(radius) + 1), dtype=np.complex128)
    out[int(radius), int(radius)] = 1.0
    for (a, b), value in density.coefficients.items():
        if abs(a) <= radius and abs(b) <= radius:
            out[a + int(radius), b + int(radius)] = complex(value)
    return out


def _outside_max(density: TrigDensity, radius: int) -> float:
    return max(
        (abs(complex(v)) for (a, b), v in density.coefficients.items() if max(abs(a), abs(b)) > radius),
        default=0.0,
    )


def squared_discrepancy_on_modes(diff_hat: np.ndarray, modes: np.ndarray, kernel: EvaluationKernel) -> float:
    """``sum kappa |diff|^2`` over the given modes only (no tail; ``k = 0`` ignored)."""
    norm2 = np.sum(np.asarray(modes, dtype=np.float64) ** 2, axis=-1)
    return float(np.sum(kernel.weight(norm2) * np.abs(np.asarray(diff_hat)) ** 2))


def target_density(model_id: Dict[str, Any]) -> TrigDensity:
    target = model_id["target"]
    return TrigDensity(
        name=str(target["name"]),
        coefficients={(int(a), int(b)): complex(re, im) for a, b, re, im in target["coefficients"]},
    )


# --------------------------------------------------------------------------
# empirical measure vs target


def mmd_squared_to_target(
    positions: np.ndarray,
    target: TrigDensity,
    kernel: EvaluationKernel,
    radius: int | None = None,
    relative_width: float = 0.01,
    absolute_width: float = 1e-7,
    start_radius: int = 64,
    max_radius: int = 1024,
) -> SquaredDiscrepancy:
    """``D_kappa(mu_N, pi)^2`` for one configuration ``(N, 2)``.

    With ``radius=None`` the radius doubles until the distance bracket is
    narrower than ``max(absolute_width, relative_width * D)``.  That requires
    a finite tail, so a band-limited kernel needs an explicit ``radius``.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if radius is None and not math.isfinite(kernel.tail_sum_bound(start_radius)):
        raise ValueError(
            f"{kernel.identity()} is infinite for empirical measures; pass an explicit radius "
            "to get a band-limited value"
        )
    R = int(start_radius if radius is None else radius)
    while True:
        mx, my, norm2 = centered_grid(R)
        diff = empirical_grid(positions, R) - density_grid(target, R)
        value = float(np.sum(kernel.weight(norm2) * np.abs(diff) ** 2))
        factor = (1.0 + _outside_max(target, R)) ** 2
        result = SquaredDiscrepancy(value, factor * kernel.tail_sum_bound(R), R)
        if radius is not None:
            return result
        low, high = result.distance_bracket
        if high - low <= max(absolute_width, relative_width * low):
            return result
        R *= 2
        if R > max_radius:
            raise RuntimeError(f"truncation unresolved at radius {max_radius}: bracket [{low:.3e}, {high:.3e}]")


def iid_expected_squared(kernel: EvaluationKernel, target: TrigDensity, N: int, radius: int = 256) -> SquaredDiscrepancy:
    """``E D_kappa(mu_N, pi)^2`` for ``N`` iid samples of ``pi`` (exact up to the tail).

    ``E |mu_hat[k] - pi_hat[k]|^2 = (1 - |pi_hat[k]|^2) / N``.  This is the
    density-aware baseline that a sample-only method should be compared with.
    """
    _, _, norm2 = centered_grid(radius)
    pi = density_grid(target, radius)
    value = float(np.sum(kernel.weight(norm2) * (1.0 - np.abs(pi) ** 2))) / float(N)
    return SquaredDiscrepancy(value, kernel.tail_sum_bound(radius) / float(N), int(radius))


# --------------------------------------------------------------------------
# stored trajectories


def mmd_squared_along_trajectory(
    particles: ParticleModeTrajectory,
    kernel: EvaluationKernel,
    target: TrigDensity | None = None,
    radius: int | None = None,
    **options: Any,
) -> List[Dict[str, float]]:
    """``D_kappa(mu_N(t), pi)^2`` per seed and time.

    With stored positions this is the full discrepancy (adaptive radius
    unless given).  Without positions it uses only the recorded modes: the
    value is band-limited and the tail bound covers everything outside the
    record band.
    """
    target = target_density(particles.model_id) if target is None else target
    rows = []
    if particles.positions is not None:
        for s, seed in enumerate(particles.seeds):
            for t, time_value in enumerate(particles.times):
                result = mmd_squared_to_target(particles.positions[s, t], target, kernel, radius=radius, **options)
                rows.append({"seed": int(seed), "t": float(time_value), "N": int(particles.N), "source": "positions", **result.row("mmd")})
        return rows
    record = int(np.max(np.abs(particles.modes)))
    pi_hat = target.hats(particles.modes)
    factor = (1.0 + _outside_max(target, record)) ** 2
    tail = factor * kernel.tail_sum_bound(record)
    for s, seed in enumerate(particles.seeds):
        for t, time_value in enumerate(particles.times):
            diff = particles.mu_hat[s, t].astype(np.complex128) - pi_hat
            value = squared_discrepancy_on_modes(diff, particles.modes, kernel)
            result = SquaredDiscrepancy(value, tail, record)
            rows.append({"seed": int(seed), "t": float(time_value), "N": int(particles.N), "source": "recorded_modes", **result.row("mmd")})
    return rows


def error_decomposition_squared(
    particles: ParticleModeTrajectory,
    meanfield: MeanFieldTrajectory,
    kernel: EvaluationKernel,
    stationary: StationaryState | None = None,
) -> List[Dict[str, float]]:
    """Split ``mu_N - pi`` and measure each piece on one common band.

    Without ``stationary`` the split is ``(mu_N - rho_t) + (rho_t - pi)``, so
    each row has ``total``, ``particle`` = ``D(mu_N, rho_t)^2`` and
    ``meanfield_to_target`` = ``D(rho_t, pi)^2``.

    With a stored ``rho_infinity`` it is
    ``(mu_N - rho_t) + (rho_t - rho_infinity) + (rho_infinity - pi)``:

    * ``particle``: ``D(mu_N, rho_t)^2``, the particle approximation error;
    * ``relaxation``: ``D(rho_t, rho_infinity)^2``, the mean-field relaxation;
    * ``stationary_bias``: ``D(rho_infinity, pi)^2``, constant in time;
    * ``total``: ``D(mu_N, pi)^2``.

    The squared values are **not** additive; only the triangle inequality
    on the distances holds.
    """
    require_compatible(particles, meanfield)
    if stationary is not None:
        require_compatible(particles, stationary)
    max_mode = meanfield.max_mode if stationary is None else min(meanfield.max_mode, stationary.max_mode)
    common = particles.modes[np.max(np.abs(particles.modes), axis=1) <= max_mode]
    if len(common) == 0:
        raise ValueError("particles and mean-field share no nonzero modes")
    particle_index = mode_indices(particles.modes, common)
    rho = meanfield.at(common, particles.times)
    pi_hat = meanfield.pi_hat[mode_indices(meanfield.modes, common)]
    band = int(np.max(np.abs(common)))
    # |mu_hat|, |pi_hat| <= 1; |rho_hat| <= int |rho| = 1 + 2 * negative mass (PDE may undershoot).
    negative = max((float(d.get("negative_mass", 0.0)) for d in meanfield.diagnostics), default=0.0)
    rho_bound = 1.0 + 2.0 * negative
    tail_sum = kernel.tail_sum_bound(band)
    tail_particle = (1.0 + rho_bound) ** 2 * tail_sum
    tail_meanfield = (rho_bound + 1.0) ** 2 * tail_sum  # rho_t vs a probability density
    tail_total = 4.0 * tail_sum
    stationary_rows: Dict[str, float] = {}
    if stationary is not None:
        rho_inf = stationary.at(common)
        bias = SquaredDiscrepancy(squared_discrepancy_on_modes(rho_inf - pi_hat, common, kernel), tail_total, band)
        stationary_rows = bias.row("stationary_bias")
    rows = []
    for t, time_value in enumerate(particles.times):
        if stationary is None:
            meanfield_part = SquaredDiscrepancy(squared_discrepancy_on_modes(rho[t] - pi_hat, common, kernel), tail_meanfield, band).row("meanfield_to_target")
        else:
            meanfield_part = SquaredDiscrepancy(squared_discrepancy_on_modes(rho[t] - rho_inf, common, kernel), tail_meanfield, band).row("relaxation")
        for s, seed in enumerate(particles.seeds):
            mu = particles.mu_hat[s, t, particle_index].astype(np.complex128)
            particle = SquaredDiscrepancy(squared_discrepancy_on_modes(mu - rho[t], common, kernel), tail_particle, band)
            total = SquaredDiscrepancy(squared_discrepancy_on_modes(mu - pi_hat, common, kernel), tail_total, band)
            rows.append(
                {
                    "seed": int(seed),
                    "t": float(time_value),
                    "N": int(particles.N),
                    **total.row("total"),
                    **particle.row("particle"),
                    **meanfield_part,
                    **stationary_rows,
                }
            )
    return rows
