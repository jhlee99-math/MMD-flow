"""Particle force backends.

Which backend applies is decided by the *model*, and how accurately it is
evaluated is a *numerical* setting:

=================  ========================  ===================================
backend            model interaction         numerical error
=================  ========================  ===================================
``spectral``       finite-Fourier Interaction  floating point only (dense design)
``nufft``          finite-Fourier Interaction  NUFFT tolerance ``nufft_eps``
``ewald``          untruncated RieszInteraction  Ewald tail ``exp(-z_cut)`` + NUFFT
=================  ========================  ===================================

``nufft`` and ``ewald`` need the optional dependencies ``finufft`` and
``scipy`` (``pip install 'coulomb-flow[ewald]'``); they are imported only
when such a backend is built.

Every backend is called on ``positions`` of shape ``(batch, N, 2)`` and
returns ``(velocity, imaginary_residue)``: the drift ``-grad K*(mu_N - pi)``
and the largest imaginary part discarded when taking the real force (a
reality check, ~1e-14 for the exact backend, ~eps for NUFFT).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Tuple

import numpy as np

from ..model import Model, RieszInteraction, TWOPI

FOURPI2 = TWOPI * TWOPI


# --------------------------------------------------------------------------
# exact dense spectral backend


def mode_design(positions: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """``exp(2 pi i k.x)`` for every position and mode, using one exp per axis."""
    positions = np.asarray(positions, dtype=np.float64)
    modes = np.asarray(modes, dtype=np.int64)
    max_power = int(np.max(np.abs(modes))) if modes.size else 0
    shape = positions.shape[:-1] + (2 * max_power + 1,)
    powers_x = np.empty(shape, dtype=np.complex128)
    powers_y = np.empty(shape, dtype=np.complex128)
    center = max_power
    powers_x[..., center] = 1.0
    powers_y[..., center] = 1.0
    base_x = np.exp(1j * TWOPI * positions[..., 0])
    base_y = np.exp(1j * TWOPI * positions[..., 1])
    for power in range(1, max_power + 1):
        powers_x[..., center + power] = powers_x[..., center + power - 1] * base_x
        powers_y[..., center + power] = powers_y[..., center + power - 1] * base_y
        powers_x[..., center - power] = np.conjugate(powers_x[..., center + power])
        powers_y[..., center - power] = np.conjugate(powers_y[..., center + power])
    return powers_x[..., modes[:, 0] + center] * powers_y[..., modes[:, 1] + center]


def empirical_coefficients(positions: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """``mu_hat[k] = mean_j exp(-2 pi i k.x_j)`` over the particle axis (-2)."""
    return np.mean(np.conjugate(mode_design(positions, modes)), axis=-2)


class SpectralForce:
    """Exact force of a finite-Fourier model, via a dense mode design matrix."""

    backend = "spectral"

    def __init__(self, model: Model):
        self.model = model
        self.modes, self.chi = model.require_finite_fourier().active_modes()
        radius2 = np.sum(self.modes.astype(np.float64) ** 2, axis=1)
        self.gradient_coefficients = (
            1j * self.modes.astype(np.float64) * (self.chi / (TWOPI * radius2))[:, None]
        )
        self.target_hat = model.target.hats(self.modes)
        self_force = np.sum(self.gradient_coefficients, axis=0)
        if float(np.max(np.abs(self_force))) > 2.0e-14:
            raise AssertionError("the symmetric self force does not vanish")

    def __call__(self, positions: np.ndarray) -> Tuple[np.ndarray, float]:
        design = mode_design(positions, self.modes)
        mu_hat = np.mean(np.conjugate(design), axis=-2)
        difference = mu_hat - self.target_hat[None, :]
        weighted = difference[:, :, None] * self.gradient_coefficients[None, :, :]
        gradient = np.matmul(design, weighted)
        return -gradient.real, float(np.max(np.abs(gradient.imag)))

    def info(self) -> dict:
        return {"backend": self.backend, "active_modes": int(len(self.modes))}


# --------------------------------------------------------------------------
# optional dependencies


def _finufft():
    try:
        import finufft
    except ImportError as error:  # pragma: no cover - depends on environment
        raise ImportError(
            "this force backend needs finufft: pip install 'coulomb-flow[ewald]'"
        ) from error
    return finufft


def _special():
    try:
        from scipy import special
    except ImportError as error:  # pragma: no cover
        raise ImportError("this force backend needs scipy: pip install 'coulomb-flow[ewald]'") from error
    return special


def _ckdtree():
    try:
        from scipy.spatial import cKDTree
    except ImportError as error:  # pragma: no cover
        raise ImportError("this force backend needs scipy: pip install 'coulomb-flow[ewald]'") from error
    return cKDTree


def centered_mode_grid(radius: int):
    """``mx, my, |k|^2`` on the centered ``(2R+1)^2`` grid used by FINUFFT."""
    k = np.arange(-int(radius), int(radius) + 1, dtype=np.int64)
    mx, my = np.meshgrid(k, k, indexing="ij")
    return mx, my, mx.astype(np.float64) ** 2 + my.astype(np.float64) ** 2


def nufft_coefficients(x: np.ndarray, radius: int, eps: float, nthreads: int = 1) -> np.ndarray:
    """``mu_hat`` on the centered grid for one configuration ``x`` of shape ``(N, 2)``."""
    x = np.asarray(x, dtype=np.float64)
    strengths = np.full(x.shape[0], 1.0 / float(x.shape[0]), dtype=np.complex128)
    return _finufft().nufft2d1(
        np.ascontiguousarray(TWOPI * x[:, 0]),
        np.ascontiguousarray(TWOPI * x[:, 1]),
        strengths,
        (2 * int(radius) + 1, 2 * int(radius) + 1),
        eps=float(eps),
        isign=-1,
        nthreads=int(nthreads),
    )


def nufft_gradient(
    x: np.ndarray, coeff_x: np.ndarray, coeff_y: np.ndarray, eps: float, nthreads: int = 1
) -> Tuple[np.ndarray, float]:
    """Evaluate two centered Fourier series at ``x``; return real values and max |imag|."""
    x = np.asarray(x, dtype=np.float64)
    coeff = np.ascontiguousarray(
        np.stack([np.asarray(coeff_x, np.complex128), np.asarray(coeff_y, np.complex128)], axis=0)
    )
    values = _finufft().nufft2d2(
        np.ascontiguousarray(TWOPI * x[:, 0]),
        np.ascontiguousarray(TWOPI * x[:, 1]),
        coeff,
        eps=float(eps),
        isign=1,
        nthreads=int(nthreads),
    )
    return np.column_stack([values[0].real, values[1].real]), float(np.max(np.abs(values.imag)))


# --------------------------------------------------------------------------
# NUFFT spectral backend (same model as SpectralForce)


class NufftSpectralForce:
    """Force of a finite-Fourier model evaluated with NUFFT to tolerance ``eps``.

    Same model and same answer as :class:`SpectralForce` (to ``eps``), with
    ``O(N + M log M)`` cost instead of an ``N x M`` design matrix.
    """

    backend = "nufft"

    def __init__(self, model: Model, eps: float = 1.0e-11, nthreads: int = 1):
        interaction = model.require_finite_fourier()
        self.model = model
        self.eps = float(eps)
        self.nthreads = int(nthreads)
        self.radius = int(interaction.force_cutoff)
        self.mx, self.my, _ = centered_mode_grid(self.radius)
        modes = np.stack([self.mx, self.my], axis=-1).reshape(-1, 2)
        self.khat = interaction.kernel_hat(modes).reshape(self.mx.shape)
        self.pi_hat = model.target.hats(modes).reshape(self.mx.shape)

    def __call__(self, positions: np.ndarray) -> Tuple[np.ndarray, float]:
        positions = np.asarray(positions, dtype=np.float64)
        velocity = np.empty_like(positions)
        residue = 0.0
        for b in range(positions.shape[0]):
            diff = nufft_coefficients(positions[b], self.radius, self.eps, self.nthreads) - self.pi_hat
            grad, imag = nufft_gradient(
                positions[b],
                1j * TWOPI * self.mx * self.khat * diff,
                1j * TWOPI * self.my * self.khat * diff,
                self.eps,
                self.nthreads,
            )
            velocity[b] = -grad
            residue = max(residue, imag)
        return velocity, residue

    def info(self) -> dict:
        return {"backend": self.backend, "nufft_eps": self.eps, "radius": self.radius}


# --------------------------------------------------------------------------
# Ewald backend for the untruncated Riesz kernel


def upper_incomplete_gamma(a: float, x: np.ndarray) -> np.ndarray:
    """Upper incomplete ``Gamma(a, x)`` for any real ``a`` (recurrence for ``a <= 0``)."""
    special = _special()
    x = np.asarray(x, dtype=np.float64)
    if np.any(x <= 0.0):
        raise ValueError("upper_incomplete_gamma requires x > 0")
    if abs(float(a)) < 1.0e-13:
        return special.exp1(x)
    if a > 0.0:
        return special.gamma(a) * special.gammaincc(a, x)
    shifted, n_shift = float(a), 0
    while shifted <= 0.0:
        shifted += 1.0
        n_shift += 1
    value = special.gamma(shifted) * special.gammaincc(shifted, x)
    current = shifted
    for _ in range(n_shift):
        lower = current - 1.0
        if abs(lower) < 1.0e-13:
            value = special.exp1(x)
        else:
            value = (value - np.power(x, lower) * np.exp(-x)) / lower
        current = lower
    return value


def real_space_pair_gradient(diff: np.ndarray, s: float, eta: float, normalization: float) -> np.ndarray:
    """``grad K_real`` at separations ``diff`` (minimum image, nonzero)."""
    diff = np.asarray(diff, dtype=np.float64)
    r2 = np.sum(diff * diff, axis=1)
    if np.any(r2 <= 0.0):
        raise ValueError("real-space gradient received a zero separation")
    z = r2 / (4.0 * float(eta))
    if abs(float(s) - 1.0) < 1.0e-14:
        return -float(normalization) * (np.exp(-z) / r2)[:, None] * diff / (2.0 * np.pi)
    p = 2.0 * float(s) - 2.0
    q = 1.0 - float(s)
    radial = p * np.power(r2, 0.5 * p - 1.0) * upper_incomplete_gamma(q, z)
    radial -= 2.0 * (4.0 * float(eta)) ** (float(s) - 1.0) * np.exp(-z) / r2
    prefactor = float(normalization) * (4.0 ** (-float(s))) * (np.pi**-1.0) / _special().gamma(float(s))
    return prefactor * radial[:, None] * diff


class EwaldRieszForce:
    """Force of the untruncated periodic Riesz model by Ewald summation.

    ``K = K_real + K_rec`` with ``K_rec_hat = K_hat * Q(s, 4 pi^2 eta |k|^2)``
    (``Q`` = regularized upper incomplete gamma).  ``eta = eta_factor / N``.
    Both tails are cut where their Gaussian factor is ``exp(-z_cut)``: the
    reciprocal sum at ``4 pi^2 eta R^2 = z_cut`` and the real sum at
    ``r^2 = 4 eta z_cut``.  The real cutoff must stay below half the box so
    that the minimum image is the only image inside it; otherwise the
    tolerance cannot be met and construction fails.
    """

    backend = "ewald"

    def __init__(
        self,
        model: Model,
        N: int,
        eta_factor: float = 0.25,
        z_cut: float = 28.0,
        eps: float = 1.0e-11,
        nthreads: int = 1,
    ):
        if not isinstance(model.interaction, RieszInteraction):
            raise TypeError(
                "the Ewald backend computes the untruncated Riesz kernel; a finite-Fourier "
                "Interaction is a different model (use force_backend='spectral' or 'nufft')"
            )
        special = _special()
        self.model = model
        self.N = int(N)
        self.s = float(model.interaction.s)
        self.normalization = float(model.interaction.normalization)
        self.eta = float(eta_factor) / float(self.N)
        self.eta_factor = float(eta_factor)
        self.z_cut = float(z_cut)
        self.eps = float(eps)
        self.nthreads = int(nthreads)
        self.real_cutoff = math.sqrt(4.0 * self.eta * self.z_cut)
        if self.real_cutoff >= 0.5:
            raise ValueError(
                f"real-space cutoff {self.real_cutoff:.3f} >= 1/2 for N={self.N}: the Ewald "
                f"tail exp(-{self.z_cut:g}) is not reachable with one image. Lower eta_factor "
                f"below {0.25 * self.N / (4.0 * self.z_cut):.4g} (cost moves to Fourier space)."
            )
        self.radius = int(math.ceil(math.sqrt(self.z_cut / (FOURPI2 * self.eta))))
        self.mx, self.my, norm2 = centered_mode_grid(self.radius)
        khat_full = model.interaction.symbol(norm2)
        damping = np.zeros_like(norm2)
        nonzero = norm2 > 0.0
        damping[nonzero] = special.gammaincc(self.s, FOURPI2 * norm2[nonzero] * self.eta)
        self.khat_reciprocal = khat_full * damping
        # The target is a trigonometric polynomial: its potential is an exact finite sum.
        target_modes = np.asarray(sorted(model.target.coefficients), dtype=np.int64).reshape(-1, 2)
        self.target_modes = target_modes
        weights = model.interaction.symbol(np.sum(target_modes.astype(np.float64) ** 2, axis=1))
        self.target_gradient_coefficients = (
            1j * TWOPI * target_modes.astype(np.float64) * (weights * model.target.hats(target_modes))[:, None]
        )

    def target_gradient(self, x: np.ndarray) -> np.ndarray:
        if len(self.target_modes) == 0:
            return np.zeros_like(x)
        phase = np.exp(1j * TWOPI * (x @ self.target_modes.T.astype(np.float64)))
        return (phase @ self.target_gradient_coefficients).real

    def real_space_gradient(self, x: np.ndarray) -> Tuple[np.ndarray, int, float]:
        """``(1/N) sum_j grad K_real(x_i - x_j)``, pair count, minimum separation."""
        gradient = np.zeros_like(x)
        pairs = _ckdtree()(x, boxsize=1.0).query_pairs(self.real_cutoff, output_type="ndarray")
        if pairs.size == 0:
            return gradient, 0, float("nan")
        diff = x[pairs[:, 0]] - x[pairs[:, 1]]
        diff -= np.round(diff)
        r2 = np.sum(diff * diff, axis=1)
        keep = r2 > 0.0
        pairs, diff, r2 = pairs[keep], diff[keep], r2[keep]
        if r2.size == 0:
            return gradient, 0, float("nan")
        pair_gradient = real_space_pair_gradient(diff, self.s, self.eta, self.normalization)
        np.add.at(gradient, pairs[:, 0], pair_gradient)
        np.add.at(gradient, pairs[:, 1], -pair_gradient)
        return gradient / float(x.shape[0]), int(r2.size), math.sqrt(float(np.min(r2)))

    def velocity(self, x: np.ndarray) -> Tuple[np.ndarray, float, dict]:
        """Velocity for one configuration ``x`` of shape ``(N, 2)``."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] != self.N:
            raise ValueError("particle count differs from the one eta was set for")
        mu_hat = nufft_coefficients(x, self.radius, self.eps, self.nthreads)
        reciprocal, imag = nufft_gradient(
            x,
            1j * TWOPI * self.mx * self.khat_reciprocal * mu_hat,
            1j * TWOPI * self.my * self.khat_reciprocal * mu_hat,
            self.eps,
            self.nthreads,
        )
        real, pair_count, min_pair = self.real_space_gradient(x)
        velocity = -(real + reciprocal) + self.target_gradient(x)
        return velocity, imag, {"real_pairs": pair_count, "min_pair": min_pair}

    def __call__(self, positions: np.ndarray) -> Tuple[np.ndarray, float]:
        positions = np.asarray(positions, dtype=np.float64)
        velocity = np.empty_like(positions)
        residue = 0.0
        # Smallest pair distance per configuration (inf if no pair lies within the real cutoff);
        # the particle integrator uses it to refuse steps that cannot resolve a close pair.
        min_pair = np.full(positions.shape[0], np.inf)
        for b in range(positions.shape[0]):
            velocity[b], imag, detail = self.velocity(positions[b])
            residue = max(residue, imag)
            if math.isfinite(detail["min_pair"]):
                min_pair[b] = detail["min_pair"]
        self.last_min_pair = min_pair
        return velocity, residue

    def info(self) -> dict:
        return {
            "backend": self.backend,
            "eta_factor": self.eta_factor,
            "eta": self.eta,
            "z_cut": self.z_cut,
            "real_cutoff": self.real_cutoff,
            "reciprocal_radius": self.radius,
            "nufft_eps": self.eps,
        }


# --------------------------------------------------------------------------


ForceBackend = Callable[[np.ndarray], Tuple[np.ndarray, float]]


def make_force(
    model: Model,
    N: int,
    backend: str = "spectral",
    nufft_eps: float = 1.0e-11,
    ewald_eta_factor: float = 0.25,
    ewald_z_cut: float = 28.0,
    nthreads: int = 1,
):
    if backend == "spectral":
        return SpectralForce(model)
    if backend == "nufft":
        return NufftSpectralForce(model, eps=nufft_eps, nthreads=nthreads)
    if backend == "ewald":
        return EwaldRieszForce(
            model, N, eta_factor=ewald_eta_factor, z_cut=ewald_z_cut, eps=nufft_eps, nthreads=nthreads
        )
    raise ValueError(f"unknown force backend {backend!r}; expected spectral, nufft or ewald")
