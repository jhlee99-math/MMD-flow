"""Finite-Fourier Coulomb interaction (the *dynamics* kernel).

The model kernel is ``K_hat[k] = chi(k) / |2 pi k|^2`` for ``k != 0``.  The
multiplier ``chi`` and its cutoff are part of the mathematical model, not a
numerical tolerance: changing them changes the flow being studied.
Evaluation kernels live in ``coulomb_flow.evaluation`` and are independent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from .domain import TWOPI, square_modes


TAPERS = ("cosine50", "hard", "hard_square")


def multiplier(
    modes: np.ndarray,
    cutoff: int,
    taper: str = "cosine50",
    theta: float = 0.5,
) -> np.ndarray:
    """Evaluate ``chi`` on integer modes (any leading shape, last axis 2).

    * ``cosine50``: 1 for ``|k| <= theta*cutoff``, raised-cosine taper to 0 at
      ``|k| = cutoff`` (Euclidean radius).
    * ``hard``: indicator of ``|k| <= cutoff`` (Euclidean radius).
    * ``hard_square``: indicator of ``|k|_inf <= cutoff``.
    """
    modes = np.asarray(modes, dtype=np.float64)
    cutoff = float(cutoff)
    if taper == "hard_square":
        return (np.max(np.abs(modes), axis=-1) <= cutoff).astype(np.float64)
    radius = np.sqrt(np.sum(modes * modes, axis=-1))
    if taper == "hard":
        return (radius <= cutoff).astype(np.float64)
    if taper != "cosine50":
        raise ValueError(f"unknown taper {taper!r}; expected one of {TAPERS}")
    if not 0.0 < float(theta) < 1.0:
        raise ValueError("theta must lie strictly between zero and one")
    out = np.zeros_like(radius, dtype=np.float64)
    flat = radius <= float(theta) * cutoff
    taper_mask = (radius > float(theta) * cutoff) & (radius <= cutoff)
    out[flat] = 1.0
    scaled = (radius[taper_mask] - float(theta) * cutoff) / (
        cutoff - float(theta) * cutoff
    )
    out[taper_mask] = 0.5 * (1.0 + np.cos(math.pi * scaled))
    return out


@dataclass(frozen=True)
class Interaction:
    """Coulomb interaction truncated by a Fourier multiplier."""

    force_cutoff: int = 12
    taper: str = "cosine50"
    theta: float = 0.5

    def __post_init__(self) -> None:
        if self.taper not in TAPERS:
            raise ValueError(f"unknown taper {self.taper!r}; expected one of {TAPERS}")

    def chi(self, modes: np.ndarray) -> np.ndarray:
        return multiplier(modes, self.force_cutoff, self.taper, self.theta)

    def active_modes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Nonzero modes with ``chi > 0`` and their multiplier values."""
        modes = square_modes(int(self.force_cutoff), include_zero=False)
        chi = self.chi(modes)
        keep = chi > 0.0
        return modes[keep], chi[keep]

    def kernel_hat(self, modes: np.ndarray) -> np.ndarray:
        """``chi(k) / |2 pi k|^2``, with 0 at ``k = 0``."""
        modes = np.asarray(modes)
        lap = (TWOPI**2) * np.sum(modes.astype(np.float64) ** 2, axis=-1)
        out = np.zeros_like(lap)
        nonzero = lap > 0.0
        out[nonzero] = self.chi(modes)[nonzero] / lap[nonzero]
        return out

    def identity(self) -> dict:
        return {
            "kernel": "coulomb",
            "force_cutoff": int(self.force_cutoff),
            "taper": str(self.taper),
            "theta": float(self.theta),
        }


FOURPI2 = TWOPI * TWOPI


@dataclass(frozen=True)
class RieszInteraction:
    """Untruncated periodic Riesz kernel (a different model from :class:`Interaction`).

    ``K_hat[k] = c_s (4 pi^2 |k|^2)^(-s)`` for ``k != 0``, with ``c_s`` chosen so
    that ``K_hat`` at ``|k| = 1`` equals the Coulomb value ``1/(4 pi^2)``.
    ``s = 1`` is the full periodic Coulomb kernel.  There is no Fourier cutoff:
    the force has infinitely many modes and is evaluated by Ewald summation,
    whose splitting parameter and tail tolerance are numerical settings of the
    solver, not of this model.
    """

    s: float = 1.0

    def __post_init__(self) -> None:
        if not float(self.s) > 0.0:
            raise ValueError("Riesz exponent s must be positive")

    @property
    def normalization(self) -> float:
        raw_one = float(np.power(FOURPI2 * np.asarray([1.0]), -float(self.s))[0])
        return (1.0 / FOURPI2) / raw_one

    def symbol(self, norm2: np.ndarray) -> np.ndarray:
        """``K_hat`` as a function of the integer ``|k|^2``; 0 at ``k = 0``."""
        norm2 = np.asarray(norm2, dtype=np.float64)
        out = np.zeros_like(norm2)
        nonzero = norm2 > 0.0
        out[nonzero] = (FOURPI2 * norm2[nonzero]) ** (-float(self.s))
        return self.normalization * out

    def identity(self) -> dict:
        return {
            "kernel": "riesz",
            "s": float(self.s),
            "normalization": "K_hat(|k|=1) = 1/(4 pi^2)",
            "fourier_cutoff": None,
        }
