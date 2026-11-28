"""The unit two-torus and its integer Fourier modes.

Convention: ``f(x) = sum_k f_hat[k] exp(2 pi i k.x)`` on ``[0, 1)^2``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np


TWOPI = 2.0 * math.pi
Mode = Tuple[int, int]


def square_modes(radius: int, include_zero: bool = False) -> np.ndarray:
    """Integer modes with ``|k|_inf <= radius``, sorted by ``|k|^2`` then lexically."""
    modes = [
        (i, j)
        for i in range(-int(radius), int(radius) + 1)
        for j in range(-int(radius), int(radius) + 1)
        if include_zero or i != 0 or j != 0
    ]
    modes.sort(key=lambda z: (z[0] * z[0] + z[1] * z[1], z[0], z[1]))
    return np.asarray(modes, dtype=np.int64)


@dataclass(frozen=True)
class ModeBand:
    """The nonzero square Fourier band ``0 < |k|_inf <= radius``."""

    radius: int
    modes: np.ndarray
    index: Dict[Mode, int]
    laplacian: np.ndarray  # eigenvalue of -Laplacian, |2 pi k|^2

    @classmethod
    def create(cls, radius: int) -> "ModeBand":
        modes = square_modes(int(radius), include_zero=False)
        index = {tuple(int(v) for v in mode): idx for idx, mode in enumerate(modes)}
        laplacian = (TWOPI**2) * np.sum(modes.astype(np.float64) ** 2, axis=1)
        return cls(radius=int(radius), modes=modes, index=index, laplacian=laplacian)

    def __len__(self) -> int:
        return int(self.modes.shape[0])
