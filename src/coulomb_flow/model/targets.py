"""Trigonometric-polynomial densities used as targets and initial laws."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np

from .domain import Mode, TWOPI


@dataclass(frozen=True)
class TrigDensity:
    """A real density ``1 + sum_{k != 0} c_k exp(2 pi i k.x)``."""

    name: str
    coefficients: Mapping[Mode, complex]

    @classmethod
    def from_positive_half(
        cls, name: str, terms: Iterable[Tuple[Mode, float]]
    ) -> "TrigDensity":
        coefficients: Dict[Mode, complex] = {}
        for mode, coefficient in terms:
            mode = (int(mode[0]), int(mode[1]))
            if mode == (0, 0):
                raise ValueError("the zero coefficient is fixed to one")
            reflected = (-mode[0], -mode[1])
            coefficients[mode] = coefficients.get(mode, 0.0) + complex(coefficient)
            coefficients[reflected] = coefficients.get(reflected, 0.0) + complex(
                coefficient
            ).conjugate()
        return cls(name=name, coefficients=coefficients)

    def scaled_perturbation(self, amplitude: float, name: str | None = None):
        return TrigDensity(
            name=name or f"{self.name}_a{float(amplitude):g}",
            coefficients={m: float(amplitude) * v for m, v in self.coefficients.items()},
        )

    def hat(self, mode: Mode) -> complex:
        mode = (int(mode[0]), int(mode[1]))
        if mode == (0, 0):
            return 1.0 + 0.0j
        return complex(self.coefficients.get(mode, 0.0 + 0.0j))

    def hats(self, modes: np.ndarray) -> np.ndarray:
        return np.asarray(
            [self.hat((int(m[0]), int(m[1]))) for m in modes], dtype=np.complex128
        )

    def values(self, grid: int) -> np.ndarray:
        x = np.arange(int(grid), dtype=np.float64) / float(grid)
        xx, yy = np.meshgrid(x, x, indexing="ij")
        values = np.ones((int(grid), int(grid)), dtype=np.complex128)
        for (mx, my), coefficient in self.coefficients.items():
            values += coefficient * np.exp(1j * TWOPI * (mx * xx + my * yy))
        imaginary = float(np.max(np.abs(values.imag)))
        if imaginary > 2.0e-13:
            raise AssertionError(f"{self.name}: reality error {imaginary:.3e}")
        return values.real

    def values_at_points(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        values = np.ones(points.shape[:-1], dtype=np.complex128)
        for (mx, my), coefficient in self.coefficients.items():
            phase = TWOPI * (mx * points[..., 0] + my * points[..., 1])
            values += coefficient * np.exp(1j * phase)
        imaginary = float(np.max(np.abs(values.imag))) if values.size else 0.0
        if imaginary > 2.0e-13:
            raise AssertionError(f"{self.name}: pointwise reality error {imaginary:.3e}")
        return values.real

    def bounds(self, grid: int = 512) -> Tuple[float, float]:
        values = self.values(int(grid))
        return float(np.min(values)), float(np.max(values))

    def identity(self) -> dict:
        terms = sorted(self.coefficients.items())
        return {
            "name": self.name,
            "coefficients": [
                [int(m[0]), int(m[1]), float(complex(c).real), float(complex(c).imag)]
                for m, c in terms
            ],
        }


def uniform() -> TrigDensity:
    return TrigDensity(name="uniform", coefficients={})


def pi1(amplitude: float = 1.0) -> TrigDensity:
    base = TrigDensity.from_positive_half(
        "pi1",
        [((1, 0), 0.15), ((0, 1), 0.15), ((1, 1), 0.05), ((1, -1), 0.05)],
    )
    return base.scaled_perturbation(float(amplitude), f"pi1_a{float(amplitude):g}")


def band4() -> TrigDensity:
    return TrigDensity.from_positive_half("band4", [((4, 0), 0.25)])


def target_preset(name: str, amplitude: float = 1.0) -> TrigDensity:
    if name == "uniform":
        return uniform()
    if name == "pi1":
        return pi1(float(amplitude))
    raise ValueError(f"unknown target preset {name!r}")


def initial_preset(name: str, target: TrigDensity) -> TrigDensity:
    if name == "uniform":
        return uniform()
    if name == "band4":
        return band4()
    if name in {"pi", "at_target"}:
        return TrigDensity(name=f"at_{target.name}", coefficients=dict(target.coefficients))
    raise ValueError(f"unknown initial preset {name!r}")
