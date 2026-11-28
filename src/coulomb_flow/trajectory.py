"""Stored computation results: the contract shared by every layer.

This module imports nothing from the rest of ``coulomb_flow``.  Solvers
produce these objects, evaluators consume them, and ``runrecord`` writes
them.  Evaluators therefore never need a solver to answer a new question
about an existing run.

Three result types are kept separate on purpose:

* :class:`ParticleModeTrajectory` -- empirical Fourier coefficients of a seed
  ensemble of particle systems (positions are optional);
* :class:`MeanFieldTrajectory` -- Fourier coefficients of the mean-field PDE
  solution ``rho_t`` and of the target ``pi``;
* :class:`CovariancePrediction` / :class:`TwoTimePrediction` -- Gaussian
  fluctuation predictions from the linearized equation.

They share only the time axis, a model identity (a plain JSON-ready dict
written by ``coulomb_flow.model.Model.identity``) and the Fourier convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


FOURIER_CONVENTION = (
    "unit torus [0,1)^2; f(x) = sum_k f_hat[k] exp(2 pi i k.x); "
    "mu_hat[k] = (1/N) sum_j exp(-2 pi i k.x_j); mode order = square_modes"
)

FLUCTUATION_SCALING = "eta = sqrt(N) * (mu_hat - rho_hat); covariance E[eta eta^*]"


class IncompatibleResultsError(ValueError):
    """Two stored results do not describe the same model or convention."""


class MissingPositionsError(ValueError):
    """A position-based evaluation was requested on a mode-only trajectory."""


def same_identity(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Compare two model identities after JSON normalisation."""
    return _canonical(a) == _canonical(b)


def require_compatible(*results: Any) -> None:
    """Raise unless every result shares model identity and convention."""
    if len(results) < 2:
        return
    first = results[0]
    for other in results[1:]:
        if other.convention != first.convention:
            raise IncompatibleResultsError(
                f"Fourier convention differs: {first.convention!r} vs "
                f"{other.convention!r}"
            )
        if _canonical(other.model_id) != _canonical(first.model_id):
            raise IncompatibleResultsError(
                "model identity differs:\n"
                f"  {type(first).__name__}: {_canonical(first.model_id)}\n"
                f"  {type(other).__name__}: {_canonical(other.model_id)}"
            )


def mode_indices(available: np.ndarray, requested: np.ndarray) -> np.ndarray:
    """Positions of ``requested`` modes inside ``available``; error if absent."""
    lookup = {(int(m[0]), int(m[1])): i for i, m in enumerate(available)}
    missing = [
        (int(m[0]), int(m[1]))
        for m in requested
        if (int(m[0]), int(m[1])) not in lookup
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} requested modes are not stored, e.g. {missing[:3]}"
        )
    return np.asarray(
        [lookup[(int(m[0]), int(m[1]))] for m in requested], dtype=np.int64
    )


@dataclass
class ParticleModeTrajectory:
    """Seed ensemble of particle systems observed through Fourier modes.

    ``mu_hat`` has shape ``(seeds, times, modes)``.  ``positions`` is either
    ``None`` (mode-only storage) or ``(seeds, times, N, 2)``.
    """

    N: int
    seeds: np.ndarray
    times: np.ndarray
    modes: np.ndarray
    mu_hat: np.ndarray
    model_id: Dict[str, Any]
    solver: Dict[str, Any]
    positions: Optional[np.ndarray] = None
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    convention: str = FOURIER_CONVENTION

    def require_positions(self) -> np.ndarray:
        if self.positions is None:
            raise MissingPositionsError(
                "this particle trajectory stores Fourier modes only; "
                "position-based quantities (e.g. W2) cannot be computed from it. "
                "Re-run the particle solver with store_positions=True."
            )
        return self.positions

    def save(self, path: Path) -> None:
        arrays = {
            "seeds": np.asarray(self.seeds, dtype=np.int64),
            "times": np.asarray(self.times, dtype=np.float64),
            "modes": np.asarray(self.modes, dtype=np.int64),
            "mu_hat": self.mu_hat,
        }
        if self.positions is not None:
            arrays["positions"] = self.positions
        _save(
            path,
            "ParticleModeTrajectory",
            arrays,
            {
                "N": int(self.N),
                "model_id": self.model_id,
                "solver": self.solver,
                "diagnostics": self.diagnostics,
                "convention": self.convention,
            },
        )

    @classmethod
    def load(cls, path: Path) -> "ParticleModeTrajectory":
        arrays, meta = _load(path, "ParticleModeTrajectory")
        return cls(
            N=int(meta["N"]),
            seeds=arrays["seeds"],
            times=arrays["times"],
            modes=arrays["modes"],
            mu_hat=arrays["mu_hat"],
            positions=arrays.get("positions"),
            model_id=meta["model_id"],
            solver=meta["solver"],
            diagnostics=meta["diagnostics"],
            convention=meta["convention"],
        )


@dataclass
class MeanFieldTrajectory:
    """Stored Fourier coefficients of the mean-field solution.

    ``rho_hat`` has shape ``(times, modes)`` over ``modes`` (zero mode
    included); ``pi_hat`` holds the target on the same modes.
    """

    times: np.ndarray
    modes: np.ndarray
    rho_hat: np.ndarray
    pi_hat: np.ndarray
    model_id: Dict[str, Any]
    solver: Dict[str, Any]
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    convention: str = FOURIER_CONVENTION

    @property
    def max_mode(self) -> int:
        return int(np.max(np.abs(self.modes)))

    def coefficients(self, time_value: float) -> np.ndarray:
        """Linearly interpolate the stored coefficients in time."""
        t = float(np.clip(time_value, self.times[0], self.times[-1]))
        right = int(np.searchsorted(self.times, t, side="right"))
        if right <= 0:
            return self.rho_hat[0]
        if right >= len(self.times):
            return self.rho_hat[-1]
        left = right - 1
        span = float(self.times[right] - self.times[left])
        if span <= 0.0:
            return self.rho_hat[left]
        weight = (t - float(self.times[left])) / span
        return (1.0 - weight) * self.rho_hat[left] + weight * self.rho_hat[right]

    def at(self, modes: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Coefficients on ``modes`` at ``times``; shape ``(times, modes)``."""
        indices = mode_indices(self.modes, modes)
        return np.asarray(
            [self.coefficients(float(t))[indices] for t in times],
            dtype=np.complex128,
        )

    def save(self, path: Path) -> None:
        _save(
            path,
            "MeanFieldTrajectory",
            {
                "times": self.times,
                "modes": self.modes,
                "rho_hat": self.rho_hat,
                "pi_hat": self.pi_hat,
            },
            {
                "model_id": self.model_id,
                "solver": self.solver,
                "diagnostics": self.diagnostics,
                "convention": self.convention,
            },
        )

    @classmethod
    def load(cls, path: Path) -> "MeanFieldTrajectory":
        arrays, meta = _load(path, "MeanFieldTrajectory")
        return cls(
            times=arrays["times"],
            modes=arrays["modes"],
            rho_hat=arrays["rho_hat"],
            pi_hat=arrays["pi_hat"],
            model_id=meta["model_id"],
            solver=meta["solver"],
            diagnostics=meta["diagnostics"],
            convention=meta["convention"],
        )


@dataclass
class CovariancePrediction:
    """Equal-time Gaussian covariance prediction on recorded modes.

    ``covariance`` has shape ``(times, modes, modes)``.  ``anchors`` maps an
    anchor time to the full computation-band covariance, needed only to
    start a two-time propagation.
    """

    times: np.ndarray
    modes: np.ndarray
    covariance: np.ndarray
    model_id: Dict[str, Any]
    solver: Dict[str, Any]
    anchors: Dict[float, np.ndarray] = field(default_factory=dict)
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    convention: str = FOURIER_CONVENTION
    scaling: str = FLUCTUATION_SCALING

    def save(self, path: Path) -> None:
        arrays = {
            "times": self.times,
            "modes": self.modes,
            "covariance": self.covariance,
        }
        anchor_times = sorted(self.anchors)
        for index, anchor in enumerate(anchor_times):
            arrays[f"anchor_{index}"] = self.anchors[anchor]
        _save(
            path,
            "CovariancePrediction",
            arrays,
            {
                "model_id": self.model_id,
                "solver": self.solver,
                "anchor_times": [float(a) for a in anchor_times],
                "diagnostics": self.diagnostics,
                "convention": self.convention,
                "scaling": self.scaling,
            },
        )

    @classmethod
    def load(cls, path: Path) -> "CovariancePrediction":
        arrays, meta = _load(path, "CovariancePrediction")
        anchors = {
            float(a): arrays[f"anchor_{i}"]
            for i, a in enumerate(meta["anchor_times"])
        }
        return cls(
            times=arrays["times"],
            modes=arrays["modes"],
            covariance=arrays["covariance"],
            anchors=anchors,
            model_id=meta["model_id"],
            solver=meta["solver"],
            diagnostics=meta["diagnostics"],
            convention=meta["convention"],
            scaling=meta["scaling"],
        )


@dataclass
class StationaryState:
    """Stationary mean-field density ``rho_infinity`` of a positive-temperature model.

    ``rho_infinity = exp(phi) / Z``, where ``phi_hat`` lives exactly on the
    interaction's active modes ``phi_modes``, so ``phi_hat`` determines it at
    any resolution.  ``rho_hat`` holds its coefficients on ``modes`` (zero mode
    included); ``pi_hat`` holds the target on the same modes.
    """

    modes: np.ndarray
    rho_hat: np.ndarray
    pi_hat: np.ndarray
    phi_modes: np.ndarray
    phi_hat: np.ndarray
    model_id: Dict[str, Any]
    solver: Dict[str, Any]
    convention: str = FOURIER_CONVENTION

    @property
    def max_mode(self) -> int:
        return int(np.max(np.abs(self.modes)))

    def at(self, modes: np.ndarray) -> np.ndarray:
        return self.rho_hat[mode_indices(self.modes, modes)]

    def save(self, path: Path) -> None:
        _save(
            path,
            "StationaryState",
            {
                "modes": self.modes,
                "rho_hat": self.rho_hat,
                "pi_hat": self.pi_hat,
                "phi_modes": self.phi_modes,
                "phi_hat": self.phi_hat,
            },
            {"model_id": self.model_id, "solver": self.solver, "convention": self.convention},
        )

    @classmethod
    def load(cls, path: Path) -> "StationaryState":
        arrays, meta = _load(path, "StationaryState")
        return cls(
            modes=arrays["modes"],
            rho_hat=arrays["rho_hat"],
            pi_hat=arrays["pi_hat"],
            phi_modes=arrays["phi_modes"],
            phi_hat=arrays["phi_hat"],
            model_id=meta["model_id"],
            solver=meta["solver"],
            convention=meta["convention"],
        )


@dataclass
class TwoTimePrediction:
    """Predicted ``Cov(eta_t, eta_s)`` for ``t >= s = anchor`` on recorded modes."""

    anchor: float
    times: np.ndarray
    modes: np.ndarray
    cross_covariance: np.ndarray
    model_id: Dict[str, Any]
    solver: Dict[str, Any]
    convention: str = FOURIER_CONVENTION
    scaling: str = FLUCTUATION_SCALING

    def save(self, path: Path) -> None:
        _save(
            path,
            "TwoTimePrediction",
            {
                "times": self.times,
                "modes": self.modes,
                "cross_covariance": self.cross_covariance,
            },
            {
                "anchor": float(self.anchor),
                "model_id": self.model_id,
                "solver": self.solver,
                "convention": self.convention,
                "scaling": self.scaling,
            },
        )

    @classmethod
    def load(cls, path: Path) -> "TwoTimePrediction":
        arrays, meta = _load(path, "TwoTimePrediction")
        return cls(
            anchor=float(meta["anchor"]),
            times=arrays["times"],
            modes=arrays["modes"],
            cross_covariance=arrays["cross_covariance"],
            model_id=meta["model_id"],
            solver=meta["solver"],
            convention=meta["convention"],
            scaling=meta["scaling"],
        )


# --------------------------------------------------------------------------
# storage helpers


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return [value.real, value.imag]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(json_ready(value), sort_keys=True)


def _save(path: Path, kind: str, arrays: Dict[str, np.ndarray], meta: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"kind": kind, **json_ready(meta)}, sort_keys=True)
    np.savez_compressed(path, __meta__=np.asarray(header), **arrays)


def _load(path: Path, kind: str):
    with np.load(Path(path), allow_pickle=False) as payload:
        meta = json.loads(str(payload["__meta__"]))
        arrays = {k: payload[k] for k in payload.files if k != "__meta__"}
    if meta.get("kind") != kind:
        raise TypeError(f"{path} holds {meta.get('kind')!r}, not {kind!r}")
    return arrays, meta
