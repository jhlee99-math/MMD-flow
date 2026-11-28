"""Small statistical helpers that act on already-computed numbers."""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np


def loglog_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """Least-squares slope of ``log y`` on ``log x`` over finite positive pairs."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    lx, ly = np.log(x[mask]), np.log(y[mask])
    if lx.size < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan"), "n": int(lx.size)}
    design = np.column_stack([lx, np.ones_like(lx)])
    slope, intercept = np.linalg.lstsq(design, ly, rcond=None)[0]
    residual = ly - (slope * lx + intercept)
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 1.0,
        "n": int(lx.size),
    }


def n_scaling_rows(
    times: Sequence[float],
    N_list: Sequence[int],
    quantities: Mapping[str, np.ndarray],
) -> List[Dict]:
    """Fixed-time log-log slope in N for each quantity.

    ``quantities[name]`` has shape ``(len(N_list), len(times))``.  Each row is
    a fixed-time slope; it is not a slope of a time maximum or of a moving
    clock.
    """
    rows = []
    for i, t in enumerate(times):
        for name, values in quantities.items():
            fit = loglog_fit(N_list, np.asarray(values)[:, i])
            rows.append(
                {"t": float(t), "quantity": name, "slope": fit["slope"], "r2": fit["r2"], "n_points": fit["n"]}
            )
    return rows


# --------------------------------------------------------------------------
# paired bootstrap over families


Statistic = Callable[[np.ndarray], np.ndarray]


def mean_statistic(values: np.ndarray) -> np.ndarray:
    """Mean over families (last axis)."""
    return np.mean(values, axis=-1)


def root_mean_statistic(values: np.ndarray) -> np.ndarray:
    """``sqrt(mean)`` over families, e.g. an RMS from per-family squared errors."""
    return np.sqrt(np.mean(values, axis=-1))


def paired_bootstrap(
    per_family: Mapping[str, Sequence[float]],
    statistic: Statistic = mean_statistic,
    contrasts: Sequence[Tuple[str, str]] = (),
    resamples: int = 10000,
    seed: int = 20260731,
    confidence: float = 0.95,
) -> List[Dict[str, float]]:
    """Percentile bootstrap that resamples *families*, shared across arms.

    ``per_family[arm][r]`` must belong to family ``r`` for every arm: the
    same initial points, sample pools and Brownian paths.  Each resample
    draws one set of family indices and applies it to every arm, so a
    contrast ``(first, second)`` is ``statistic(second) - statistic(first)``
    on the *same* resampled families.  That keeps the between-family
    correlation that unpaired intervals would throw away.

    ``statistic`` maps an array ``(..., families)`` to ``(...)``.  The
    indices are ``default_rng(seed).integers(0, F, size=(resamples, F))``.
    Rows contain the point estimate, the percentile interval and the
    bootstrap standard deviation.
    """
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in per_family.items()}
    lengths = {name: a.shape for name, a in arrays.items()}
    if len(set(lengths.values())) != 1 or any(len(shape) != 1 for shape in lengths.values()):
        raise ValueError(f"every arm needs one value per family, in the same family order: {lengths}")
    families = next(iter(lengths.values()))[0]
    if families < 2:
        raise ValueError("at least two families are required")
    for first, second in contrasts:
        for name in (first, second):
            if name not in arrays:
                raise KeyError(f"contrast arm {name!r} not in per_family")
    index = np.random.default_rng(int(seed)).integers(0, families, size=(int(resamples), families))
    alpha = 0.5 * (1.0 - float(confidence))
    point = {name: float(statistic(a[None, :])[0]) for name, a in arrays.items()}
    draws = {name: statistic(a[index]) for name, a in arrays.items()}

    def row(label: str, estimate: float, sample: np.ndarray) -> Dict[str, float]:
        low, high = np.quantile(sample, [alpha, 1.0 - alpha])
        return {
            "quantity": label,
            "estimate": estimate,
            "ci_low": float(low),
            "ci_high": float(high),
            "bootstrap_sd": float(np.std(sample, ddof=1)),
            "families": int(families),
            "resamples": int(resamples),
            "confidence": float(confidence),
        }

    rows = [row(name, point[name], draws[name]) for name in arrays]
    for first, second in contrasts:
        rows.append(row(f"{second} - {first}", point[second] - point[first], draws[second] - draws[first]))
    return rows
