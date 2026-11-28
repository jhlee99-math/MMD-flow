"""Empirical fluctuation statistics compared with stored predictions.

Inputs are stored results only: a :class:`ParticleModeTrajectory`, the
:class:`MeanFieldTrajectory` used for centering, and a
:class:`CovariancePrediction` / :class:`TwoTimePrediction`.  Nothing here
solves an equation.

Naming: ``*_frobenius`` is a Frobenius *norm* (not squared); ``*_rms`` is a
root mean square over the listed entries; ``se_*`` are standard errors of a
seed-mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..trajectory import (
    CovariancePrediction,
    MeanFieldTrajectory,
    ParticleModeTrajectory,
    TwoTimePrediction,
    require_compatible,
)


# --------------------------------------------------------------------------
# estimators on an eta array of shape (seeds, times, modes)


@dataclass
class EqualTimeEstimate:
    mean: np.ndarray
    covariance: np.ndarray
    raw_second_moment: np.ndarray
    se_real: np.ndarray
    se_imag: np.ndarray


def centered_fluctuations(
    particles: ParticleModeTrajectory, reference: MeanFieldTrajectory
) -> Tuple[np.ndarray, np.ndarray]:
    """``eta = sqrt(N)(mu_hat - rho_hat)`` and the ``rho_hat`` used, on particle modes/times."""
    require_compatible(particles, reference)
    rho_hat = reference.at(particles.modes, particles.times)
    eta = math.sqrt(float(particles.N)) * (
        particles.mu_hat.astype(np.complex128) - rho_hat[None, :, :]
    )
    return eta, rho_hat


def equal_time_estimate(eta: np.ndarray) -> EqualTimeEstimate:
    """Centered covariance at every time with influence-function standard errors."""
    eta = np.asarray(eta, dtype=np.complex128)
    seeds, times, modes = eta.shape
    if seeds < 2:
        raise ValueError("at least two seeds are required")
    mean = np.mean(eta, axis=0)
    centered = eta - mean[None, :, :]
    covariance = np.empty((times, modes, modes), dtype=np.complex128)
    raw = np.empty_like(covariance)
    se_real = np.empty((times, modes, modes), dtype=np.float64)
    se_imag = np.empty_like(se_real)
    scale = float(np.sqrt(float(seeds)))
    for t in range(times):
        values = centered[:, t, :]
        raw_values = eta[:, t, :]
        contributions = values[:, :, None] * np.conjugate(values[:, None, :])
        covariance[t] = np.sum(contributions, axis=0) / float(seeds - 1)
        raw[t] = raw_values.T @ np.conjugate(raw_values) / float(seeds)
        se_real[t] = np.std(contributions.real, axis=0, ddof=1) / scale
        se_imag[t] = np.std(contributions.imag, axis=0, ddof=1) / scale
    return EqualTimeEstimate(mean, covariance, raw, se_real, se_imag)


def bootstrap_covariance_se(
    eta_at_time: np.ndarray, resamples: int = 1000, seed: int = 20260731, batch: int = 25
) -> Tuple[np.ndarray, np.ndarray]:
    """Seed bootstrap SE of the covariance at one time (checks the analytic SE)."""
    eta_at_time = np.asarray(eta_at_time, dtype=np.complex128)
    seeds, _ = eta_at_time.shape
    rng = np.random.default_rng(int(seed))
    estimates: List[np.ndarray] = []
    remaining = int(resamples)
    while remaining > 0:
        current = min(int(batch), remaining)
        indices = rng.integers(0, seeds, size=(current, seeds))
        sample = eta_at_time[indices]
        sample -= np.mean(sample, axis=1, keepdims=True)
        covariance = np.einsum(
            "bsj,bsk->bjk", sample, np.conjugate(sample), optimize=True
        ) / float(seeds - 1)
        estimates.append(covariance)
        remaining -= current
    stacked = np.concatenate(estimates, axis=0)
    return np.std(stacked.real, axis=0, ddof=1), np.std(stacked.imag, axis=0, ddof=1)


def z_scores(measured, predicted, se_real, se_imag) -> Tuple[np.ndarray, np.ndarray]:
    difference = np.asarray(measured) - np.asarray(predicted)
    z_real = np.full(difference.shape, np.nan, dtype=np.float64)
    z_imag = np.full(difference.shape, np.nan, dtype=np.float64)
    real_mask = np.asarray(se_real) > 0.0
    imag_mask = np.asarray(se_imag) > 0.0
    z_real[real_mask] = difference.real[real_mask] / np.asarray(se_real)[real_mask]
    z_imag[imag_mask] = difference.imag[imag_mask] / np.asarray(se_imag)[imag_mask]
    return z_real, z_imag


def _z_block_summary(z_real: np.ndarray, z_imag: np.ndarray, mask: np.ndarray, label: str) -> Dict:
    values = np.concatenate(
        [z_real[mask][np.isfinite(z_real[mask])], z_imag[mask][np.isfinite(z_imag[mask])]]
    )
    empty = values.size == 0
    return {
        f"{label}_z_count": int(values.size),
        f"{label}_z_median_abs": float("nan") if empty else float(np.median(np.abs(values))),
        f"{label}_z_rms": float("nan") if empty else float(np.sqrt(np.mean(values * values))),
        f"{label}_z_frac_abs_le_2": float("nan") if empty else float(np.mean(np.abs(values) <= 2.0)),
        f"{label}_z_frac_abs_le_3": float("nan") if empty else float(np.mean(np.abs(values) <= 3.0)),
    }


def covariance_comparison_rows(times, measured, predicted, se_real, se_imag, mean) -> List[Dict]:
    """Per-time comparison of a measured covariance with a prediction."""
    z_real, z_imag = z_scores(measured, predicted, se_real, se_imag)
    mode_count = measured.shape[-1]
    diagonal = np.eye(mode_count, dtype=bool)
    off = ~diagonal
    rows: List[Dict] = []
    for i, t in enumerate(times):
        difference = measured[i] - predicted[i]
        denominator = max(float(np.linalg.norm(predicted[i])), 1.0e-300)
        row: Dict = {
            "t": float(t),
            "relative_frobenius_error": float(np.linalg.norm(difference) / denominator),
            "diagonal_relative_error": float(
                np.linalg.norm(np.diag(difference))
                / max(float(np.linalg.norm(np.diag(predicted[i]))), 1.0e-300)
            ),
            "offdiagonal_absolute_frobenius_error": float(np.linalg.norm(difference[off])),
            "offdiagonal_predicted_frobenius": float(np.linalg.norm(predicted[i][off])),
            "mean_eta_norm": float(np.linalg.norm(mean[i])),
        }
        row.update(_z_block_summary(z_real[i], z_imag[i], diagonal, "diag"))
        row.update(_z_block_summary(z_real[i], z_imag[i], off, "offdiag"))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# result-level comparisons


@dataclass
class EqualTimeComparison:
    N: int
    times: np.ndarray
    modes: np.ndarray
    rho_hat: np.ndarray
    estimate: EqualTimeEstimate
    predicted: np.ndarray
    rows: List[Dict]
    bootstrap_rows: List[Dict] = field(default_factory=list)


def default_bootstrap_indices(times: np.ndarray, checkpoints=(0.25, 0.5, 1.0, 2.0)) -> List[int]:
    return sorted(
        {
            0,
            len(times) - 1,
            *[int(np.argmin(np.abs(times - v))) for v in checkpoints if v <= float(times[-1])],
        }
    )


def compare_equal_time(
    particles: ParticleModeTrajectory,
    reference: MeanFieldTrajectory,
    prediction: CovariancePrediction,
    bootstrap_resamples: int = 0,
    bootstrap_seed: int = 20260731,
    bootstrap_indices: Sequence[int] | None = None,
) -> EqualTimeComparison:
    """Compare the empirical equal-time covariance of ``eta`` with a prediction.

    Bootstrap at time index ``i`` uses seed ``bootstrap_seed + i``.
    """
    require_compatible(particles, reference, prediction)
    if not np.allclose(prediction.times, particles.times, atol=1.0e-12, rtol=0.0):
        raise ValueError("particle and prediction output times are not aligned")
    if not np.array_equal(prediction.modes, particles.modes):
        raise ValueError("particle and prediction record different modes")
    eta, rho_hat = centered_fluctuations(particles, reference)
    estimate = equal_time_estimate(eta)
    predicted = prediction.covariance
    rows = covariance_comparison_rows(
        particles.times, estimate.covariance, predicted, estimate.se_real, estimate.se_imag, estimate.mean
    )
    for i, row in enumerate(rows):
        difference = estimate.covariance[i] - predicted[i]
        variance_floor = float(np.sum(estimate.se_real[i] ** 2) + np.sum(estimate.se_imag[i] ** 2))
        residual2 = float(np.linalg.norm(difference) ** 2)
        row.update(
            {
                "N": int(particles.N),
                "time_index": int(i),
                "residual_frobenius": math.sqrt(residual2),
                "debiased_residual_frobenius": math.sqrt(max(residual2 - variance_floor, 0.0)),
                "residual_se_frobenius": math.sqrt(variance_floor),
            }
        )
    bootstrap_rows: List[Dict] = []
    if bootstrap_resamples > 0:
        indices = (
            default_bootstrap_indices(particles.times)
            if bootstrap_indices is None
            else list(bootstrap_indices)
        )
        for i in indices:
            boot_real, boot_imag = bootstrap_covariance_se(
                eta[:, i, :], resamples=int(bootstrap_resamples), seed=int(bootstrap_seed) + i
            )
            real_mask = estimate.se_real[i] > 0.0
            imag_mask = estimate.se_imag[i] > 0.0
            bootstrap_rows.append(
                {
                    "N": int(particles.N),
                    "t": float(particles.times[i]),
                    "bootstrap_resamples": int(bootstrap_resamples),
                    "real_se_ratio_median": float(
                        np.median(boot_real[real_mask] / estimate.se_real[i][real_mask])
                    ),
                    "imag_se_ratio_median": float(
                        np.median(boot_imag[imag_mask] / estimate.se_imag[i][imag_mask])
                    )
                    if np.any(imag_mask)
                    else float("nan"),
                }
            )
    return EqualTimeComparison(
        N=int(particles.N),
        times=particles.times,
        modes=particles.modes,
        rho_hat=rho_hat,
        estimate=estimate,
        predicted=predicted,
        rows=rows,
        bootstrap_rows=bootstrap_rows,
    )


def pooled_z_summary(rows: Sequence[Dict], exclude_t0: bool = True) -> Dict[str, float]:
    """Medians over time of the per-time z summaries."""
    pooled = [r for r in rows if not exclude_t0 or float(r["t"]) > 0.0]
    out: Dict[str, float] = {}
    for key in ("diag_z_rms", "offdiag_z_rms", "diag_z_frac_abs_le_3", "offdiag_z_frac_abs_le_3"):
        out[f"{key}_median"] = float(np.median([float(r[key]) for r in pooled]))
    return out


def cross_covariance_estimate(eta: np.ndarray, anchor_index: int):
    """Centered ``Cov(eta_t, eta_s)`` for ``t >= s``; returns (cov, se_real, se_imag)."""
    eta = np.asarray(eta, dtype=np.complex128)
    seeds, times, _ = eta.shape
    anchor = eta[:, int(anchor_index), :]
    anchor_centered = anchor - np.mean(anchor, axis=0)
    scale = float(np.sqrt(float(seeds)))
    covariance, se_real, se_imag = [], [], []
    for t in range(int(anchor_index), times):
        centered = eta[:, t, :] - np.mean(eta[:, t, :], axis=0)
        contributions = centered[:, :, None] * np.conjugate(anchor_centered[:, None, :])
        covariance.append(np.sum(contributions, axis=0) / float(seeds - 1))
        se_real.append(np.std(contributions.real, axis=0, ddof=1) / scale)
        se_imag.append(np.std(contributions.imag, axis=0, ddof=1) / scale)
    return (
        np.asarray(covariance, dtype=np.complex128),
        np.asarray(se_real, dtype=np.float64),
        np.asarray(se_imag, dtype=np.float64),
    )


def compare_two_time(
    particles: ParticleModeTrajectory,
    reference: MeanFieldTrajectory,
    prediction: TwoTimePrediction,
) -> List[Dict]:
    """Per-time comparison of empirical and predicted two-time covariance."""
    require_compatible(particles, reference, prediction)
    anchor_index = int(np.argmin(np.abs(particles.times - prediction.anchor)))
    if abs(float(particles.times[anchor_index]) - prediction.anchor) > 1.0e-12:
        raise ValueError("anchor is not a particle output time")
    later = particles.times[anchor_index:]
    if not np.allclose(later, prediction.times, atol=1.0e-12, rtol=0.0):
        raise ValueError("two-time prediction times do not match particle times after the anchor")
    eta, _ = centered_fluctuations(particles, reference)
    measured, se_real, se_imag = cross_covariance_estimate(eta, anchor_index)
    predicted = prediction.cross_covariance
    z_real, z_imag = z_scores(measured, predicted, se_real, se_imag)
    everything = np.ones(measured.shape[1:], dtype=bool)
    rows = []
    for i, t in enumerate(later):
        difference = measured[i] - predicted[i]
        row = {
            "anchor": float(prediction.anchor),
            "t": float(t),
            "lag": float(t - prediction.anchor),
            "relative_frobenius_error": float(
                np.linalg.norm(difference) / max(float(np.linalg.norm(predicted[i])), 1.0e-300)
            ),
            "predicted_frobenius": float(np.linalg.norm(predicted[i])),
        }
        row.update(_z_block_summary(z_real[i], z_imag[i], everything, "all"))
        rows.append(row)
    return rows
