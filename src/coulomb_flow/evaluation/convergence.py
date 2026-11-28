"""Refinement diagnostics: does a numerical knob change the stored answer?

Each function compares stored results computed at different resolutions of
one numerical parameter.  It never recomputes anything.
"""

from __future__ import annotations

from typing import Dict, List, Mapping

import numpy as np

from ..trajectory import (
    CovariancePrediction,
    MeanFieldTrajectory,
    ParticleModeTrajectory,
    mode_indices,
    require_compatible,
)


def _common_time_indices(coarse: np.ndarray, fine: np.ndarray):
    """Indices of the coarse times inside the fine times (every coarse time must be present)."""
    index = np.searchsorted(fine, coarse - 1.0e-12)
    if np.any(index >= len(fine)) or np.max(np.abs(fine[np.minimum(index, len(fine) - 1)] - coarse)) > 1.0e-10:
        raise ValueError("the finer result does not contain every output time of the coarser one")
    return index


def meanfield_refinement_rows(coarse: MeanFieldTrajectory, fine: MeanFieldTrajectory) -> List[Dict]:
    """``max |rho_hat_coarse - rho_hat_fine|`` per stored time, on the common modes."""
    require_compatible(coarse, fine)
    band = min(coarse.max_mode, fine.max_mode)
    modes = coarse.modes[np.max(np.abs(coarse.modes), axis=1) <= band]
    a = coarse.rho_hat[:, mode_indices(coarse.modes, modes)]
    b = fine.rho_hat[:, mode_indices(fine.modes, modes)][_common_time_indices(coarse.times, fine.times)]
    return [
        {"t": float(t), "max_abs_rho_hat_change": float(np.max(np.abs(a[i] - b[i])))}
        for i, t in enumerate(coarse.times)
    ]


def particle_refinement_rows(coarse: ParticleModeTrajectory, fine: ParticleModeTrajectory) -> List[Dict]:
    """Pathwise time-step error of recorded modes, in fluctuation units.

    Both runs must use the same seeds and the *same Brownian path*: run the
    coarse one with ``noise_substeps = k`` and the fine one with ``dt / k``.
    Rows give ``sqrt(N) * |mu_hat_coarse - mu_hat_fine|`` (max and RMS over
    seeds and modes), directly comparable with ``eta = sqrt(N)(mu - rho)``.
    """
    require_compatible(coarse, fine)
    if coarse.N != fine.N or not np.array_equal(coarse.seeds, fine.seeds) or not np.array_equal(coarse.modes, fine.modes):
        raise ValueError("refinement needs the same N, seeds and recorded modes")
    for key in ("seed_base", "nested_count", "initial", "initial_sha256"):
        if coarse.solver.get(key) != fine.solver.get(key):
            raise ValueError(f"refinement runs differ in {key}: not the same initial points")
    if float(coarse.model_id["tau"]) > 0.0:
        ratio = float(coarse.solver["dt"]) / float(fine.solver["dt"])
        paired = abs(ratio * int(fine.solver["noise_substeps"]) - int(coarse.solver["noise_substeps"])) < 1.0e-9
        if not paired:
            raise ValueError(
                "the two runs do not share a Brownian path: need dt_coarse / dt_fine = "
                "noise_substeps_coarse / noise_substeps_fine"
            )
    index = _common_time_indices(coarse.times, fine.times)
    scale = float(np.sqrt(coarse.N))
    rows = []
    for i, t in enumerate(coarse.times):
        diff = scale * np.abs(coarse.mu_hat[:, i].astype(np.complex128) - fine.mu_hat[:, index[i]].astype(np.complex128))
        rows.append({"t": float(t), "max_abs_eta_change": float(np.max(diff)), "rms_eta_change": float(np.sqrt(np.mean(diff**2)))})
    return rows


def reference_adequacy_rows(
    particles: ParticleModeTrajectory, reference: MeanFieldTrajectory, finer_reference: MeanFieldTrajectory
) -> List[Dict]:
    """Is the centering reference accurate enough for ``sqrt(N)`` centering?

    An error ``e`` in ``rho_hat`` shifts ``eta`` by ``sqrt(N) e``.  Rows
    compare that shift (estimated by refining the reference) with the Monte
    Carlo standard error of the seed-mean of ``eta``.  ``ratio << 1`` means
    the reference error is invisible at this ``N`` and seed count.
    """
    require_compatible(particles, reference, finer_reference)
    a = reference.at(particles.modes, particles.times)
    b = finer_reference.at(particles.modes, particles.times)
    scale = float(np.sqrt(particles.N))
    eta = scale * (particles.mu_hat.astype(np.complex128) - a[None])
    se = np.sqrt(np.var(eta.real, axis=0, ddof=1) + np.var(eta.imag, axis=0, ddof=1)) / np.sqrt(eta.shape[0])
    rows = []
    for i, t in enumerate(particles.times):
        shift = scale * float(np.max(np.abs(a[i] - b[i])))
        rows.append(
            {
                "t": float(t),
                "sqrtN_reference_change": shift,
                "median_se_mean_eta": float(np.median(se[i])),
                "ratio": shift / float(np.median(se[i])),
            }
        )
    return rows


def covariance_refinement_rows(
    predictions: Mapping[int, CovariancePrediction], primary: int, label: str = "M_c"
) -> List[Dict]:
    """Relative Frobenius change of each prediction against the primary one."""
    reference = predictions[primary]
    require_compatible(reference, *predictions.values())
    norm = np.linalg.norm(reference.covariance, axis=(1, 2))
    rows = []
    for key, prediction in predictions.items():
        if not np.allclose(prediction.times, reference.times, atol=1.0e-12, rtol=0.0):
            raise ValueError(f"{label}={key}: output times differ from the primary run")
        difference = np.linalg.norm(prediction.covariance - reference.covariance, axis=(1, 2))
        relative = difference / np.maximum(norm, 1.0e-300)
        rows.append(
            {
                label: int(key),
                "max_relative_record_block_change": float(np.max(relative)),
                "final_relative_record_block_change": float(relative[-1]),
            }
        )
    return rows
