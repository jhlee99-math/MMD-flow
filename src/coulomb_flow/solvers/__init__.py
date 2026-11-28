"""Computational approximations of the model.

Each solver takes a :class:`coulomb_flow.model.Model` plus a numerical config
and returns a stored result type from :mod:`coulomb_flow.trajectory`.
"""

from .forces import (
    EwaldRieszForce,
    NufftSpectralForce,
    SpectralForce,
    empirical_coefficients,
    make_force,
    mode_design,
)
from .linearized import (
    CovarianceConfig,
    CovarianceSolver,
    LinearizedFourierOperator,
    solve_covariance,
)
from .meanfield import MeanFieldConfig, solve_meanfield
from .particles import ParticleConfig, StepSizeError, rejection_sample, simulate_particles
from .stationary import StationaryConfig, solve_stationary

__all__ = [
    "CovarianceConfig",
    "CovarianceSolver",
    "EwaldRieszForce",
    "LinearizedFourierOperator",
    "NufftSpectralForce",
    "make_force",
    "MeanFieldConfig",
    "ParticleConfig",
    "SpectralForce",
    "StationaryConfig",
    "StepSizeError",
    "solve_stationary",
    "empirical_coefficients",
    "mode_design",
    "rejection_sample",
    "simulate_particles",
    "solve_covariance",
    "solve_meanfield",
]
