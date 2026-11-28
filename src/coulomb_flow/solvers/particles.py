"""Interacting-particle ODE/SDE integration.

Randomness is keyed by ``(seed_base, seed, stream)`` so that runs can be
paired: stream 0 draws initial points, stream 1 draws Brownian increments.
With ``nested_count >= N`` every ``N`` uses the first ``N`` of the same
``nested_count`` initial points and increments, so ensembles at different
``N`` share randomness.

Numerical error control
-----------------------
* ``integrator="dopri5"`` (deterministic models, ``tau = 0``): adaptive
  Dormand-Prince 5(4) with ``rtol``/``atol``.  The step shrinks by itself
  when particles of a singular model approach each other.
* ``"euler"`` / ``"heun"`` are fixed-step.  With a singular kernel (Ewald
  backend) a step is refused when the drift displacement exceeds
  ``collision_guard`` times the smallest pair distance: beyond that a fixed
  step cannot resolve the pair repulsion.  There is no adaptive SDE
  stepper; at ``tau > 0`` reduce ``dt``.
* ``noise_substeps = k`` builds each Brownian increment from ``k`` draws.
  A run with ``(dt, k=2)`` and a run with ``(dt/2, k=1)`` then follow the
  *same* Brownian path, which makes the time-step error measurable path by
  path (``coulomb_flow.evaluation.convergence.particle_refinement_rows``).
* Modes are recorded in ``complex128`` unless ``record_dtype="complex64"``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..model import Model, ModeBand, TrigDensity
from ..trajectory import FOURIER_CONVENTION, ParticleModeTrajectory
from .forces import empirical_coefficients, make_force

FIXED_STEP = ("euler", "heun")
INTEGRATORS = FIXED_STEP + ("dopri5",)


class StepSizeError(FloatingPointError):
    """A fixed time step is too large to resolve the dynamics."""


@dataclass(frozen=True)
class ParticleConfig:
    """Numerical choices only; the model is passed separately."""

    dt: float = 0.005  # fixed step; for dopri5 the initial step
    horizon: float = 3.0
    output_dt: float = 0.05
    record_band: int = 3
    seed_base: int = 20260731
    integrator: str = "euler"  # "euler" (Euler-Maruyama), "heun", or "dopri5" (tau = 0 only)
    store_positions: bool = False
    force_backend: str = "spectral"  # "spectral" | "nufft" (finite-Fourier) or "ewald" (Riesz)
    nufft_eps: float = 1.0e-11
    ewald_eta_factor: float = 0.25
    ewald_z_cut: float = 28.0
    nthreads: int = 1
    record_dtype: str = "complex128"  # or "complex64" (legacy storage)
    noise_substeps: int = 1
    collision_guard: float = 0.5  # fixed-step + singular kernel; 0 disables
    rtol: float = 1.0e-8  # dopri5
    atol: float = 1.0e-11  # dopri5
    max_step: float = 0.05  # dopri5


def rejection_sample(density: TrigDensity, count: int, rng: np.random.Generator) -> np.ndarray:
    if not density.coefficients:
        return rng.random((int(count), 2), dtype=np.float64)
    minimum, maximum = density.bounds(512)
    if minimum <= 0.0:
        raise ValueError(f"{density.name} is not positive")
    envelope = float(maximum) * (1.0 + 1.0e-12)
    accepted: List[np.ndarray] = []
    remaining = int(count)
    while remaining > 0:
        proposal_count = max(64, int(math.ceil(1.25 * envelope * remaining)))
        proposal = rng.random((proposal_count, 2), dtype=np.float64)
        values = density.values_at_points(proposal)
        if float(np.max(values)) > envelope * (1.0 + 1.0e-10):
            raise AssertionError("rejection envelope was not an upper bound")
        keep = rng.random(proposal_count) * envelope <= values
        block = proposal[keep][:remaining]
        if block.size:
            accepted.append(block)
            remaining -= int(block.shape[0])
    return np.concatenate(accepted, axis=0)


def _step_count(total: float, step: float, what: str) -> int:
    ratio = float(total) / float(step)
    count = int(round(ratio))
    if abs(count - ratio) > 1.0e-10:
        raise ValueError(f"{what} must be an integer multiple of the step")
    return count


# Dormand-Prince 5(4) tableau.
_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_B5 = _A[6]
_E = (  # b5 - b4
    71 / 57600,
    0.0,
    -71 / 16695,
    71 / 1920,
    -17253 / 339200,
    22 / 525,
    -1 / 40,
)


class _Recorder:
    def __init__(self, model, config, record, batch, N, output_times):
        self.record = record
        self.times = output_times
        dtype = np.dtype(config.record_dtype)
        if dtype not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValueError("record_dtype must be 'complex64' or 'complex128'")
        self.dtype = dtype
        self.mu_hat = np.empty((batch, len(output_times), len(record)), dtype=dtype)
        self.positions = (
            np.empty((batch, len(output_times), N, 2), dtype=np.float64) if config.store_positions else None
        )

    def write(self, index: int, positions: np.ndarray) -> None:
        wrapped = positions % 1.0
        self.mu_hat[:, index, :] = empirical_coefficients(wrapped, self.record.modes).astype(self.dtype)
        if self.positions is not None:
            self.positions[:, index] = wrapped


class _ForceMonitor:
    """Wraps a force backend and tracks reality residue, speed and pair distance."""

    def __init__(self, force, batch: int):
        self.force = force
        self.max_imaginary = 0.0
        self.max_speed = np.zeros(batch)
        self.min_pair = np.full(batch, np.inf)
        self.calls = 0

    def __call__(self, positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        velocity, imaginary = self.force(positions)
        self.calls += 1
        self.max_imaginary = max(self.max_imaginary, float(imaginary))
        speed = np.sqrt(np.sum(velocity * velocity, axis=-1)).max(axis=1)
        self.max_speed = np.maximum(self.max_speed, speed)
        pair = getattr(self.force, "last_min_pair", None)
        if pair is not None:
            self.min_pair = np.fmin(self.min_pair, pair)
        return velocity, speed, pair


def simulate_particles(
    model: Model,
    N: int,
    seeds: Sequence[int],
    config: ParticleConfig,
    nested_count: int | None = None,
    initial_positions: np.ndarray | None = None,
) -> ParticleModeTrajectory:
    """Simulate a seed block in float64 and return the recorded trajectory.

    ``initial_positions`` of shape ``(len(seeds), N, 2)`` replaces sampling
    from ``model.initial``.  Use it to pair runs on exactly the same starting
    points (e.g. points saved by another code); its SHA-256 is recorded.
    Brownian increments are still keyed by the seeds.
    """
    integrator = str(config.integrator)
    if integrator not in INTEGRATORS:
        raise ValueError(f"integrator must be one of {INTEGRATORS}")
    tau = float(model.tau)
    if integrator == "dopri5" and tau != 0.0:
        raise ValueError("dopri5 is a deterministic integrator; it needs tau = 0 (use euler/heun with a smaller dt)")
    if int(config.noise_substeps) < 1:
        raise ValueError("noise_substeps must be at least 1")
    force = make_force(
        model,
        int(N),
        backend=str(config.force_backend),
        nufft_eps=float(config.nufft_eps),
        ewald_eta_factor=float(config.ewald_eta_factor),
        ewald_z_cut=float(config.ewald_z_cut),
        nthreads=int(config.nthreads),
    )
    record = ModeBand.create(int(config.record_band))
    seeds = np.asarray(list(seeds), dtype=np.int64)
    batch = int(len(seeds))
    if batch == 0:
        raise ValueError("at least one seed is required")
    dt = float(config.dt)
    drawn = max(int(N), int(nested_count or N))
    init_rngs = [
        np.random.default_rng(np.random.SeedSequence([int(config.seed_base), int(s), 0]))
        for s in seeds
    ]
    noise_rngs = [
        np.random.default_rng(np.random.SeedSequence([int(config.seed_base), int(s), 1]))
        for s in seeds
    ]
    if initial_positions is None:
        positions = np.stack(
            [rejection_sample(model.initial, drawn, rng)[: int(N)] for rng in init_rngs], axis=0
        )
        initial_source = {"initial": "sampled from model.initial"}
    else:
        positions = np.array(initial_positions, dtype=np.float64) % 1.0
        if positions.shape != (batch, int(N), 2):
            raise ValueError(f"initial_positions must have shape {(batch, int(N), 2)}, got {positions.shape}")
        initial_source = {
            "initial": "provided",
            "initial_sha256": hashlib.sha256(np.ascontiguousarray(positions).tobytes()).hexdigest(),
        }
    monitor = _ForceMonitor(force, batch)
    started = time.time()
    if integrator == "dopri5":
        outputs = _step_count(config.horizon, config.output_dt, "horizon")
        times = np.asarray([i * float(config.output_dt) for i in range(outputs + 1)], dtype=np.float64)
        times[-1] = float(config.horizon)
        recorder = _Recorder(model, config, record, batch, int(N), times)
        stepping = _run_dopri5(positions, monitor, recorder, config)
    else:
        steps = _step_count(config.horizon, dt, "horizon")
        output_every = _step_count(config.output_dt, dt, "output_dt")
        if output_every < 1:
            raise ValueError("output_dt must be at least dt")
        output_steps = [s for s in range(steps + 1) if s % output_every == 0 or s == steps]
        times = np.asarray([float(s) * dt for s in output_steps], dtype=np.float64)
        recorder = _Recorder(model, config, record, batch, int(N), times)
        stepping = _run_fixed(
            positions, monitor, recorder, config, tau, steps, {s: i for i, s in enumerate(output_steps)}, noise_rngs, drawn, int(N)
        )
    elapsed = time.time() - started
    singular = np.isfinite(monitor.min_pair).any()
    diagnostics = [
        {
            "seed": int(seed),
            "max_speed": float(monitor.max_speed[i]),
            "force_imaginary_error": float(monitor.max_imaginary),
            **({"min_pair_distance": float(monitor.min_pair[i])} if singular else {}),
        }
        for i, seed in enumerate(seeds)
    ]
    return ParticleModeTrajectory(
        N=int(N),
        seeds=seeds,
        times=times,
        modes=record.modes.copy(),
        mu_hat=recorder.mu_hat,
        positions=recorder.positions,
        model_id=model.identity(),
        solver={
            "solver": "particles",
            **asdict(config),
            "nested_count": int(drawn),
            **initial_source,
            **force.info(),
            **stepping,
            "force_calls": int(monitor.calls),
            "elapsed_seconds": float(elapsed),
        },
        diagnostics=diagnostics,
        convention=FOURIER_CONVENTION,
    )


def _run_fixed(positions, monitor, recorder, config, tau, steps, lookup, noise_rngs, drawn, N) -> Dict:
    dt = float(config.dt)
    substeps = int(config.noise_substeps)
    guard = float(config.collision_guard)
    heun = str(config.integrator) == "heun"
    worst_ratio = 0.0

    def check(step: int, speed: np.ndarray, pair) -> None:
        nonlocal worst_ratio
        if pair is None:
            return
        ratio = float(np.max(dt * speed / pair))
        worst_ratio = max(worst_ratio, ratio)
        if guard > 0.0 and ratio > guard:
            worst = int(np.argmax(dt * speed / pair))
            raise StepSizeError(
                f"step {step}: drift displacement {dt * speed[worst]:.3e} exceeds {guard:g} x the "
                f"smallest pair distance {pair[worst]:.3e}. A fixed step of {dt:g} cannot resolve "
                f"this close pair; use dt <= {guard * pair[worst] / speed[worst]:.3e}, or "
                "integrator='dopri5' for a deterministic model."
            )

    for step in range(steps + 1):
        if step in lookup:
            recorder.write(lookup[step], positions)
        if step == steps:
            break
        velocity, speed, pair = monitor(positions)
        check(step, speed, pair)
        predictor = positions + dt * velocity
        noise = None
        if tau > 0.0:
            noise = np.stack([rng.normal(size=(drawn, 2))[:N] for rng in noise_rngs], axis=0)
            for _ in range(substeps - 1):
                noise += np.stack([rng.normal(size=(drawn, 2))[:N] for rng in noise_rngs], axis=0)
            noise *= math.sqrt(2.0 * tau * dt) if substeps == 1 else math.sqrt(2.0 * tau * dt / substeps)
            predictor += noise
        predictor %= 1.0
        if heun:
            corrector, speed, pair = monitor(predictor)
            check(step, speed, pair)
            positions += 0.5 * dt * (velocity + corrector)
            if noise is not None:
                positions += noise
            positions %= 1.0
        else:
            positions = predictor
        if not np.all(np.isfinite(positions)):
            raise FloatingPointError(f"particle positions failed at step {step}")
    info = {"steps": int(steps)}
    if worst_ratio > 0.0:
        info["max_drift_over_min_pair"] = worst_ratio
    return info


def _run_dopri5(positions, monitor, recorder, config) -> Dict:
    """Adaptive Dormand-Prince 5(4), one common step for the seed batch."""
    rtol, atol = float(config.rtol), float(config.atol)
    max_step = float(config.max_step)
    y = positions.copy()  # unwrapped; the force is periodic
    t = 0.0
    h = min(float(config.dt), max_step)
    times = recorder.times
    recorder.write(0, y)
    k1, _, _ = monitor(y % 1.0)
    accepted = rejected = 0
    min_h = math.inf
    for index in range(1, len(times)):
        target = float(times[index])
        while target - t > 1.0e-14 * max(1.0, abs(target)):
            h = min(h, max_step, target - t)
            ks = [k1]
            for stage in range(1, 7):
                increment = sum(a * k for a, k in zip(_A[stage], ks))
                ks.append(monitor((y + h * increment) % 1.0)[0])
            y_new = y + h * sum(b * k for b, k in zip(_B5, ks[:6]))
            error = h * sum(e * k for e, k in zip(_E, ks))
            scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
            norm = float(np.max(np.sqrt(np.mean((error / scale) ** 2, axis=(1, 2)))))
            if not math.isfinite(norm):
                raise FloatingPointError(f"dopri5 produced a non-finite step at t={t:.6g}")
            if norm <= 1.0:
                t += h
                y = y_new
                k1 = ks[6]  # FSAL: last stage is the derivative at y_new
                accepted += 1
                min_h = min(min_h, h)
                h *= min(10.0, max(0.2, 0.9 * norm ** -0.2)) if norm > 0.0 else 10.0
            else:
                rejected += 1
                h *= max(0.2, 0.9 * norm ** -0.2)
                if h < 1.0e-14:
                    raise StepSizeError(f"dopri5 step underflow at t={t:.6g}; tolerance cannot be met")
        recorder.write(index, y)
    return {"steps": int(accepted), "rejected_steps": int(rejected), "min_step": float(min_h)}
