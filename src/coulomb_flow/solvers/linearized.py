"""Linearized fluctuation equation: operator, covariance ODE, propagator.

For ``eta = sqrt(N) (mu_N - rho_t)`` the leading Gaussian model is
``d eta = L_t eta dt + dM``, whose covariance solves
``C' = L C + C L^* + Q``.  Everything here is a *prediction* computed from a
stored :class:`MeanFieldTrajectory`; comparison with particles lives in
``coulomb_flow.evaluation.fluctuations``.

The computation band ``M_c`` is a numerical truncation of an
infinite-dimensional linear system; check it by refinement
(``coulomb_flow.evaluation.convergence``), never treat it as model data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..model import Model, ModeBand, TWOPI, TrigDensity, square_modes
from ..trajectory import (
    FOURIER_CONVENTION,
    CovariancePrediction,
    MeanFieldTrajectory,
    TwoTimePrediction,
    mode_indices,
    require_compatible,
    same_identity,
)


@dataclass(frozen=True)
class ShiftCoupling:
    shift: Tuple[int, int]
    shift_index: int
    input_indices: np.ndarray
    output_indices: np.ndarray
    density_geometry: np.ndarray
    velocity_geometry: np.ndarray


class LinearizedFourierOperator:
    """``L_t`` on the computation band, assembled from shift couplings."""

    def __init__(self, model: Model, computation_band: int):
        model.require_finite_fourier()
        self.model = model
        self.band = ModeBand.create(int(computation_band))
        self.shift_modes = square_modes(2 * int(computation_band), include_zero=True)
        self.mode_chi = model.interaction.chi(self.band.modes)
        couplings = self._build_couplings()
        self.couplings = couplings
        self.edge_shift = np.concatenate(
            [np.full(c.input_indices.size, c.shift_index, dtype=np.int32) for c in couplings]
        )
        self.edge_input = np.concatenate([c.input_indices.astype(np.int32) for c in couplings])
        self.edge_output = np.concatenate([c.output_indices.astype(np.int32) for c in couplings])
        self.edge_density_geometry = np.concatenate([c.density_geometry for c in couplings])
        self.edge_velocity_geometry = np.concatenate([c.velocity_geometry for c in couplings])

    def _build_couplings(self) -> List[ShiftCoupling]:
        couplings: List[ShiftCoupling] = []
        for shift_idx, d_arr in enumerate(self.shift_modes):
            d = (int(d_arr[0]), int(d_arr[1]))
            d_vec = np.asarray(d, dtype=np.float64)
            d_norm2 = float(np.dot(d_vec, d_vec))
            d_chi = float(self.model.interaction.chi(d_vec[None, :])[0])
            inputs: List[int] = []
            outputs: List[int] = []
            density: List[float] = []
            velocity: List[float] = []
            for k_idx, k_arr in enumerate(self.band.modes):
                k = (int(k_arr[0]), int(k_arr[1]))
                m = (k[0] + d[0], k[1] + d[1])
                m_idx = self.band.index.get(m)
                if m_idx is None:
                    continue
                k_vec = k_arr.astype(np.float64)
                m_vec = np.asarray(m, dtype=np.float64)
                k_norm2 = float(np.dot(k_vec, k_vec))
                g_density = -float(np.dot(m_vec, k_vec)) * float(self.mode_chi[k_idx]) / k_norm2
                g_velocity = 0.0 if d_norm2 == 0.0 else -float(np.dot(m_vec, d_vec)) * d_chi / d_norm2
                inputs.append(k_idx)
                outputs.append(m_idx)
                density.append(g_density)
                velocity.append(g_velocity)
            couplings.append(
                ShiftCoupling(
                    shift=d,
                    shift_index=shift_idx,
                    input_indices=np.asarray(inputs, dtype=np.int64),
                    output_indices=np.asarray(outputs, dtype=np.int64),
                    density_geometry=np.asarray(density, dtype=np.float64),
                    velocity_geometry=np.asarray(velocity, dtype=np.float64),
                )
            )
        return couplings

    def dense_matrix(self, rho_hat: np.ndarray, pi_hat: np.ndarray, tau: float) -> np.ndarray:
        """Materialize ``L_t`` given ``rho_hat``/``pi_hat`` on ``shift_modes``."""
        rho_hat = np.asarray(rho_hat, dtype=np.complex128)
        pi_hat = np.asarray(pi_hat, dtype=np.complex128)
        expected = (len(self.shift_modes),)
        if rho_hat.shape != expected or pi_hat.shape != expected:
            raise ValueError(f"expected {expected} shift coefficients")
        diff_hat = rho_hat - pi_hat
        coefficient = (
            self.edge_density_geometry * rho_hat[self.edge_shift]
            + self.edge_velocity_geometry * diff_hat[self.edge_shift]
        )
        matrix = np.zeros((len(self.band), len(self.band)), dtype=np.complex128)
        matrix[self.edge_output, self.edge_input] = coefficient
        diagonal = np.diag_indices(len(self.band))
        matrix[diagonal] += -float(tau) * self.band.laplacian
        return matrix

    def noise_covariance(self, rho_hat: np.ndarray, tau: float) -> np.ndarray:
        """Martingale quadratic variation rate ``Q_t`` on the computation band."""
        rho_hat = np.asarray(rho_hat, dtype=np.complex128)
        matrix = np.zeros((len(self.band), len(self.band)), dtype=np.complex128)
        dot_product = np.sum(
            self.band.modes[self.edge_output].astype(np.float64)
            * self.band.modes[self.edge_input].astype(np.float64),
            axis=1,
        )
        matrix[self.edge_output, self.edge_input] = (
            2.0 * float(tau) * (TWOPI**2) * dot_product * rho_hat[self.edge_shift]
        )
        return matrix


def initial_covariance(band: ModeBand, initial: TrigDensity) -> np.ndarray:
    """Covariance of ``sqrt(N)(mu_0 - rho_0)`` for iid initial points."""
    modes = band.modes
    differences = (modes[:, None, :] - modes[None, :, :]).reshape(-1, 2)
    rho_difference = initial.hats(differences).reshape(len(modes), len(modes))
    rho_modes = initial.hats(modes)
    covariance = rho_difference - rho_modes[:, None] * np.conjugate(rho_modes[None, :])
    return 0.5 * (covariance + covariance.conjugate().T)


@dataclass(frozen=True)
class CovarianceConfig:
    """Numerical choices only."""

    computation_band: int = 16
    record_band: int = 3
    dt: float = 0.01
    output_dt: float = 0.05
    anchors: Tuple[float, ...] = (0.25, 0.5, 1.0, 1.5)
    # RK4 evaluates rho at t, t + dt/2 and t + dt.  If the mean field was not
    # stored at those times it must be interpolated linearly, an O(store_dt^2)
    # error that the covariance order cannot repair.  Refused unless allowed.
    allow_interpolation: bool = False


class CovarianceSolver:
    def __init__(self, model: Model, meanfield: MeanFieldTrajectory, config: CovarianceConfig):
        if not same_identity(meanfield.model_id, model.identity()):
            raise ValueError("mean-field trajectory was computed for a different model")
        if meanfield.max_mode < 2 * int(config.computation_band):
            raise ValueError(
                f"mean-field store_band {meanfield.max_mode} < 2 * computation_band "
                f"{2 * int(config.computation_band)}"
            )
        self.model = model
        self.meanfield = meanfield
        self.config = config
        spacing = float(meanfield.times[1] - meanfield.times[0]) if len(meanfield.times) > 1 else float("inf")
        ratio = 0.5 * float(config.dt) / spacing
        self.meanfield_interpolated = bool(round(ratio) < 1 or abs(ratio - round(ratio)) > 1.0e-9)
        if self.meanfield_interpolated and not config.allow_interpolation:
            raise ValueError(
                f"covariance RK4 needs rho at multiples of dt/2 = {0.5 * float(config.dt):g}, but the mean "
                f"field is stored every {spacing:g}. It would be interpolated linearly (O(store_dt^2) "
                "error). Solve the mean field with store_dt dividing dt/2, or pass "
                "allow_interpolation=True to accept the interpolation."
            )
        self.operator = LinearizedFourierOperator(model, int(config.computation_band))
        self.trajectory_indices = mode_indices(meanfield.modes, self.operator.shift_modes)
        self.pi_hat = meanfield.pi_hat[self.trajectory_indices]
        record = ModeBand.create(int(config.record_band))
        self.record_modes = record.modes
        self.record_indices = np.asarray(
            [self.operator.band.index[(int(m[0]), int(m[1]))] for m in record.modes],
            dtype=np.int64,
        )
        diffusion = -float(model.tau) * self.operator.band.laplacian
        self.covariance_linear = diffusion[:, None] + diffusion[None, :]
        h = float(config.dt)
        self.exp_half = np.exp(0.5 * h * self.covariance_linear)
        self.exp_full = np.exp(h * self.covariance_linear)
        self.row_exp_half = np.exp(0.5 * h * diffusion)[:, None]
        self.row_exp_full = np.exp(h * diffusion)[:, None]

    # -- helpers ---------------------------------------------------------

    def coefficients(self, t: float) -> np.ndarray:
        return self.meanfield.coefficients(t)[self.trajectory_indices]

    def interaction_matrix(self, t: float) -> np.ndarray:
        return self.operator.dense_matrix(self.coefficients(t), self.pi_hat, tau=0.0)

    def _rhs(self, t: float, covariance: np.ndarray) -> np.ndarray:
        rho_hat = self.coefficients(t)
        interaction = self.operator.dense_matrix(rho_hat, self.pi_hat, tau=0.0)
        noise = self.operator.noise_covariance(rho_hat, float(self.model.tau))
        return interaction @ covariance + covariance @ interaction.conjugate().T + noise

    def _step(self, t: float, covariance: np.ndarray) -> np.ndarray:
        h = float(self.config.dt)
        n1 = self._rhs(t, covariance)
        a = self.exp_half * (covariance + 0.5 * h * n1)
        n2 = self._rhs(t + 0.5 * h, a)
        b = self.exp_half * covariance + 0.5 * h * n2
        n3 = self._rhs(t + 0.5 * h, b)
        c = self.exp_full * covariance + h * self.exp_half * n3
        n4 = self._rhs(t + h, c)
        out = self.exp_full * covariance + (h / 6.0) * (
            self.exp_full * n1 + 2.0 * self.exp_half * n2 + 2.0 * self.exp_half * n3 + n4
        )
        return 0.5 * (out + out.conjugate().T)

    def _schedule(self) -> Tuple[int, int, float]:
        horizon = float(self.meanfield.times[-1])
        steps_float = horizon / float(self.config.dt)
        steps = int(round(steps_float))
        output_float = float(self.config.output_dt) / float(self.config.dt)
        output_every = int(round(output_float))
        if abs(steps - steps_float) > 1.0e-10:
            raise ValueError("covariance horizon must be a multiple of dt")
        if output_every < 1 or abs(output_every - output_float) > 1.0e-10:
            raise ValueError("covariance output_dt must be a multiple of dt")
        return steps, output_every, horizon

    def _result(self, times, blocks, anchors, diagnostics, extra=None) -> CovariancePrediction:
        return CovariancePrediction(
            times=np.asarray(times, dtype=np.float64),
            modes=self.record_modes.copy(),
            covariance=np.asarray(blocks, dtype=np.complex128),
            anchors=anchors,
            model_id=self.model.identity(),
            solver={
                "solver": "covariance_ode",
                "scheme": "integrating_factor_rk4",
                **asdict(self.config),
                "meanfield_interpolated": self.meanfield_interpolated,
                "meanfield_solver": self.meanfield.solver,
                **(extra or {}),
            },
            diagnostics=diagnostics,
            convention=FOURIER_CONVENTION,
        )

    # -- equal-time covariance --------------------------------------------

    def solve(self) -> CovariancePrediction:
        steps, output_every, horizon = self._schedule()
        dt = float(self.config.dt)
        anchor_steps = {
            int(round(float(a) / dt)): float(a)
            for a in self.config.anchors
            if 0.0 <= float(a) <= horizon
        }
        nonzero_shift = np.any(self.meanfield.modes != 0, axis=1)
        uniform = bool(
            not self.model.initial.coefficients
            and np.max(np.abs(self.meanfield.rho_hat[:, nonzero_shift])) < 2.0e-14
        )
        if uniform:
            return self._solve_uniform(steps, output_every, horizon)
        covariance = initial_covariance(self.operator.band, self.model.initial)
        times: List[float] = []
        blocks: List[np.ndarray] = []
        diagnostics: List[Dict[str, float]] = []
        anchors: Dict[float, np.ndarray] = {}
        for step in range(steps + 1):
            t = float(step) * dt
            if step in anchor_steps:
                anchors[anchor_steps[step]] = covariance.copy()
            if step % output_every == 0 or step == steps:
                block = covariance[np.ix_(self.record_indices, self.record_indices)]
                block = 0.5 * (block + block.conjugate().T)
                eigenvalues = np.linalg.eigvalsh(block)
                times.append(t)
                blocks.append(block)
                diagnostics.append(
                    {
                        "t": t,
                        "hermitian_error": float(np.max(np.abs(covariance - covariance.conjugate().T))),
                        "record_min_eigenvalue": float(eigenvalues[0]),
                        "record_trace": float(np.trace(block).real),
                    }
                )
            if step == steps:
                break
            covariance = self._step(t, covariance)
            if not np.all(np.isfinite(covariance)):
                raise FloatingPointError(f"covariance solve became non-finite at step {step}")
        return self._result(times, blocks, anchors, diagnostics)

    def _solve_uniform(self, steps: int, output_every: int, horizon: float) -> CovariancePrediction:
        """Closed form when ``rho_t = pi = uniform``: diagonal OU covariance."""
        dt = float(self.config.dt)
        tau = float(self.model.tau)
        output_steps = [s for s in range(steps + 1) if s % output_every == 0 or s == steps]
        times = [float(s) * dt for s in output_steps]
        chi = self.operator.mode_chi
        lam = self.operator.band.laplacian
        rate = chi + tau * lam

        def diagonal_at(t: float) -> np.ndarray:
            decay = np.exp(-2.0 * rate * float(t))
            stationary = np.zeros_like(rate)
            positive = rate > 0.0
            stationary[positive] = tau * lam[positive] / rate[positive]
            return decay + stationary * (1.0 - decay)

        anchors = {
            float(a): np.diag(diagonal_at(float(a))).astype(np.complex128)
            for a in self.config.anchors
            if 0.0 <= float(a) <= horizon
        }
        blocks = []
        diagnostics = []
        for t in times:
            block = np.diag(diagonal_at(t)[self.record_indices]).astype(np.complex128)
            blocks.append(block)
            diagnostics.append(
                {
                    "t": t,
                    "hermitian_error": 0.0,
                    "record_min_eigenvalue": float(np.min(np.diag(block).real)),
                    "record_trace": float(np.trace(block).real),
                }
            )
        return self._result(times, blocks, anchors, diagnostics, {"closed_form_uniform": True})

    # -- two-time covariance (propagator applied to an anchor) -------------

    def two_time(self, prediction: CovariancePrediction, anchor: float) -> TwoTimePrediction:
        """Integrate ``U(t,s) C_s`` on recorded columns, ``s = anchor``."""
        require_compatible(prediction, self.meanfield)
        if float(anchor) not in prediction.anchors:
            raise ValueError(f"anchor {anchor} not stored; stored: {sorted(prediction.anchors)}")
        steps, output_every, _ = self._schedule()
        h = float(self.config.dt)
        start = int(round(float(anchor) / h))
        state = prediction.anchors[float(anchor)][:, self.record_indices].copy()
        times: List[float] = []
        blocks: List[np.ndarray] = []

        def rhs(t: float, value: np.ndarray) -> np.ndarray:
            return self.interaction_matrix(t) @ value

        for step in range(start, steps + 1):
            t = float(step) * h
            if (step - start) % output_every == 0 or step == steps:
                times.append(t)
                blocks.append(state[self.record_indices, :].copy())
            if step == steps:
                break
            n1 = rhs(t, state)
            a = self.row_exp_half * (state + 0.5 * h * n1)
            n2 = rhs(t + 0.5 * h, a)
            b = self.row_exp_half * state + 0.5 * h * n2
            n3 = rhs(t + 0.5 * h, b)
            c = self.row_exp_full * state + h * self.row_exp_half * n3
            n4 = rhs(t + h, c)
            state = self.row_exp_full * state + (h / 6.0) * (
                self.row_exp_full * n1 + 2.0 * self.row_exp_half * n2 + 2.0 * self.row_exp_half * n3 + n4
            )
        return TwoTimePrediction(
            anchor=float(anchor),
            times=np.asarray(times, dtype=np.float64),
            modes=self.record_modes.copy(),
            cross_covariance=np.asarray(blocks, dtype=np.complex128),
            model_id=self.model.identity(),
            solver={"solver": "propagator", **asdict(self.config)},
            convention=FOURIER_CONVENTION,
        )


def solve_covariance(
    model: Model, meanfield: MeanFieldTrajectory, config: CovarianceConfig
) -> CovariancePrediction:
    return CovarianceSolver(model, meanfield, config).solve()
