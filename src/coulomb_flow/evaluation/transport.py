"""Semi-discrete quadratic transport on the unit torus, for one target family.

Computes ``W2^2(pi, (1/n) sum_i delta_{x_i})`` with periodic cost, for

    pi(x) = 1 + b cos(2 pi x_1) cos(2 pi x_2),   |b| < 1   (b = 0: uniform)

and **no other target**.  The density is hard-coded inside the power-cell
quadrature, so any other target raises :class:`UnsupportedTargetError`.

Method (unchanged from legacy ``torus_semidiscrete_w2.py``): periodic power
cells from Qhull's lower hull of the lifted 9-copy point set, damped Newton
on the dual weights with the interface-mass Jacobian, Gauss-Legendre
quadrature on cell triangles.  The returned bracket ``[lower, upper]``
accounts for the final mass imbalance and a Taylor quadrature bound.  It is
a numerical bracket, not an outward-rounded geometric certificate.

Every value here is a **squared** distance: ``w2_squared``, and its
``lower``/``upper`` bounds, are bounds on ``W2^2``.  Take ``sqrt`` yourself.

Needs ``scipy``; ``numba`` makes it fast (``pip install 'coulomb-flow[transport]'``).
Without numba the same kernel runs as plain Python, which is correct but
practical only for a few dozen points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from ..model import TrigDensity
from ..trajectory import ParticleModeTrajectory

try:  # pragma: no cover - environment dependent
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda function: function


class UnsupportedTargetError(ValueError):
    """The transport solver only supports ``1 + b cos(2 pi x) cos(2 pi y)``."""


# --------------------------------------------------------------------------
# the supported target family


@dataclass(frozen=True)
class CosCosTarget:
    """``pi(x) = 1 + b cos(2 pi x_1) cos(2 pi x_2)`` with ``|b| < 1``."""

    b: float = 0.5

    def __post_init__(self) -> None:
        if not abs(float(self.b)) < 1.0:
            raise UnsupportedTargetError("cos-cos target needs |b| < 1 to stay positive")

    def to_density(self) -> TrigDensity:
        if float(self.b) == 0.0:
            return TrigDensity(name="uniform", coefficients={})
        quarter = 0.25 * float(self.b)
        return TrigDensity(
            name=f"coscos_b{float(self.b):g}",
            coefficients={(1, 1): quarter, (1, -1): quarter, (-1, 1): quarter, (-1, -1): quarter},
        )

    @classmethod
    def from_density(cls, density: TrigDensity, atol: float = 1.0e-14) -> "CosCosTarget":
        """Recognise a density of this family or raise ``UnsupportedTargetError``."""
        coefficients = {k: complex(v) for k, v in density.coefficients.items() if abs(complex(v)) > atol}
        if not coefficients:
            return cls(0.0)
        diagonal = {(1, 1), (1, -1), (-1, 1), (-1, -1)}
        values = [coefficients.get(k, 0.0) for k in diagonal]
        if set(coefficients) - diagonal or max(abs(v - values[0]) for v in values) > atol or abs(values[0].imag) > atol:
            raise UnsupportedTargetError(
                f"target {density.name!r} is not 1 + b cos(2 pi x) cos(2 pi y); the semi-discrete "
                f"W2 solver supports only that family (nonzero modes: {sorted(coefficients)})"
            )
        return cls(4.0 * values[0].real)

    @classmethod
    def from_model_id(cls, model_id: Mapping[str, Any]) -> "CosCosTarget":
        """Read the target out of a stored ``model_id`` (see ``Model.identity``)."""
        target = model_id["target"]
        density = TrigDensity(
            name=str(target["name"]),
            coefficients={(int(a), int(b)): complex(re, im) for a, b, re, im in target["coefficients"]},
        )
        return cls.from_density(density)


def rosenblatt_map(u: np.ndarray, target: CosCosTarget) -> np.ndarray:
    """Exact transport of uniform points to ``target`` (iid / QMC baselines).

    ``x_1 = u_1``; ``x_2`` solves ``x_2 + a sin(2 pi x_2)/(2 pi) = u_2`` with
    ``a = b cos(2 pi x_1)``.
    """
    b = float(target.b)
    u = np.asarray(u, dtype=np.float64)
    x = u[:, 0]
    y = u[:, 1].copy()
    a = b * np.cos(2 * np.pi * x)
    for _ in range(12):
        y -= (y + a * np.sin(2 * np.pi * y) / (2 * np.pi) - u[:, 1]) / (1 + a * np.cos(2 * np.pi * y))
    if np.max(np.abs(y + a * np.sin(2 * np.pi * y) / (2 * np.pi) - u[:, 1])) > 1e-13:
        raise RuntimeError("Rosenblatt map inversion failed")
    return np.column_stack((x, y)) % 1


# --------------------------------------------------------------------------
# power-cell kernel (verbatim numerics from the legacy module)

SHIFTS = np.array([[0, 0]] + [[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)])


@njit(cache=True)
def _cells(x, weights, points, ptr, neighbors, nodes, quadweights, b):
    n = len(x)
    mass = np.zeros(n); first = np.zeros((n, 2)); cost = np.zeros(n)
    verts = np.zeros((n, 64, 2)); counts = np.zeros(n, np.int64)
    erows = np.empty(n * 64, np.int64); ecols = np.empty(n * 64, np.int64); edata = np.zeros(n * 64)
    area = np.zeros(n); remainder = np.zeros(n); maxcost = np.zeros(n); ne = 0
    for i in range(n):
        if ptr[i] == ptr[i + 1]:
            continue
        poly = np.zeros((64, 2)); nv = 4
        poly[0] = np.array([-.5, -.5]); poly[1] = np.array([.5, -.5])
        poly[2] = np.array([.5, .5]); poly[3] = np.array([-.5, .5])
        for ni in range(ptr[i], ptr[i + 1]):
            j = neighbors[ni]; d = points[j] - x[i]; rhs = np.dot(d, d) + weights[i] - weights[j % n]
            nxt = np.zeros((64, 2)); nc = 0
            for e in range(nv):
                p = poly[e]; q = poly[(e + 1) % nv]
                vp = 2 * np.dot(d, p) - rhs; vq = 2 * np.dot(d, q) - rhs
                insidep = vp <= 1e-14; insideq = vq <= 1e-14
                if insidep:
                    nxt[nc] = p; nc += 1
                if insidep != insideq:
                    nxt[nc] = p + (q - p) * (vp / (vp - vq)); nc += 1
                if nc >= 62:
                    raise ValueError('Power cell exceeded vertex capacity')
            poly = nxt; nv = nc
            if nv == 0:
                break
        if nv < 3:
            continue
        c = np.zeros(2)
        for e in range(nv):
            c += poly[e]
        c /= nv; counts[i] = nv
        Bp = 0.; Bm = 0.
        for e in range(nv):
            verts[i, e] = poly[e]
            z = poly[e] - c
            Bp = max(Bp, 2 * np.pi * abs(z[0] + z[1])); Bm = max(Bm, 2 * np.pi * abs(z[0] - z[1]))
            maxcost[i] = max(maxcost[i], np.dot(poly[e], poly[e]))
        degree = 2 * len(nodes) - 4; factor = 1.
        for k in range(2, degree + 2):
            factor *= k
        remainder[i] = abs(b) / 2 * (Bp ** (degree + 1) + Bm ** (degree + 1)) / factor
        for e in range(nv):
            p = poly[e]; q = poly[(e + 1) % nv]; v = p - c; w = q - c
            cross = abs(v[0] * w[1] - v[1] * w[0]); area[i] += cross / 2
            for a in range(len(nodes)):
                s = nodes[a]
                for bb in range(len(nodes)):
                    t = nodes[bb]; z = c + s * v + (1 - s) * t * w; y = x[i] + z
                    rho = 1 + b * np.cos(2 * np.pi * y[0]) * np.cos(2 * np.pi * y[1])
                    f = cross * (1 - s) * quadweights[a] * quadweights[bb] * rho
                    mass[i] += f; first[i] += f * z; cost[i] += f * np.dot(z, z)
            edge = q - p; length = np.sqrt(np.dot(edge, edge))
            if length < 1e-12:
                continue
            midpoint = (p + q) / 2; best = 1e10; jbest = -1; distance = 0.
            for ni in range(ptr[i], ptr[i + 1]):
                j = neighbors[ni]; d = points[j] - x[i]; dist = np.sqrt(np.dot(d, d))
                rhs = np.dot(d, d) + weights[i] - weights[j % n]
                violation = abs(2 * np.dot(d, midpoint) - rhs) / (2 * dist)
                if violation < best:
                    best = violation; jbest = j; distance = dist
            if best > 1e-7:
                if abs(abs(midpoint[0]) - .5) < 1e-7 or abs(abs(midpoint[1]) - .5) < 1e-7:
                    continue
                raise ValueError('Unidentified power-cell edge')
            if jbest % n == i:
                continue
            integral = 0.
            for a in range(len(nodes)):
                y = x[i] + p + nodes[a] * edge
                integral += quadweights[a] * (1 + b * np.cos(2 * np.pi * y[0]) * np.cos(2 * np.pi * y[1]))
            erows[ne] = i; ecols[ne] = jbest % n; edata[ne] = length * integral / (2 * distance); ne += 1
    return mass, first, cost, verts, counts, erows[:ne], ecols[:ne], edata[:ne], area, remainder, maxcost


def _scipy():
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
        from scipy.spatial import ConvexHull
    except ImportError as error:  # pragma: no cover
        raise ImportError("semi-discrete W2 needs scipy: pip install 'coulomb-flow[transport]'") from error
    return coo_matrix, spsolve, ConvexHull


def power_diagram(x: np.ndarray, weights: np.ndarray, b: float, order: int = 6) -> Dict[str, Any]:
    """Masses, costs and interface Jacobian of the periodic power cells."""
    coo_matrix, _, ConvexHull = _scipy()
    x = np.asarray(x)
    n = len(x)
    points = (x[None] + SHIFTS[:, None, :]).reshape(-1, 2)
    lifted = np.column_stack((points, np.sum(points * points, axis=1) - np.tile(weights, 9)))
    hull = ConvexHull(lifted)
    faces = hull.simplices[hull.equations[:, 2] < -1e-10]
    a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    bb = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    row = np.concatenate((a, bb)); col = np.concatenate((bb, a)); valid = row < n
    graph = coo_matrix((np.ones(valid.sum()), (row[valid], col[valid])), shape=(n, 9 * n)).tocsr()
    nodes, qw = np.polynomial.legendre.leggauss(order)
    nodes = (nodes + 1) / 2; qw = qw / 2
    m, first, cost, verts, counts, rows, cols, data, area, rem, maxcost = _cells(
        x, weights, points, graph.indptr, graph.indices, nodes, qw, float(b)
    )
    H = coo_matrix((-data, (rows, cols)), shape=(n, n)).tocsr()
    H = H + coo_matrix((np.bincount(rows, weights=data, minlength=n), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    H = (H + H.T) * .5
    dual = float(cost.sum() + np.dot(weights, 1 / n - m))
    return dict(
        mass=m, first=first, cost=cost, vertices=verts, counts=counts, H=H, dual=dual, area=area,
        mass_error_bound=2 * area * rem, cost_error_bound=2 * area * rem * maxcost,
    )


def _geometry_audit(x: np.ndarray, weights: np.ndarray, d: Dict[str, Any]) -> float:
    n = len(x); ys = []; owners = []
    for i in range(n):
        for z in d['vertices'][i, :d['counts'][i]]:
            ys.append(x[i] + z); owners.append(i)
    ys = np.array(ys); owners = np.array(owners); maximum = 0.
    for start in range(0, len(ys), 256):
        y = ys[start:start + 256]; diff = y[:, None] - x[None]; diff -= np.rint(diff)
        v = np.sum(diff * diff, axis=-1) - weights
        own = v[np.arange(len(y)), owners[start:start + len(y)]]
        maximum = max(maximum, float(np.max(own - v.min(axis=1))))
    return maximum


# --------------------------------------------------------------------------
# solver


@dataclass
class W2SquaredResult:
    """``W2^2`` between ``target`` and the uniform empirical measure on ``n`` points."""

    w2_squared: float
    w2_squared_lower: float
    w2_squared_upper: float
    weights: np.ndarray
    cell_mass: np.ndarray
    centroid_step: np.ndarray
    mass_l1: float
    quad_mass_envelope: float
    quad_cost_envelope: float
    quadrature_change: float
    geometry_violation: float
    iterations: int
    evaluations: int
    wall_seconds: float
    target_b: float
    history: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def summary(self) -> Dict[str, float]:
        """Scalar fields, ready for a CSV row."""
        keys = (
            "w2_squared", "w2_squared_lower", "w2_squared_upper", "mass_l1", "quad_mass_envelope",
            "quad_cost_envelope", "quadrature_change", "geometry_violation", "iterations",
            "evaluations", "wall_seconds", "target_b",
        )
        return {k: getattr(self, k) for k in keys}


def _as_target(target: TrigDensity | CosCosTarget) -> CosCosTarget:
    return target if isinstance(target, CosCosTarget) else CosCosTarget.from_density(target)


def semidiscrete_w2_squared(
    points: np.ndarray,
    target: TrigDensity | CosCosTarget,
    initial_weights: np.ndarray | None = None,
    tolerance: float = 1e-10,
    maxiter: int = 80,
    final_order: int = 16,
    audit: bool = True,
) -> W2SquaredResult:
    """``W2^2(target, (1/n) sum delta_{x_i})`` with a numerical bracket.

    ``initial_weights`` warm-starts the dual (pass the previous result's
    ``weights`` along a trajectory).
    """
    _, spsolve, _ = _scipy()
    b = float(_as_target(target).b)
    tick = time.perf_counter()
    x = np.asarray(points, dtype=float) % 1
    n = len(x)
    weights = np.zeros(n) if initial_weights is None else np.array(initial_weights, dtype=float)
    weights -= weights.mean()
    d = power_diagram(x, weights, b)
    evaluations = 1
    history: List[float] = []
    if d['mass'].min() < 1e-12 / n:
        weights = np.zeros(n); d = power_diagram(x, weights, b); evaluations += 1
    for _ in range(maxiter):
        residual = d['mass'] - 1 / n
        error = float(np.sum(abs(residual)))
        history.append(error)
        if error < tolerance:
            break
        H = d['H'][:-1, :-1].tocsc()
        step = np.zeros(n); step[:-1] = spsolve(H, -residual[:-1]); step -= step.mean()
        if not np.all(np.isfinite(step)):
            raise RuntimeError('Singular transport Newton system')
        accepted = False; alpha = 1.
        for _ in range(30):
            trial = weights + alpha * step; trial -= trial.mean()
            new = power_diagram(x, trial, b); evaluations += 1
            newerror = np.sum(abs(new['mass'] - 1 / n))
            if new['mass'].min() > 1e-8 / n and newerror < error * (1 - 1e-3 * alpha) and new['dual'] >= d['dual'] - 1e-12:
                weights = trial; d = new; accepted = True
                break
            alpha *= .5
        if not accepted:
            raise RuntimeError(f'Transport line search failed, L1={error:g}')
    else:
        raise RuntimeError(f'Transport did not converge: {history[-1]:g}')
    final = power_diagram(x, weights, b, order=final_order); evaluations += 1
    me = final['mass_error_bound']; ce = final['cost_error_bound']
    mass_l1 = float(np.sum(abs(final['mass'] - 1 / n)))
    delta = mass_l1 + float(me.sum()) + 1e-12
    lower = max(0., final['dual'] - float(ce.sum() + np.dot(abs(weights), me)) - 1e-12)
    upper = (np.sqrt(max(0., float(final['cost'].sum() + ce.sum()) + 1e-12)) + .5 * np.sqrt(delta)) ** 2
    violation = _geometry_audit(x, weights, final) if audit else float('nan')
    if abs(final['area'].sum() - 1) > 1e-9 or abs(final['mass'].sum() - 1) > 1e-9:
        raise RuntimeError('Power-cell partition failed normalization')
    if audit and violation > 1e-9:
        raise RuntimeError('Power cells violate omitted constraints')
    if mass_l1 > 1e-8:
        raise RuntimeError('Final quadrature changes transport mass balance')
    return W2SquaredResult(
        w2_squared=float(final['cost'].sum()),
        w2_squared_lower=float(lower),
        w2_squared_upper=float(upper),
        weights=weights,
        cell_mass=final['mass'],
        centroid_step=final['first'] / final['mass'][:, None],
        mass_l1=mass_l1,
        quad_mass_envelope=float(me.sum()),
        quad_cost_envelope=float(ce.sum()),
        quadrature_change=float(abs(final['cost'].sum() - d['cost'].sum())),
        geometry_violation=float(violation),
        iterations=len(history) - 1,
        evaluations=evaluations,
        wall_seconds=time.perf_counter() - tick,
        target_b=b,
        history=np.array(history),
    )


def w2_squared_along_trajectory(
    particles: ParticleModeTrajectory,
    target: TrigDensity | CosCosTarget | None = None,
    time_indices: Sequence[int] | None = None,
    seed_indices: Sequence[int] | None = None,
    **solver_options: Any,
) -> List[Dict[str, float]]:
    """``W2^2`` of stored particle positions against ``target`` at chosen times.

    ``target`` defaults to the model's target in ``particles.model_id``.  It
    raises ``MissingPositionsError`` for a mode-only trajectory and
    ``UnsupportedTargetError`` for a target outside the cos-cos family.  The
    dual weights are warm-started along time for each seed.
    """
    positions = particles.require_positions()
    resolved = CosCosTarget.from_model_id(particles.model_id) if target is None else _as_target(target)
    times = range(len(particles.times)) if time_indices is None else time_indices
    seeds = range(len(particles.seeds)) if seed_indices is None else seed_indices
    rows = []
    for s in seeds:
        weights = None
        for t in times:
            result = semidiscrete_w2_squared(positions[s, t], resolved, initial_weights=weights, **solver_options)
            weights = result.weights
            rows.append({"seed": int(particles.seeds[s]), "t": float(particles.times[t]), "N": int(particles.N), **result.summary()})
    return rows


def equal_mass_lloyd(
    points: np.ndarray,
    target: TrigDensity | CosCosTarget,
    iterations: int = 25,
    relative_stop: float = 1e-5,
) -> Dict[str, Any]:
    """Baseline point set: Lloyd iterations on equal-mass power cells.

    This *constructs* a quantization baseline rather than evaluating a
    stored result; it lives here because it is built from the same solver.
    """
    resolved = _as_target(target)
    start = time.perf_counter()
    x = np.asarray(points).copy()
    weights = None
    history: List[float] = []
    evaluations = 0
    for k in range(iterations + 1):
        result = semidiscrete_w2_squared(x, resolved, weights, final_order=8, audit=False)
        weights = result.weights
        history.append(result.w2_squared)
        evaluations += result.evaluations
        if k == iterations:
            break
        if len(history) > 3 and max(abs(np.diff(history[-4:]))) / history[-1] < relative_stop:
            break
        if len(history) > 1 and history[-1] > history[-2] + 1e-10:
            raise RuntimeError('Lloyd cost increased')
        x = (x + result.centroid_step) % 1
    final = semidiscrete_w2_squared(x, resolved, weights)
    return dict(
        positions=x, transport=final, w2_squared_history=np.array(history),
        iterations=len(history) - 1, evaluations=evaluations, wall_seconds=time.perf_counter() - start,
    )
