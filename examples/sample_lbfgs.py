#!/usr/bin/env python3
"""Compress torus target samples by minimizing squared MMD with L-BFGS.

The fit receives only the target samples and initial particles. The benchmark
uses a known synthetic density to draw training and test sets and to evaluate
the final particles. The density itself never enters the objective.

    python examples/sample_lbfgs.py compute
    python examples/sample_lbfgs.py render
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coulomb_flow.evaluation.metrics import (  # noqa: E402
    BesselPotential, centered_grid, density_grid, empirical_grid,
)
from coulomb_flow.model import TWOPI  # noqa: E402


KERNEL = BesselPotential(power=3.5, length=0.2)
B, N, N_TRAIN, N_TEST = 0.8, 400, 4096, 16384
R_FIT, R_EVAL = 16, 64
SEEDS, MAXITER = (0, 1, 2), 500


def loss_and_gradient(flat, target_hat, weights, frequencies):
    """Scaled objective N·MMD²/2 and its exact particle gradient."""
    x, y = flat.reshape(-1, 2).T
    px = np.exp(-1j * x[:, None] * frequencies)
    py = np.exp(-1j * y[:, None] * frequencies)
    diff = (px.T @ py) / len(x) - target_hat
    weighted = weights * diff.conj()
    value = 0.5 * len(x) * np.sum((weighted * diff).real)

    dpx, dpy = -1j * frequencies * px, -1j * frequencies * py
    gx = np.sum(dpx * (py @ weighted.T), axis=1).real
    gy = np.sum(dpy * (px @ weighted), axis=1).real
    return float(value), np.column_stack((gx, gy)).ravel()


def fit_particle_cloud(samples, initial, radius=R_FIT, maxiter=MAXITER, callback=None):
    """Return SciPy's L-BFGS result for equally weighted particles on the torus.

    Coordinates are unconstrained during line search because the loss is
    periodic. Wrap the returned positions modulo 1 for display or evaluation.
    """
    from scipy.optimize import minimize

    samples, initial = np.asarray(samples, dtype=float), np.asarray(initial, dtype=float)
    for points in (samples, initial):
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.all(np.isfinite(points)):
            raise ValueError("samples and initial positions must be finite, nonempty (n, 2) arrays")
    if radius < 1 or maxiter < 1:
        raise ValueError("radius and maxiter must be positive")
    _, _, norm2 = centered_grid(radius)
    target_hat = empirical_grid(samples % 1, radius)
    weights = KERNEL.weight(norm2)
    frequencies = TWOPI * np.arange(-radius, radius + 1)
    return minimize(
        loss_and_gradient, (initial % 1).ravel(), args=(target_hat, weights, frequencies),
        method="L-BFGS-B", jac=True, callback=callback,
        options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-9, "maxls": 30},
    )


def compute(run, maxiter):
    from coulomb_flow import runrecord
    from coulomb_flow.evaluation.transport import CosCosTarget, rosenblatt_map, semidiscrete_w2_squared

    target = CosCosTarget(B)
    oracle = density_grid(target.to_density(), R_EVAL)
    _, _, norms = centered_grid(R_EVAL)
    weights = KERNEL.weight(norms)
    fit_weights = KERNEL.weight(centered_grid(R_FIT)[2])
    rows = []
    runrecord.start_run(run, {
        "b": B, "particles": N, "training_size": N_TRAIN, "test_size": N_TEST, "seeds": SEEDS,
        "fit_radius": R_FIT, "evaluation_radius": R_EVAL, "kernel": KERNEL.identity(),
        "maxiter": maxiter,
    })

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        initial = rng.random((N, 2))
        training = rosenblatt_map(rng.random((N_TRAIN, 2)), target)
        test = rosenblatt_map(rng.random((N_TEST, 2)), target)
        train_coeff = empirical_grid(training, R_FIT)
        test_coeff = empirical_grid(test, R_EVAL)

        def training_mmd(points):
            diff = empirical_grid(points, R_FIT) - train_coeff
            return float(np.sum(fit_weights * np.abs(diff)**2))

        history = [initial.copy()]
        def record(points):
            history.append(points.reshape(-1, 2) % 1)

        result = fit_particle_cloud(
            training, initial, maxiter=maxiter, callback=record if seed == SEEDS[0] else None,
        )
        final = result.x.reshape(-1, 2) % 1
        print(f"seed {seed}: {result.message} ({result.nit} iterations, {result.nfev} evaluations)", flush=True)

        for label, points in (("uniform start", initial), ("iid target", training[:N]), ("L-BFGS", final)):
            coeff = empirical_grid(points, R_EVAL)
            outcome = semidiscrete_w2_squared(points, target)
            row = {
                "seed": seed, "method": label, "train_mmd2": training_mmd(points),
                "test_mmd2": float(np.sum(weights * np.abs(coeff - test_coeff)**2)),
                "true_mmd2": float(np.sum(weights * np.abs(coeff - oracle)**2)),
                "n_w2_squared": N * outcome.w2_squared,
            }
            rows.append(row)
            print(row, flush=True)
        if seed == SEEDS[0]:
            frames = np.unique(np.r_[np.arange(0, min(41, len(history)), 2),
                                     np.linspace(min(40, len(history) - 1), len(history) - 1, 35, dtype=int)])
            positions = np.asarray(history)[frames]
            np.savez_compressed(run / "results" / "iterations.npz",
                                iterations=frames, positions=positions, training=training,
                                train_mmd2=[training_mmd(points) for points in positions])
    runrecord.write_rows(run / "tables" / "sample_lbfgs.csv", rows)


def figure_font(points):
    from PIL import ImageFont

    for path in ("/System/Library/Fonts/SFNS.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, points)
        except OSError:
            continue
    return ImageFont.load_default(points)


def render(run, out):
    """Draw the recorded accepted iterates over the actual target samples."""
    from PIL import Image, ImageDraw

    with np.load(run / "results" / "iterations.npz") as data:
        iterations, positions, samples, errors = (
            data[name] for name in ("iterations", "positions", "training", "train_mmd2")
        )

    size = (780, 390)
    x0, y0, side = 26, 60, 294
    left, top, right, bottom = 408, 151, 746, 333
    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2dd"
    sample_color, dot, line = "#cfdded", "#eda100", "#245782"

    large, medium, small = map(figure_font, (25, 16, 13))
    base = Image.new("RGB", size, surface)
    draw = ImageDraw.Draw(base)
    draw.text((x0, 12), "L-BFGS particle compression on the torus", font=large, fill=ink)
    draw.text((x0, 42), f"{positions.shape[1]:,} particles fitted to {len(samples):,} target draws",
              font=small, fill=muted)
    draw.rectangle((x0, y0, x0 + side, y0 + side), fill="#f5f8fc", outline=grid)
    for x, y in samples:
        px, py = x0 + x * side, y0 + (1 - y) * side
        draw.ellipse((px - 0.6, py - 0.6, px + 0.6, py + 0.6), fill=sample_color)
    for x, color, label in ((x0, sample_color, "Target samples"), (x0 + 135, dot, "Fitted particles")):
        draw.ellipse((x, 369, x + 8, 377), fill=color)
        draw.text((x + 14, 364), label, font=small, fill=muted)
    draw.text((left, top - 25), "Training MMD² (log scale)", font=medium, fill=ink)
    with np.errstate(divide="ignore"):
        log_errors = np.log10(np.maximum(errors, np.finfo(float).tiny))
    log_min, log_max = np.floor(log_errors.min()), np.ceil(log_errors.max())
    log_iters = np.log10(1 + iterations)

    def chart_y(log_error):
        return bottom - (bottom - top) * (log_error - log_min) / (log_max - log_min)

    def chart_x(log_iteration):
        return left + (right - left) * log_iteration / log_iters[-1]

    for power in range(int(log_min), int(log_max) + 1, 2):
        y = chart_y(power)
        draw.line((left, y, right, y), fill=grid)
        draw.text((left - 10, y), f"1e{power}", anchor="rm", font=small, fill=muted)
    for iteration in (0, 10, 100, int(iterations[-1])):
        x = chart_x(np.log10(1 + iteration))
        draw.line((x, top, x, bottom), fill=grid)
        draw.text((x, bottom + 9), str(iteration), anchor="ma", font=small, fill=muted)
    draw.text((right, 367), "Accepted iteration (log spacing)", anchor="ra", font=small, fill=muted)
    curve = list(zip(map(chart_x, log_iters), map(chart_y, log_errors)))

    frames = []
    for index, (iteration, state, error) in enumerate(zip(iterations, positions, errors)):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        for x, y in state:
            px, py = x0 + x * side, y0 + (1 - y) * side
            draw.ellipse((px - 2.3, py - 2.3, px + 2.3, py + 2.3), fill=dot, outline=ink)
        draw.text((left, 62), f"Iteration {iteration:,}", font=medium, fill=muted)
        draw.text((left, 87), f"MMD² = {error:.2e}", font=large, fill=ink)
        if index:
            draw.line(curve[:index + 1], fill=line, width=2)
        x, y = curve[index]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=dot, outline=ink)
        palette = frames[0] if frames else None
        frames.append(frame.quantize(colors=128, palette=palette, dither=Image.Dither.NONE))

    out.parent.mkdir(parents=True, exist_ok=True)
    durations = [750] + [60] * (len(frames) - 2) + [1400]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
    print(f"wrote {len(frames)} frames to {out}")


def render_results(run, out):
    """Draw the paired comparisons from the stored per-seed CSV."""
    from PIL import Image, ImageDraw

    with (run / "tables" / "sample_lbfgs.csv").open(newline="", encoding="utf-8") as handle:
        rows = {(int(row["seed"]), row["method"]): row for row in csv.DictReader(handle)}
    seeds = sorted({seed for seed, _ in rows})
    methods = ("iid target", "L-BFGS")
    panels = (
        ("Held-out MMD² (× 10⁻⁴)", "test_mmd2", 1e4, 1.0, ".2f"),
        ("N · W₂² to the known density", "n_w2_squared", 1.0, 0.2, ".3f"),
    )

    scale = 2
    fig = Image.new("RGB", (780 * scale, 325 * scale), "#fcfcfb")
    draw = ImageDraw.Draw(fig)
    ink, muted, grid = "#172032", "#566070", "#e1e5eb"
    colors = ("#53768f", "#af4b1e")
    heading, panel_font, small, bold = map(figure_font, (46, 36, 28, 32))

    def write(x, y, value, font=small, fill=muted, anchor="la"):
        draw.text((scale * x, scale * y), value, font=font, fill=fill, anchor=anchor)

    def line(x1, y1, x2, y2, fill, width=1):
        draw.line((scale * x1, scale * y1, scale * x2, scale * y2), fill=fill, width=width * scale)

    write(24, 16, "Equal-size particle clouds", heading, ink)
    write(24, 49, f"{len(seeds)} paired seeds · {N:,} particles per method · Lower is better")
    write(24, 298, "Thin lines connect the same seed. Thick bars and labels show means.")

    for number, (title, key, units, tick, mean_format) in enumerate(panels):
        values = np.array([[float(rows[seed, method][key]) for method in methods] for seed in seeds]) * units
        ceiling = tick * np.ceil(1.16 * values.max() / tick)
        panel_left = 24 + number * 380
        axis_left, axis_right = panel_left + 46, panel_left + 331
        top, bottom = 118, 253
        group_x = (axis_left + 66, axis_right - 57)

        def y_coord(value):
            return bottom - (bottom - top) * value / ceiling

        write(panel_left, 82, title, panel_font, ink)
        for value in np.linspace(0.0, ceiling, int(round(ceiling / tick)) + 1):
            y = y_coord(value)
            line(axis_left, y, axis_right, y, grid)
            write(axis_left - 10, y, f"{value:g}", anchor="rm")

        for offset, pair in zip(np.linspace(-7, 7, len(values)), values):
            a, b = (x + offset for x in group_x)
            ya, yb = map(y_coord, pair)
            line(a, ya, b, yb, "#a0a9b4")
            for x, y, color in zip((a, b), (ya, yb), colors):
                draw.ellipse(tuple(scale * e for e in (x - 2.8, y - 2.8, x + 2.8, y + 2.8)), fill=color)

        for x, mean, highest, color, label in zip(group_x, values.mean(0), values.max(0), colors, ("IID subsample", "L-BFGS")):
            y = y_coord(mean)
            line(x - 13, y, x + 13, y, color, width=2)
            write(x, y_coord(highest) - 7, format(mean, mean_format), bold, color, "mb")
            write(x, bottom + 10, label, anchor="ma")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out, optimize=True)
    print(f"wrote paired results to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compute", "render"))
    parser.add_argument("--maxiter", type=int, default=MAXITER, help="iteration budget for compute")
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "sample_lbfgs")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures" / "sample_lbfgs.gif")
    args = parser.parse_args()
    if args.stage == "compute":
        compute(args.run, args.maxiter)
    else:
        render(args.run, args.out)
        render_results(args.run, args.out.with_name(f"{args.out.stem}_results.png"))


if __name__ == "__main__":
    main()
