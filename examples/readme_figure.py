#!/usr/bin/env python3
"""Make the README animation: one Coulomb flow from iid uniform points to the target.

Model: ``RieszInteraction(1)`` (untruncated periodic Coulomb), target
``1 + 0.8 cos(2 pi x) cos(2 pi y)``, tau = 0, N = 400, one seed.  Solver:
Ewald force + adaptive ``dopri5``.

Two stages, like every other example: compute and store, then draw from the
stored files.

    python examples/readme_figure.py compute    # needs the ewald and transport extras
    python examples/readme_figure.py render     # needs Pillow; imports no solver

``compute`` stores the particle paths and the semi-discrete ``N * W2^2`` to
the target at each frame.  ``render`` writes ``docs/figures/coulomb_flow.gif``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from coulomb_flow import runrecord  # noqa: E402
from coulomb_flow.trajectory import ParticleModeTrajectory  # noqa: E402

N, B, HORIZON, OUTPUT_DT = 400, 0.8, 12.0, 0.05
# Frame times: every output until t = 2, where most of the motion happens, then every fifth.
FRAME_STRIDE_EARLY, EARLY_UNTIL, FRAME_STRIDE_LATE = 1, 2.0, 5


def frame_indices(times: np.ndarray) -> list[int]:
    early = [i for i, t in enumerate(times) if t <= EARLY_UNTIL + 1e-9][::FRAME_STRIDE_EARLY]
    late = list(range(early[-1], len(times), FRAME_STRIDE_LATE))[1:]
    return early + late


def compute(run: Path) -> None:
    from coulomb_flow.evaluation.transport import CosCosTarget, semidiscrete_w2_squared
    from coulomb_flow.model import Model, RieszInteraction, uniform
    from coulomb_flow.solvers import ParticleConfig, simulate_particles

    target = CosCosTarget(B)
    model = Model(target=target.to_density(), initial=uniform(), interaction=RieszInteraction(1.0), tau=0.0)
    config = ParticleConfig(horizon=HORIZON, output_dt=OUTPUT_DT, integrator="dopri5", force_backend="ewald", store_positions=True)
    runrecord.start_run(run, {"N": N, "b": B, "horizon": HORIZON, "output_dt": OUTPUT_DT, "model": model.identity()})
    trajectory = simulate_particles(model, N, range(1), config)
    trajectory.save(run / "results" / "particles.npz")
    rows, weights = [], None
    for index in frame_indices(trajectory.times):
        result = semidiscrete_w2_squared(trajectory.positions[0, index], target, initial_weights=weights)
        weights = result.weights
        rows.append({"index": index, "t": float(trajectory.times[index]), "N_W2_squared": N * result.w2_squared})
    runrecord.write_rows(run / "tables" / "w2.csv", rows)
    print(f"stored {len(rows)} frames in {run}: {trajectory.solver['steps']} accepted steps, "
          f"N*W2^2 {rows[0]['N_W2_squared']:.3f} -> {rows[-1]['N_W2_squared']:.3f}")


# ---------------------------------------------------------------------------
# Drawing.  Everything below reads the stored run only.

SCALE = 2  # draw at 2x and downsample, for smooth dots and text
WIDTH, HEIGHT = 780, 452
PANEL, PANEL_X, PANEL_Y = 360, 24, 60
CHART_X0, CHART_X1, CHART_Y0, CHART_Y1 = 462, 748, 168, 396
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2dd"
SERIES = "#2a78d6"
# One-hue sequential ramp for the density, light (low) to dark (high).
RAMP = ("#e6f0fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
DENSITY_LEVELS = 24
DOT_FILL, DOT_RING = "#eda100", "#0b0b0b"


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)


def colormap(unit: np.ndarray) -> np.ndarray:
    stops = np.stack([rgb(c) for c in RAMP])
    position = np.clip(unit, 0.0, 1.0) * (len(RAMP) - 1)
    low = np.minimum(position.astype(int), len(RAMP) - 2)
    weight = (position - low)[..., None]
    return np.rint((1 - weight) * stops[low] + weight * stops[low + 1]).astype(np.uint8)


def render(run: Path, out: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    config = runrecord.read_run(run)["config"]
    trajectory = ParticleModeTrajectory.load(run / "results" / "particles.npz")
    positions = trajectory.require_positions()[0] % 1.0
    with (run / "tables" / "w2.csv").open(newline="", encoding="utf-8") as handle:
        rows = [{"index": int(r["index"]), "t": float(r["t"]), "value": float(r["N_W2_squared"])} for r in csv.DictReader(handle)]
    b, count = float(config["b"]), int(config["N"])

    def font(size: float, bold: bool = False):
        for path in ("/System/Library/Fonts/SFNS.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                face = ImageFont.truetype(path, int(round(size * SCALE)))
            except OSError:
                continue
            if bold:
                try:
                    face.set_variation_by_name("Semibold")
                except (OSError, ValueError):
                    pass
            return face
        return ImageFont.load_default(int(round(size * SCALE)))

    def s(value: float) -> float:
        return value * SCALE

    # Static layer: card, density panel, colour bar, chart axes.
    size = SCALE * PANEL
    centers = (np.arange(size) + 0.5) / size
    gx, gy = np.meshgrid(centers, centers[::-1])  # row 0 is the top, y = 1
    unit = (np.cos(2 * np.pi * gx) * np.cos(2 * np.pi * gy) + 1.0) / 2.0
    unit = (np.floor(unit * DENSITY_LEVELS) + 0.5) / DENSITY_LEVELS  # few flat bands: compresses well in a GIF
    base = Image.new("RGB", (SCALE * WIDTH, SCALE * HEIGHT), SURFACE)
    base.paste(Image.fromarray(colormap(unit), "RGB"), (SCALE * PANEL_X, SCALE * PANEL_Y))
    draw = ImageDraw.Draw(base)
    draw.text((s(PANEL_X), s(14)), "Coulomb particle flow on the torus", font=font(17, bold=True), fill=INK)
    draw.text((s(PANEL_X), s(37)), f"{count} particles, iid uniform start, target π = 1 + {b:g} cos(2πx) cos(2πy)", font=font(12.5), fill=MUTED)
    bar_y = PANEL_Y + PANEL + 12
    bar = colormap(np.tile(np.linspace(0, 1, s(120).__int__()), (int(s(10)), 1)))
    draw.text((s(PANEL_X), s(bar_y - 2)), "target density", font=font(11.5), fill=MUTED)
    draw.text((s(PANEL_X + 104), s(bar_y - 2)), f"{1 - b:g}", font=font(11.5), fill=MUTED, anchor="ra")
    base.paste(Image.fromarray(bar, "RGB"), (int(s(PANEL_X + 110)), int(s(bar_y))))
    draw.text((s(PANEL_X + 236), s(bar_y - 2)), f"{1 + b:g}", font=font(11.5), fill=MUTED)

    low_tick, high_tick = 0.1, 3.0
    log_low, log_high = np.log(low_tick), np.log(max(high_tick, 1.15 * max(r["value"] for r in rows)))

    def chart_xy(t: float, value: float) -> tuple[float, float]:
        x = CHART_X0 + (CHART_X1 - CHART_X0) * t / float(config["horizon"])
        y = CHART_Y1 - (CHART_Y1 - CHART_Y0) * (np.log(value) - log_low) / (log_high - log_low)
        return s(x), s(y)

    draw.text((s(CHART_X0), s(CHART_Y0 - 24)), "N·W₂² along the flow (log scale)", font=font(11.5), fill=MUTED)
    for tick in (0.1, 0.3, 1.0, 3.0):
        _, y = chart_xy(0.0, tick)
        draw.line([(s(CHART_X0), y), (s(CHART_X1), y)], fill=GRID, width=SCALE)
        draw.text((s(CHART_X0 - 8), y), f"{tick:g}", font=font(11), fill=MUTED, anchor="rm")
    for tick in (0, 4, 8, 12):
        x, _ = chart_xy(float(tick), low_tick)
        draw.text((x, s(CHART_Y1 + 8)), f"{tick}", font=font(11), fill=MUTED, anchor="ma")
    draw.text((s(CHART_X1), s(CHART_Y1 + 24)), "time t", font=font(11), fill=MUTED, anchor="ra")

    # One fixed palette for every frame, so colours never flicker.
    palette_colors = [colormap(np.array((i + 0.5) / DENSITY_LEVELS)) for i in range(DENSITY_LEVELS)]
    palette_colors += [colormap(np.array(x)) for x in np.linspace(0, 1, 24)]
    anchors = [rgb(c) for c in (SURFACE, INK, MUTED, GRID, SERIES, DOT_FILL, DOT_RING)]
    for a in anchors:  # blends between ink colours, for antialiased edges
        for c in anchors:
            palette_colors += [np.rint(a + (c - a) * w) for w in (0.0, 0.33, 0.67)]
    for stop in (RAMP[1], RAMP[4], RAMP[7]):  # dots over the density
        for dot in (DOT_FILL, DOT_RING):
            palette_colors += [np.rint(rgb(stop) + (rgb(dot) - rgb(stop)) * w) for w in (0.33, 0.67)]
    unique = list(dict.fromkeys(tuple(int(v) for v in c) for c in palette_colors))[:255]
    transparent = 255  # reserved: "same as the previous frame"
    palette_image = Image.new("P", (1, 1))
    padded = unique + [unique[-1]] * (256 - len(unique))  # no stray colours in the unused slots
    palette_image.putpalette([v for c in padded for v in c])

    radius, ring = s(3.1), s(0.9)
    panel_box = (SCALE * PANEL_X, SCALE * PANEL_Y, SCALE * (PANEL_X + PANEL), SCALE * (PANEL_Y + PANEL))
    density_layer = base.crop(panel_box)
    frames, durations, previous, full = [], [], None, []
    curve = [chart_xy(r["t"], r["value"]) for r in rows]
    for k, row in enumerate(rows):
        frame = base.copy()
        layer = density_layer.copy()  # dots are clipped to the panel and wrap around the torus
        draw = ImageDraw.Draw(layer)
        for px, py in positions[row["index"]]:
            for wx in (-1, 0, 1):
                for wy in (-1, 0, 1):
                    cx, cy = s(PANEL * (px + wx)), s(PANEL * (1 - py + wy))
                    if -radius < cx < size + radius and -radius < cy < size + radius:
                        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=DOT_RING)
                        draw.ellipse([cx - radius + ring, cy - radius + ring, cx + radius - ring, cy + radius - ring], fill=DOT_FILL)
        frame.paste(layer, panel_box[:2])
        draw = ImageDraw.Draw(frame)
        draw.rectangle([s(PANEL_X), s(PANEL_Y), s(PANEL_X + PANEL) - 1, s(PANEL_Y + PANEL) - 1], outline="#8a8984", width=SCALE)
        # Readouts.
        draw.text((s(CHART_X0), s(PANEL_Y)), f"t = {row['t']:.2f}", font=font(15, bold=True), fill=INK)
        draw.text((s(CHART_X0), s(PANEL_Y + 26)), f"N·W₂² = {row['value']:.2f}", font=font(24, bold=True), fill=INK)
        draw.text((s(CHART_X0), s(PANEL_Y + 58)), "transport cost to the target, times N", font=font(11.5), fill=MUTED)
        if k > 0:
            draw.line(curve[: k + 1], fill=SERIES, width=2 * SCALE, joint="curve")
        x, y = curve[k]
        draw.ellipse([x - s(6), y - s(6), x + s(6), y + s(6)], fill=SURFACE)
        draw.ellipse([x - s(4), y - s(4), x + s(4), y + s(4)], fill=SERIES)
        small = frame.resize((WIDTH, HEIGHT), Image.LANCZOS)
        indexed = np.asarray(small.quantize(palette=palette_image, dither=Image.Dither.NONE)).copy()
        assert int(indexed.max()) < len(unique)
        # Store only the pixels that changed; the rest keep the previous frame's colour.
        delta = indexed if previous is None else np.where(indexed == previous, transparent, indexed).astype(np.uint8)
        previous = indexed
        full.append(indexed)
        image = Image.fromarray(delta, "P")
        image.putpalette(palette_image.getpalette())
        frames.append(image)
        durations.append(70 if row["t"] < EARLY_UNTIL else 90)
    durations[0], durations[-1] = 900, 2500
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False, disposal=1, transparency=transparent)
    # Decode the file and compare with what was meant, pixel by pixel.
    lookup = np.array(unique + [(0, 0, 0)] * (256 - len(unique)), dtype=np.uint8)
    with Image.open(out) as written:
        assert written.n_frames == len(full)
        for k, indexed in enumerate(full):
            written.seek(k)
            assert np.array_equal(np.asarray(written.convert("RGB")), lookup[indexed]), f"frame {k} decodes wrongly"
    print(f"wrote {out}: {len(frames)} frames, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("compute", "render"))
    parser.add_argument("--run", type=Path, default=HERE / "runs" / "readme_figure")
    parser.add_argument("--out", type=Path, default=HERE / "docs" / "figures" / "coulomb_flow.gif")
    args = parser.parse_args()
    if args.stage == "compute":
        compute(args.run)
    else:
        render(args.run, args.out)
