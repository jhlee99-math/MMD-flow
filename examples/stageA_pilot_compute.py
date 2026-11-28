#!/usr/bin/env python3
"""Compute and save a finite-particle covariance comparison.

Configuration:
target pi1 (a=1), initial band4, tau=0.01, N=128, 32 seeds, T=0.5,
M_f=12 cosine50, computation bands 6/8/10 (primary 8), record band 3.

This script only computes and stores.  ``stageA_pilot_evaluate.py``
rebuilds every table from the stored files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coulomb_flow import runrecord  # noqa: E402
from coulomb_flow.model import Interaction, Model, initial_preset, target_preset  # noqa: E402
from coulomb_flow.solvers import (  # noqa: E402
    CovarianceConfig,
    MeanFieldConfig,
    ParticleConfig,
    simulate_particles,
    solve_covariance,
    solve_meanfield,
)

CONFIG = {
    "target": "pi1",
    "amplitude": 1.0,
    "initial": "band4",
    "tau": 0.01,
    "interaction": {"force_cutoff": 12, "taper": "cosine50", "theta": 0.5},
    "N_list": [128],
    "seeds": 32,
    "horizon": 0.5,
    "output_dt": 0.05,
    "record_band": 3,
    "meanfield": {"grid": 128, "dt": 0.005, "store_dt": 0.005},
    "covariance": {"dt": 0.005, "computation_bands": [6, 8, 10], "primary": 8},
    "particles": {"dt": 0.005, "seed_base": 20260731, "integrator": "euler", "record_dtype": "complex64"},
    "evaluation": {"bootstrap_resamples": 200},
}


def main(out: Path) -> None:
    c = CONFIG
    target = target_preset(c["target"], c["amplitude"])
    model = Model(
        target=target,
        initial=initial_preset(c["initial"], target),
        interaction=Interaction(**c["interaction"]),
        tau=c["tau"],
    )
    run = runrecord.start_run(out, c)
    results = run / "results"

    started = time.time()
    meanfield = solve_meanfield(
        model,
        MeanFieldConfig(
            horizon=c["horizon"],
            store_band=2 * max(c["covariance"]["computation_bands"]),
            **c["meanfield"],
        ),
    )
    meanfield.save(results / "meanfield.npz")
    print(f"mean-field      {time.time() - started:6.2f}s", flush=True)

    for band in c["covariance"]["computation_bands"]:
        started = time.time()
        prediction = solve_covariance(
            model,
            meanfield,
            CovarianceConfig(
                computation_band=band,
                record_band=c["record_band"],
                dt=c["covariance"]["dt"],
                output_dt=c["output_dt"],
                # The mean field is saved every dt, so the covariance solver
                # interpolates rho at the midpoint.
                allow_interpolation=True,
            ),
        )
        prediction.save(results / f"covariance_Mc{band}.npz")
        print(f"covariance M_c={band:<3d}{time.time() - started:6.2f}s", flush=True)

    for N in c["N_list"]:
        started = time.time()
        particles = simulate_particles(
            model,
            N,
            range(c["seeds"]),
            ParticleConfig(
                horizon=c["horizon"],
                output_dt=c["output_dt"],
                record_band=c["record_band"],
                **c["particles"],
            ),
        )
        particles.save(results / f"particles_N{N}.npz")
        print(f"particles N={N:<5d}{time.time() - started:6.2f}s", flush=True)
    print(f"stored in {run}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/stageA_pilot"))
    main(parser.parse_args().out)
