#!/usr/bin/env python3
"""Evaluate the finite-particle covariance comparison from saved results.

Reads ``<run>/run.json`` and ``<run>/results/*.npz``; writes ``<run>/tables``
and ``<run>/report.md``.  No solver is imported -- the script checks this
before it exits.

The thresholds are specific to this covariance pilot.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from coulomb_flow import runrecord  # noqa: E402
from coulomb_flow.evaluation.convergence import covariance_refinement_rows  # noqa: E402
from coulomb_flow.evaluation.fluctuations import compare_equal_time, pooled_z_summary  # noqa: E402
from coulomb_flow.evaluation.statistics import n_scaling_rows  # noqa: E402
from coulomb_flow.trajectory import (  # noqa: E402
    CovariancePrediction,
    MeanFieldTrajectory,
    ParticleModeTrajectory,
)


def main(run: Path) -> int:
    config = runrecord.read_run(run)["config"]
    results, tables = run / "results", run / "tables"
    meanfield = MeanFieldTrajectory.load(results / "meanfield.npz")
    tables.mkdir(parents=True, exist_ok=True)
    bands = config["covariance"]["computation_bands"]
    primary = config["covariance"]["primary"]
    predictions = {b: CovariancePrediction.load(results / f"covariance_Mc{b}.npz") for b in bands}

    comparison_rows, bootstrap_rows = [], []
    residual, debiased, mean_norm = [], [], []
    seed_base = int(config["particles"]["seed_base"])
    for N_index, N in enumerate(config["N_list"]):
        particles = ParticleModeTrajectory.load(results / f"particles_N{N}.npz")
        comparison = compare_equal_time(
            particles,
            meanfield,
            predictions[primary],
            bootstrap_resamples=int(config["evaluation"]["bootstrap_resamples"]),
            bootstrap_seed=seed_base + 1000 * N_index,
        )
        comparison_rows += comparison.rows
        bootstrap_rows += comparison.bootstrap_rows
        residual.append([r["residual_frobenius"] for r in comparison.rows])
        debiased.append([r["debiased_residual_frobenius"] for r in comparison.rows])
        mean_norm.append([r["mean_eta_norm"] for r in comparison.rows])
        np.savez_compressed(
            tables / f"equal_time_estimate_N{N}.npz",
            C_hat=comparison.estimate.covariance,
            mean_eta=comparison.estimate.mean,
            se_real=comparison.estimate.se_real,
            se_imag=comparison.estimate.se_imag,
            C_pred=comparison.predicted,
            rho_hat=comparison.rho_hat,
        )
    times = predictions[primary].times
    scaling_rows = n_scaling_rows(
        times,
        config["N_list"],
        {
            "raw_residual": np.asarray(residual),
            "debiased_residual": np.asarray(debiased),
            "mean_eta_norm": np.asarray(mean_norm),
        },
    )
    refinement_rows = covariance_refinement_rows(predictions, primary)

    pooled = pooled_z_summary(comparison_rows)
    final_slope = [
        r for r in scaling_rows if r["quantity"] == "debiased_residual" and abs(r["t"] - times[-1]) < 1e-12
    ][0]
    z_pass = (
        pooled["diag_z_rms_median"] <= 2.5
        and pooled["offdiag_z_rms_median"] <= 2.5
        and pooled["diag_z_frac_abs_le_3_median"] >= 0.90
        and pooled["offdiag_z_frac_abs_le_3_median"] >= 0.90
    )
    resolved = math.isfinite(final_slope["slope"]) and final_slope["slope"] < 0.0
    acceptance = {
        **pooled,
        "final_debiased_residual_slope": final_slope["slope"],
        "z_score_pass": bool(z_pass),
        "residual_decrease_resolved": bool(resolved),
    }

    runrecord.write_rows(tables / "equal_time_comparison.csv", comparison_rows)
    runrecord.write_rows(tables / "bootstrap_validation.csv", bootstrap_rows)
    runrecord.write_rows(tables / "residual_scaling.csv", scaling_rows)
    runrecord.write_rows(tables / "Mc_refinement.csv", refinement_rows)
    runrecord.write_json(tables / "acceptance.json", acceptance)
    report = [
        "# Stage A pilot (coulomb_flow re-run)",
        "",
        "Finite-band comparison with the leading Gaussian covariance; not a proof.",
        "",
        f"- median diagonal z RMS: `{pooled['diag_z_rms_median']:.4g}`",
        f"- median off-diagonal z RMS: `{pooled['offdiag_z_rms_median']:.4g}`",
        f"- median fraction |z|<=3: diag `{pooled['diag_z_frac_abs_le_3_median']:.3f}`, "
        f"off-diag `{pooled['offdiag_z_frac_abs_le_3_median']:.3f}`",
        f"- leading-covariance z gate: **{'PASS' if z_pass else 'FAIL'}**",
        f"- residual N-slope: `{final_slope['slope']:.4g}` "
        f"({'resolved' if resolved else 'not resolved: single N or not decreasing'})",
        f"- max relative change across M_c {bands}: "
        f"`{max(r['max_relative_record_block_change'] for r in refinement_rows):.3g}`",
    ]
    (run / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))

    leaked = sorted(m for m in sys.modules if m.startswith("coulomb_flow.solvers"))
    if leaked:
        raise SystemExit(f"evaluation imported solver modules: {leaked}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/stageA_pilot"))
    raise SystemExit(main(parser.parse_args().run))
