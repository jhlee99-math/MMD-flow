"""Paired family bootstrap."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from coulomb_flow.evaluation.statistics import paired_bootstrap  # noqa: E402


class PairedBootstrapTests(unittest.TestCase):
    def test_percentile_interval_coverage(self) -> None:
        rng = np.random.default_rng(0)
        hits, reps = 0, 400
        for rep in range(reps):
            values = rng.normal(loc=1.0, scale=1.0, size=30)
            row = paired_bootstrap({"x": values}, resamples=2000, seed=rep)[0]
            hits += row["ci_low"] <= 1.0 <= row["ci_high"]
        # Percentile intervals slightly under-cover at n=30; allow binomial slack.
        self.assertGreater(hits / reps, 0.90)
        self.assertLess(hits / reps, 0.98)

    def test_pairing_narrows_contrasts_of_correlated_arms(self) -> None:
        rng = np.random.default_rng(1)
        family_effect = rng.normal(size=16)
        a = family_effect + 0.01 * rng.normal(size=16)
        b = family_effect + 0.05 + 0.01 * rng.normal(size=16)
        paired = paired_bootstrap({"a": a, "b": b}, contrasts=[("a", "b")], resamples=4000, seed=3)[-1]
        # Unpaired: resample each arm with its own indices.
        ra = paired_bootstrap({"a": a}, resamples=4000, seed=4)
        rb = paired_bootstrap({"b": b}, resamples=4000, seed=5)
        unpaired_sd = math.hypot(ra[0]["bootstrap_sd"], rb[0]["bootstrap_sd"])
        self.assertLess(paired["bootstrap_sd"], 0.1 * unpaired_sd)
        self.assertGreater(paired["ci_low"], 0.0)  # the paired design resolves the 0.05 shift

    def test_input_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "same family order"):
            paired_bootstrap({"a": np.zeros(5), "b": np.zeros(6)})
        with self.assertRaises(KeyError):
            paired_bootstrap({"a": np.zeros(5)}, contrasts=[("a", "c")])


if __name__ == "__main__":
    unittest.main()
