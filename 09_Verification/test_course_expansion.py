"""Unit tests for workload, factorial, interval, and Pareto calculations."""

import math
from pathlib import Path
import sys
import unittest

from scipy.stats import lognorm

project = Path(__file__).resolve().parent.parent
experiments = project / "07_Experiments" if (project / "07_Experiments").is_dir() else project
sys.path.insert(0, str(experiments))
from run_course_expansion import ORIGINAL, factorial_design
from expansion_analysis import capped_lognormal_mean, factorial_effects, nominal_workload, normal_interval, pareto_members
from src.schema import ScenarioConfig


class CourseExpansionAnalysisTests(unittest.TestCase):
    def test_capped_mean_against_numerical_expectation(self):
        median = 45 / math.sqrt(1 + (11 / 45) ** 2)
        shape = math.sqrt(2 * math.log(45 / median))
        independent = lognorm(shape, scale=median).expect(lambda x: min(x, 60))
        self.assertAlmostEqual(capped_lognormal_mean(45, 11, 60), independent, places=6)
        self.assertEqual(capped_lognormal_mean(65, 0, 60), 60)

    def test_load_arithmetic_respects_counter_size_and_booked_noshows(self):
        cfg = ScenarioConfig(
            "HAND", ORIGINAL["Reference"], walkin_rates_per_min=(0.02, 0.02, 0.02),
            walkin_size_probs=(0, 1, 0, 0, 0, 0), reservation_size_probs=(0, 0, 0, 0, 1, 0),
            reservation_Slot_means=(1, 1, 1), reservation_noshow_prob=0.25,
            dining_means_min=(40, 60, 80, 80), dining_sds_min=(0, 0, 0, 0),
        )
        load = {row["pool"]: row for row in nominal_workload(cfg) if row["start_min"] == 0}
        self.assertAlmostEqual(load["Counter seats"]["dining_equiv_units"], 0.02 * 2 * 40)
        self.assertEqual(load["Four-seat booths"]["dining_equiv_units"], 0)
        self.assertAlmostEqual(load["Six-seat booths"]["dining_equiv_units"], 0.75 / 15 * 60)
        self.assertEqual(load["Whole layout"]["capacity"], 56)
        self.assertAlmostEqual(load["Whole layout"]["dining_equiv_units"], 1.6 + 3 * 6)
        self.assertAlmostEqual(load["Cleaning crew"]["cleaning_equiv_units"], 0.02 * 1.8 + 0.05 * 4.2)

    def test_factor_direction_and_interaction_scaling(self):
        self.assertEqual(factorial_effects(10, 14, 16, 28), {
            "bypass_high_minus_low": 8, "wait_high_minus_low": 10, "bypass_by_wait": 4,
        })
        cfg = ScenarioConfig("HAND", ORIGINAL["Reference"])
        design = factorial_design(cfg, {"bypass_limits": [2, 4], "eligible_wait_min": [15, 25]})
        self.assertEqual(list(design.values()), [(2, 15), (4, 15), (2, 25), (4, 25)])
        self.assertEqual(design["Safeguard"], (4, 25))

    def test_interval_uses_sample_variance_and_skips_undefined_values(self):
        result = normal_interval([-1, 0, 1, None, float("nan")])
        self.assertEqual((result["n"], result["mean"]), (3, 0))
        self.assertAlmostEqual(result["ci95_high"], 1.96 / math.sqrt(3))
        self.assertAlmostEqual(result["ci95_low"], -1.96 / math.sqrt(3))
        self.assertIsNone(normal_interval([0])["half_width"])

    def test_pareto_direction_and_equal_points(self):
        points = {"a": (5, 9), "b": (7, 12), "c": (5, 8), "d": (8, 12), "e": (5, 9)}
        self.assertEqual(pareto_members(points), {"a", "b", "e"})


if __name__ == "__main__":
    unittest.main()
