"""Tests for training/test separation and metric edge cases, on made-up feature rows."""
import unittest
from unittest import mock

try:
    import numpy as np
    import sklearn  # noqa: F401
except ImportError:
    raise unittest.SkipTest("NumPy or scikit-learn is not installed; see README.md") from None

from homa.benchmark import (DETECTORS, FEATURE_SETS, SEEDS, fit_isolation_forest, fit_rms,
                            flight_result, later_healthy_check, rate, report, run)
from homa.features import FEATURE_COLUMNS, SKIP_SECONDS
from homa.vibration_input import SAMPLE_RATE_HZ, WINDOW_SAMPLES


def rows(flight, split, label, level, count=300, seed=0):
    values = np.random.default_rng(seed).normal(level, 0.1, (count, len(FEATURE_COLUMNS)))
    return [{"flight_id": flight, "split": split, "label": label,
             "start_s": f"{10 + 0.256 * i:.3f}", "clipped_samples": "0",
             **{c: f"{v:.6f}" for c, v in zip(FEATURE_COLUMNS, row)}}
            for i, row in enumerate(values)]


TRAIN = (rows("healthy", "train", "healthy", 1.0, seed=1)
         + rows("faulty-train", "train", "faulty", 3.0, seed=2))


class SeparationTest(unittest.TestCase):
    def test_test_data_cannot_change_a_threshold_or_a_model(self):
        # The same probe flight must get the same result whatever else is being tested.
        probe = rows("probe", "test", "faulty", 2.0, seed=7)
        mild = run(TRAIN + probe + rows("t", "test", "faulty", 3.0, seed=3))
        wild = run(TRAIN + probe + rows("t", "test", "faulty", 900.0, seed=4))
        for key in mild:
            self.assertEqual(mild[key]["settings"], wild[key]["settings"], key)
            self.assertEqual(mild[key]["flights"]["probe"], wild[key]["flights"]["probe"], key)

    def test_every_fit_is_given_training_rows_only(self):
        seen = []

        def spy(train, columns, seed=0):
            seen.extend(row["split"] for row in train)
            return fit_rms(train, columns)

        with mock.patch.dict(DETECTORS, {name: spy for name in DETECTORS}):
            run(TRAIN + rows("t", "test", "faulty", 3.0))
        self.assertEqual(set(seen), {"train"})
        self.assertEqual(len(seen), len(TRAIN) * len(DETECTORS) * len(FEATURE_SETS))

    def test_healthy_only_detectors_ignore_faulty_training_windows(self):
        for fit in (fit_rms, fit_isolation_forest):
            with_faulty = fit(TRAIN, FEATURE_COLUMNS)[1]
            without = fit([r for r in TRAIN if r["label"] == "healthy"], FEATURE_COLUMNS)[1]
            self.assertEqual(with_faulty, without)

    def test_flight_on_both_sides_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "both sides"):
            run(TRAIN + rows("healthy", "test", "faulty", 3.0))

    def test_healthy_test_data_is_not_silently_scored(self):
        with self.assertRaisesRegex(ValueError, "false alarm"):
            run(TRAIN + rows("h2", "test", "healthy", 1.0))

    def test_predictors_are_features_only(self):
        for columns in FEATURE_SETS.values():
            self.assertLessEqual(set(columns), set(FEATURE_COLUMNS))
        self.assertEqual(len(FEATURE_SETS["without sensor A"]), 12)
        self.assertFalse(any(c.startswith("a_") for c in FEATURE_SETS["without sensor A"]))

    def test_metadata_does_not_reach_a_model(self):
        probe = rows("t", "test", "faulty", 2.0, seed=6)
        changed = [{**r, "flight_id": "x", "label": "healthy", "clipped_samples": "99"}
                   for r in probe]
        for name, fit in DETECTORS.items():
            flag, _ = fit(TRAIN, FEATURE_COLUMNS)
            self.assertEqual(list(flag(probe)), list(flag(changed)), name)


class ReportTest(unittest.TestCase):
    def test_report_is_repeatable_and_marks_what_cannot_be_measured(self):
        data = TRAIN + rows("t", "test", "faulty", 3.0, seed=3)

        def build():
            return report([run(data, seed) for seed in SEEDS], later_healthy_check(data),
                          data, "abc")

        text = build()
        self.assertEqual(text, build())
        self.assertIn("**0 healthy test flights**", text)
        summary = [line for line in text.splitlines()
                   if line.startswith(("| RMS", "| Random", "| Isolation", "| *Always"))][:7]
        for line in summary:
            self.assertTrue(line.endswith("| N/A | N/A |"), line)
        self.assertIn("100.0% (300/300)", summary[-1])

    def test_later_half_check_uses_training_rows_only(self):
        probe = rows("t", "test", "faulty", 900.0, seed=4)
        self.assertEqual(later_healthy_check(TRAIN), later_healthy_check(TRAIN + probe))
        self.assertEqual({total for _, total in later_healthy_check(TRAIN).values()}, {149})


class MetricTest(unittest.TestCase):
    def test_first_flag_is_timed_to_the_end_of_its_window(self):
        result = flight_result([False, True, True],
                               [SKIP_SECONDS, SKIP_SECONDS + 0.256, SKIP_SECONDS + 0.512])
        self.assertEqual((result["flagged"], result["windows"]), (2, 3))
        self.assertAlmostEqual(result["first_flag_s"], 0.256 + WINDOW_SAMPLES / SAMPLE_RATE_HZ)

    def test_never_flagged_has_no_time(self):
        self.assertIsNone(flight_result([False], ["10.000"])["first_flag_s"])

    def test_rate_shows_the_denominator_and_handles_zero(self):
        self.assertEqual(rate(1, 4), "25.0% (1/4)")
        self.assertEqual(rate(0, 4), "0.0% (0/4)")
        self.assertEqual(rate(0, 0), "N/A (0 windows)")


if __name__ == "__main__":
    unittest.main()
