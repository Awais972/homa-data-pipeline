"""Tests for the FFT features."""
import math
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy is not installed; see README.md, Run it") from None

from homa.detect import window_rms
from homa.features import (FEATURES, FEATURE_COLUMNS, WINDOWS_PER_FLIGHT, check_feature_rows,
                           flight_rows, window_features)
from homa.padre_flights import exploratory_split, label


def tone(hz, amplitude, axis=0):
    """256 samples at 500 Hz of a cosine on one axis, plus gravity on z."""
    window = np.zeros((256, 3))
    window[:, 2] = 9.81
    window[:, axis] += amplitude * np.cos(2 * np.pi * hz * np.arange(256) / 500)
    return window


class WindowFeaturesTest(unittest.TestCase):
    def test_tone_in_the_band(self):
        f = window_features(tone(125, 2.0))  # 125 Hz falls exactly on an FFT bin
        self.assertEqual(f["peak_hz"], 125.0)
        self.assertAlmostEqual(f["rms_mps2"], math.sqrt(2))
        self.assertAlmostEqual(f["band_power_50_250_m2ps4"], 2.0)  # amplitude^2 / 2
        self.assertAlmostEqual(f["crest_factor"], math.sqrt(2))

    def test_tone_below_the_band(self):
        f = window_features(tone(15.625, 2.0))
        self.assertEqual(f["peak_hz"], 15.625)
        self.assertAlmostEqual(f["band_power_50_250_m2ps4"], 0.0)

    def test_peak_comes_from_the_strongest_axis(self):
        window = tone(125, 1.0, axis=0) + tone(187.5, 3.0, axis=1)
        self.assertEqual(window_features(window)["peak_hz"], 187.5)

    def test_still_sensor_gives_zeros(self):
        self.assertEqual(window_features(tone(125, 0.0)), dict.fromkeys(FEATURES, 0.0))

    def test_rms_agrees_with_the_baseline_detector(self):
        window = np.random.default_rng(1).normal(size=(256, 3))
        recording = {name: window[:, i].tolist()
                     for i, name in enumerate(("ax_mps2", "ay_mps2", "az_mps2"))}
        self.assertAlmostEqual(window_features(window)["rms_mps2"], window_rms(recording)[0])

    def test_wrong_shape_or_missing_value_is_rejected(self):
        with self.assertRaises(ValueError):
            window_features(np.zeros((255, 3)))
        with self.assertRaises(ValueError):
            window_features(np.full((256, 3), np.nan))


class FlightRowsTest(unittest.TestCase):
    def test_start_is_skipped_and_sensors_share_a_row(self):
        accel = np.zeros((5000 + 384, 4, 3))
        accel[5000, 2, 1] = 16.0  # one clipped sample on sensor C
        rows = list(flight_rows(accel))
        self.assertEqual([start for start, _, _ in rows], [10.0, 10.256])
        self.assertEqual([clipped for _, clipped, _ in rows], [1, 0])
        self.assertEqual(list(rows[0][2]), FEATURE_COLUMNS)


class FeatureTableTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{"flight_id": f"Bebop2_{code}", "split": side, "label": label(code)}
                     for code, side in exploratory_split().items()
                     for _ in range(WINDOWS_PER_FLIGHT)]

    def test_complete_table_passes(self):
        self.assertEqual(WINDOWS_PER_FLIGHT, 631)
        check_feature_rows(self.rows)

    def test_one_window_moved_across_the_split_is_caught(self):
        self.rows[0]["split"] = "test" if self.rows[0]["split"] == "train" else "train"
        with self.assertRaisesRegex(ValueError, "both"):
            check_feature_rows(self.rows)

    def test_missing_windows_are_caught(self):
        with self.assertRaisesRegex(ValueError, "631 windows"):
            check_feature_rows(self.rows[:-1])


if __name__ == "__main__":
    unittest.main()
