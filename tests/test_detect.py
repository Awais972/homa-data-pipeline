"""Tests for the RMS baseline detector."""
import math
import unittest

from homa.detect import THRESHOLD_MPS2, is_flagged, window_rms
from homa.make_fixture import FIXTURE_PATH, HIGH_VIBRATION_PATH, high_vibration_csv
from homa.vibration_input import load_recording


def recording(x, y, z):
    return {"ax_mps2": x, "ay_mps2": y, "az_mps2": z}


class WindowRmsTest(unittest.TestCase):
    def test_gravity_and_offsets_do_not_count(self):
        still = recording([0.3] * 256, [-5.0] * 256, [9.81] * 256)
        self.assertEqual(window_rms(still), [0.0])

    def test_axes_combine_as_root_sum_of_squares(self):
        # +a, -a, +a, ... has an RMS of a, so the answer is sqrt(1 + 4 + 4) = 3.
        x, y, z = ([a, -a] * 128 for a in (1.0, 2.0, 2.0))
        self.assertTrue(math.isclose(window_rms(recording(x, y, z))[0], 3.0))

    def test_only_complete_windows_are_scored(self):
        for samples, windows in ((255, 0), (256, 1), (383, 1), (384, 2)):
            flat = [0.0] * samples
            self.assertEqual(len(window_rms(recording(flat, flat, flat))), windows, samples)

    def test_skip_drops_the_start(self):
        # One loud second, then one quiet second.
        x = [5.0, -5.0] * 250 + [0.0] * 500
        flat = [0.0] * 1000
        self.assertEqual(max(window_rms(recording(x, flat, flat), skip_seconds=1)), 0.0)

    def test_threshold_itself_is_not_flagged(self):
        self.assertFalse(is_flagged(THRESHOLD_MPS2))
        self.assertTrue(is_flagged(THRESHOLD_MPS2 + 0.001))


class SyntheticRecordingsTest(unittest.TestCase):
    def test_saved_high_vibration_file_matches_the_generator(self):
        self.assertEqual(HIGH_VIBRATION_PATH.read_bytes(), high_vibration_csv().encode("utf-8"))

    def test_healthy_passes_and_high_vibration_is_flagged(self):
        healthy = window_rms(load_recording(FIXTURE_PATH))
        high = window_rms(load_recording(HIGH_VIBRATION_PATH))
        self.assertEqual(len(healthy), 14)
        self.assertEqual(len(high), 14)
        self.assertFalse(any(map(is_flagged, healthy)))
        self.assertTrue(all(map(is_flagged, high)))


if __name__ == "__main__":
    unittest.main()
