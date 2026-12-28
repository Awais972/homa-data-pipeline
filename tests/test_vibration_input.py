"""Smoke check for the input format and demo fixture.

Run from the project folder:  py -m unittest discover tests -v
"""
import math
from pathlib import Path
import tempfile
import unittest

from homa.make_fixture import FIXTURE_PATH, healthy_csv
from homa.vibration_input import load_recording


def strongest_hz(signal, sample_rate_hz):
    """Whole-number frequency below Nyquist with the most energy (a plain Fourier sum)."""
    mean = sum(signal) / len(signal)

    def strength(hz):
        w = 2 * math.pi * hz / sample_rate_hz
        return math.hypot(sum((v - mean) * math.cos(w * i) for i, v in enumerate(signal)),
                          sum((v - mean) * math.sin(w * i) for i, v in enumerate(signal)))

    return max(range(1, sample_rate_hz // 2), key=strength)


class FixtureTest(unittest.TestCase):
    def test_saved_fixture_matches_the_generator(self):
        self.assertEqual(FIXTURE_PATH.read_bytes(), healthy_csv().encode("utf-8"))

    def test_fixture_has_the_documented_signal(self):
        # Expected numbers are typed out so that a wrong constant in the code fails here.
        rec = load_recording(FIXTURE_PATH)
        self.assertEqual(len(rec["t_s"]), 2000)
        self.assertAlmostEqual(sum(rec["az_mps2"]) / 2000, 9.81, delta=0.05)
        self.assertEqual(strongest_hz(rec["ax_mps2"], 500), 100)
        self.assertEqual(strongest_hz(rec["ay_mps2"], 500), 100)
        self.assertEqual(strongest_hz(rec["az_mps2"], 500), 200)


class LoaderRejectsTest(unittest.TestCase):
    def assert_rejected(self, lines, message):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                load_recording(path)

    def setUp(self):
        self.lines = healthy_csv().splitlines()

    def test_wrong_units_in_header(self):
        self.assert_rejected(["t_s,ax_g,ay_g,az_g"] + self.lines[1:], "expected columns")

    def test_missing_value(self):
        self.lines[10] = "0.018,nan,0.0,9.81"
        self.assert_rejected(self.lines, "line 11 needs 4 finite numbers")

    def test_lost_sample(self):
        del self.lines[1000]
        self.assert_rejected(self.lines, "time step")

    def test_wrong_sample_rate(self):
        # 5% fast: every single step is within tolerance, but the average is not.
        rows = [f"{i / 525:.6f},0,0,9.81" for i in range(500)]
        self.assert_rejected(self.lines[:1] + rows, "average rate")

    def test_too_short(self):
        self.assert_rejected(self.lines[:256], "255 samples")


if __name__ == "__main__":
    unittest.main()
