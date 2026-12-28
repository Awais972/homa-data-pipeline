"""Smoke check for the PADRE import.

Run from the project folder, after  py -m homa.import_padre :
    py -m unittest discover tests -v

The recordings are not in Git, so their check is skipped if they have not been
imported. The conversion check always runs.
"""
from pathlib import Path
import tempfile
import unittest

from homa.import_padre import convert, imported_path, propeller_faults
from homa.vibration_input import load_recording

HEALTHY = "Bebop2_16g_1kdps_range_0000"
CHIPPED_B = "Bebop2_16g_1kdps_range_0100"


class ConversionTest(unittest.TestCase):
    def test_picks_sensor_b_and_converts_g(self):
        header = ",".join(f"{s}_{m}{axis}" for s in "ABCD" for m in "ag" for axis in "XYZ")
        # Every column holds a different value, so reading the wrong one fails.
        row = ",".join(str(n) for n in range(24))
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "source.csv", Path(folder) / "out.csv"
            source.write_text("\n".join([header] + [row] * 256) + "\n", encoding="utf-8")
            convert(source, output)
            rec = load_recording(output)
        self.assertEqual(rec["t_s"][:3], [0.0, 0.002, 0.004])
        # B_aX, B_aY, B_aZ are columns 6, 7, 8, and 1 g is 9.80665 m/s^2.
        for column, expected in (("ax_mps2", 58.840), ("ay_mps2", 68.647), ("az_mps2", 78.453)):
            self.assertAlmostEqual(rec[column][0], expected, delta=0.001)

    def test_labels(self):
        self.assertEqual(set(propeller_faults(HEALTHY).values()), {"no fault"})
        self.assertEqual(
            propeller_faults(CHIPPED_B),
            {"A": "no fault", "B": "chipped edge", "C": "no fault", "D": "no fault"})


class ImportedRecordingsTest(unittest.TestCase):
    def check(self, recording_id):
        path = imported_path(recording_id)
        if not path.exists():
            self.skipTest("run  py -m homa.import_padre  first")
        rec = load_recording(path)
        self.assertEqual(len(rec["t_s"]), 86016)  # the count PADRE documents
        # About +1 g on z confirms both the units and that z points up.
        self.assertAlmostEqual(sum(rec["az_mps2"]) / 86016, 9.8, delta=1.5)

    def test_healthy_flight(self):
        self.check(HEALTHY)

    def test_chipped_propeller_flight(self):
        self.check(CHIPPED_B)


if __name__ == "__main__":
    unittest.main()
