"""Tests for the flight inventory, the split and the leakage check."""
import unittest

from homa.padre_flights import (RANGE_FLIGHTS, RAW_ONLY_FLIGHTS, check_no_leakage,
                                class_counts, exploratory_split, flight_id, range_name,
                                validation_gate_open)


class FlightIdTest(unittest.TestCase):
    def test_every_version_and_sensor_is_the_same_flight(self):
        for name in ("Bebop2_16g_1kdps_range_0100", "Bebop2_16g_1kdps_raw_0100.csv",
                     "Bebop2_16g_1kdps_normalized_0100.csv",
                     "Bebop2_16g_1kdps_range_0100_sensor_B.csv",
                     "Bebop2_16g_FFT_ACCEL_128_Hann_16_36_0100"):
            self.assertEqual(flight_id(name), "Bebop2_0100", name)

    def test_other_platforms_and_bad_codes_are_rejected(self):
        for name in ("Solo_IMU_16g_2kdps_16bit_0000", "Bebop2_16g_1kdps_range_9000"):
            with self.assertRaises(ValueError):
                flight_id(name)


class SplitTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(RANGE_FLIGHTS), 20)
        self.assertEqual(len(set(RANGE_FLIGHTS.values())), 20)  # no file listed twice
        self.assertEqual(len(set(RANGE_FLIGHTS) | set(RAW_ONLY_FLIGHTS)), 28)

    def test_split_is_fixed_and_counted(self):
        split = exploratory_split()
        self.assertEqual(split, exploratory_split())
        self.assertEqual(set(split), set(RANGE_FLIGHTS))
        # Typed out so that a change to the split cannot go unnoticed.
        self.assertEqual(sorted(code for code, side in split.items() if side == "test"),
                         ["0010", "0020", "0022", "0200", "1000", "1002", "1100", "1102", "1120"])
        self.assertEqual(class_counts(split), {"train": {"healthy": 1, "faulty": 10},
                                               "test": {"healthy": 0, "faulty": 9}})
        check_no_leakage((range_name(code), side) for code, side in split.items())

    def test_one_flight_on_both_sides_is_caught(self):
        with self.assertRaisesRegex(ValueError, "Bebop2_0000"):
            check_no_leakage([("Bebop2_16g_1kdps_range_0000_sensor_A", "train"),
                              ("Bebop2_16g_1kdps_raw_0000", "test")])

    def test_validation_gate_is_open_with_one_healthy_flight(self):
        self.assertTrue(validation_gate_open(exploratory_split()))


if __name__ == "__main__":
    unittest.main()
