"""Tests for the flight-level power extraction, using a made-up flight whose answers are known."""
import unittest

import numpy as np

from homa import payload_study as study

PARAMS = {"flight": 1, "speed_mps": 8.0, "payload_g": 250.0, "altitude_m": 50.0, "date": "2019-01-01",
          "local_time": "10:00", "route": "R1"}


def made_up_flight(gap=None, bad_volts_at=None):
    """0.1 s steps. Idle 10 s, climb 20 s at 600 W, 40 s moving at 8 m/s and 480 W, 20 s stopped at 528 W,
    descent 20 s at 240 W, idle 10 s."""
    t = np.arange(0, 120, 0.1)
    volts = np.full_like(t, 24.0)
    amps = np.full_like(t, 0.1)
    height = np.zeros_like(t)
    speed = np.zeros_like(t)
    climb = (t >= 10) & (t < 30)
    moving = (t >= 30) & (t < 70)
    stopped = (t >= 70) & (t < 90)
    descent = (t >= 90) & (t < 110)
    amps[climb], amps[moving], amps[stopped], amps[descent] = 25.0, 20.0, 22.0, 10.0
    height[climb] = (t[climb] - 10) * 2.5
    height[moving | stopped] = 50.0
    height[descent] = 50.0 - (t[descent] - 90) * 2.5
    speed[moving] = 8.0
    keep = np.ones_like(t, dtype=bool)
    if gap:
        keep &= ~((t >= gap[0]) & (t < gap[1]))
    if bad_volts_at is not None:
        volts[int(bad_volts_at * 10)] = 0.0
    samples = {"time": t, "battery_voltage": volts, "battery_current": amps, "position_z": height,
               "velocity_x": speed, "velocity_y": np.zeros_like(t), "wind_speed": np.full_like(t, 3.0)}
    return {k: v[keep] for k, v in samples.items()}


class OneFlight(unittest.TestCase):
    def test_power_of_each_phase(self):
        row = study.summarise_flight(PARAMS, made_up_flight())
        self.assertIsNone(row["exclusion"])
        self.assertAlmostEqual(row["p_cruise_w"], 24 * 20, delta=1.0)       # 480 W while moving
        self.assertAlmostEqual(row["moving_s"], 40.0, delta=0.5)
        self.assertAlmostEqual(row["v_cruise_mps"], 8.0, delta=0.05)
        self.assertGreater(row["p_slow_w"], 480)                              # stopped phase at about 528 W
        # Descent starts when the height falls below 85% (3 s into the 20 s descent): 17 s at 240 W, then 10 s idle at 2.4 W
        self.assertAlmostEqual(row["descent_wh"], (240 * 17 + 2.4 * 10) / 3600, delta=0.02)

    def test_climb_energy_is_from_motors_on_to_85_percent_height(self):
        row = study.summarise_flight(PARAMS, made_up_flight())
        reach = 0.85 * 50 / 2.5                    # 17 s after the climb starts
        self.assertAlmostEqual(row["climb_s"], reach, delta=0.3)
        self.assertAlmostEqual(row["climb_wh"], 600 * reach / 3600, delta=0.03)

    def test_a_gap_is_not_filled_in(self):
        whole = study.summarise_flight(PARAMS, made_up_flight())
        gappy = study.summarise_flight(PARAMS, made_up_flight(gap=(40, 42)))
        self.assertEqual(gappy["gaps"], 1)
        self.assertAlmostEqual(gappy["p_cruise_w"], whole["p_cruise_w"], delta=1.0)    # power unchanged
        self.assertLess(gappy["moving_s"], whole["moving_s"] - 1.5)                    # the 2 s are not counted

    def test_an_impossible_voltage_is_treated_as_missing(self):
        row = study.summarise_flight(PARAMS, made_up_flight(bad_volts_at=50.0))
        self.assertEqual(row["bad_samples"], 1)
        self.assertAlmostEqual(row["p_cruise_w"], 480, delta=1.0)

    def test_other_routes_and_short_flights_are_excluded_with_a_reason(self):
        self.assertIn("standard route", study.summarise_flight(dict(PARAMS, route="R5"), made_up_flight())["exclusion"])
        self.assertIn("never reached", study.summarise_flight(dict(PARAMS, altitude_m=100.0), made_up_flight())["exclusion"])
        slow = made_up_flight()
        slow["velocity_x"] = slow["velocity_x"] * 0.1
        self.assertIn("moving time", study.summarise_flight(PARAMS, slow)["exclusion"])


class Comparisons(unittest.TestCase):
    @staticmethod
    def flights():
        rows = []
        for day, offset in (("d1", 0.0), ("d2", 10.0), ("d3", -10.0), ("d4", 5.0)):
            for speed in (4, 8):
                for alt in (25, 50):
                    for payload in (0, 250, 500):
                        rows.append({"date": day, "speed_mps": speed, "altitude_m": alt, "payload_g": payload,
                                     "p_cruise_w": 400 + payload / 5 + speed + offset})
        return rows

    def test_payload_means_and_increase(self):
        means = study.payload_means(self.flights())
        self.assertAlmostEqual(means[250] - means[0], 50.0)     # +250 g adds 50 W in this made-up data
        self.assertAlmostEqual(means[500] - means[0], 100.0)

    def test_cells_missing_a_payload_are_dropped_not_averaged_in(self):
        rows = [r for r in self.flights() if not (r["speed_mps"] == 4 and r["altitude_m"] == 25 and r["payload_g"] == 500)]
        self.assertEqual(len(study.balanced_cells(rows)), 3)
        self.assertAlmostEqual(study.payload_means(rows)[500] - study.payload_means(rows)[0], 100.0)

    def test_bootstrap_is_repeatable_and_resamples_days(self):
        rows = self.flights()
        a, _ = study.bootstrap_by_date(rows, lambda s: study.payload_means(s)[0], repeats=200)
        b, _ = study.bootstrap_by_date(rows, lambda s: study.payload_means(s)[0], repeats=200)
        self.assertEqual(a, b)
        self.assertLess(a[0], a[2])                                    # days differ by up to 20 W, so the interval is not a point

    def test_holding_out_a_day_gives_a_bigger_error_than_fitting_to_it(self):
        out = study.date_holdout(self.flights())
        self.assertLess(out["payload only"]["rmse_w"], out["training mean"]["rmse_w"])
        self.assertEqual(out["payload only"]["days"], 4)

    def test_reconciliation_counts_add_up(self):
        table = [dict(PARAMS, route="R1", exclusion=None, bad_samples=0, gaps=1),
                 dict(PARAMS, route="R1", exclusion="under 15 s of valid moving time", bad_samples=0, gaps=0),
                 dict(PARAMS, route="H", exclusion="not the standard route (R1)", bad_samples=0, gaps=0)]
        counts = study.reconcile(table)
        self.assertEqual((counts["standard_route_r1"], counts["used"], counts["flights_with_a_gap_over_0p5_s"]), (2, 1, 1))
        self.assertEqual(sum(counts["excluded_by_reason"].values()), 2)


if __name__ == "__main__":
    unittest.main()
