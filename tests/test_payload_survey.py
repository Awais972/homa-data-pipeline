"""Tests for the energy-to-area model, using numbers a person can check with a calculator."""
import unittest
from dataclasses import replace

from homa.payload_survey import Scenario, break_even_footprint, compare, net_area_m2, survey

# 400 W at 10 m/s: a 400 m line takes 40 s and 16,000 J = 4.4444 Wh.
LIGHT = {"cruise_power_w": 400.0, "cruise_speed_mps": 10.0, "slow_power_w": 400.0, "climb_wh": 1.0, "descent_wh": 1.0}
HEAVY = dict(LIGHT, cruise_power_w=500.0, climb_wh=1.2, descent_wh=1.2)
SIMPLE = Scenario(battery_wh=100.0, reserve=0.2, transit_m=0.0, line_length_m=400.0, footprint_m=50.0,
                  side_overlap=0.5, turn_s=0.0)


class HandCheckedCase(unittest.TestCase):
    def test_every_step(self):
        r = survey(LIGHT, SIMPLE)
        self.assertAlmostEqual(r["usable_wh"], 80.0)             # 100 Wh x (1 - 0.2)
        self.assertAlmostEqual(r["reserve_wh"], 20.0)
        self.assertAlmostEqual(r["left_for_survey_wh"], 78.0)    # 80 - 1 climb - 1 descent
        self.assertAlmostEqual(r["line_wh"], 16000 / 3600)       # 4.4444 Wh
        self.assertAlmostEqual(r["exact_lines"], 78 / (16000 / 3600))   # 17.55 lines, no turn cost
        self.assertEqual(r["lines"], 17)
        # 400 m x (50 m + 16 x 25 m) = 400 x 450 = 180,000 m^2 = 18 ha
        self.assertAlmostEqual(r["area_whole_lines_m2"], 180000.0)
        # 17.55 lines: 400 x (50 + 16.55 x 25) = 400 x 463.8 = 185,520 m^2
        self.assertAlmostEqual(r["area_planning_m2"], 400 * (50 + (78 / (16000 / 3600) - 1) * 25))

    def test_turns_are_between_lines_only(self):
        # 10 s turns at 400 W = 1.1111 Wh; N lines cost N x 4.4444 + (N - 1) x 1.1111 Wh
        r = survey(LIGHT, replace(SIMPLE, turn_s=10.0))
        self.assertEqual(r["lines"], 14)          # (78 + 1.1111) / (4.4444 + 1.1111) = 14.24
        self.assertAlmostEqual(r["survey_wh"], 14 * 16000 / 3600 + 13 * 4000 / 3600)

    def test_transit_is_charged_at_cruise_power(self):
        r = survey(LIGHT, replace(SIMPLE, transit_m=800.0))
        self.assertAlmostEqual(r["transit_wh"], 2 * 16000 / 3600)         # 800 m = two line-lengths of energy
        self.assertAlmostEqual(r["left_for_survey_wh"], 78 - 2 * 16000 / 3600)


class EnergyLedger(unittest.TestCase):
    def test_reserve_is_counted_once_and_everything_adds_up(self):
        for reserve in (0.0, 0.1, 0.2, 0.4):
            scenario = replace(Scenario(), reserve=reserve)
            r = survey(LIGHT, scenario)
            spent = r["reserve_wh"] + r["climb_wh"] + r["transit_wh"] + r["descent_wh"] + r["survey_wh"] + r["unspent_wh"]
            self.assertAlmostEqual(spent, scenario.battery_wh, msg=f"reserve {reserve}")
            self.assertAlmostEqual(r["reserve_wh"], reserve * scenario.battery_wh)

    def test_never_spends_into_the_reserve(self):
        for scenario in (Scenario(), replace(Scenario(), reserve=0.35, turn_s=30.0), replace(Scenario(), line_length_m=800.0)):
            r = survey(HEAVY, scenario)
            self.assertLessEqual(r["climb_wh"] + r["transit_wh"] + r["descent_wh"] + r["survey_wh"], r["usable_wh"] + 1e-9)


class EdgeCases(unittest.TestCase):
    def test_full_reserve_leaves_nothing(self):
        r = survey(LIGHT, replace(SIMPLE, reserve=1.0))
        self.assertEqual((r["lines"], r["area_whole_lines_m2"], r["area_planning_m2"]), (0, 0.0, 0.0))

    def test_empty_battery(self):
        r = survey(LIGHT, replace(SIMPLE, battery_wh=0.0))
        self.assertEqual(r["lines"], 0)
        self.assertEqual(r["unspent_wh"], 0.0)

    def test_fixed_costs_larger_than_usable_energy(self):
        r = survey(LIGHT, replace(SIMPLE, battery_wh=2.0))      # 1.6 Wh usable, 2 Wh of climb and descent
        self.assertEqual(r["area_planning_m2"], 0.0)
        self.assertLess(r["left_for_survey_wh"], 0)

    def test_no_area_when_nothing_is_left_even_with_turn_time(self):
        turns = replace(SIMPLE, turn_s=10.0)
        zero = survey(LIGHT, replace(turns, battery_wh=2.0 / 0.8))          # usable energy exactly covers climb and descent
        self.assertAlmostEqual(zero["left_for_survey_wh"], 0.0)
        self.assertEqual((zero["exact_lines"], zero["area_planning_m2"], zero["area_whole_lines_m2"]), (0.0, 0.0, 0.0))
        below = survey(LIGHT, replace(turns, battery_wh=1.5 / 0.8))         # not even enough to climb and descend
        self.assertEqual((below["exact_lines"], below["area_planning_m2"]), (0.0, 0.0))

    def test_part_line_with_turn_time_is_in_proportion_to_the_energy(self):
        line = 16000 / 3600
        r = survey(LIGHT, replace(SIMPLE, turn_s=10.0, battery_wh=(2 + line / 2) / 0.8))   # half a line, no turn before the first line
        self.assertAlmostEqual(r["exact_lines"], 0.5)
        self.assertAlmostEqual(r["area_planning_m2"], 0.5 * 400 * 50)

    def test_planning_area_grows_smoothly_through_the_first_line(self):
        areas = [survey(LIGHT, replace(SIMPLE, turn_s=10.0, battery_wh=(2 + x) / 0.8))["area_planning_m2"] for x in (0.0, 1.0, 2.0, 4.0, 4.4444, 5.0, 8.0)]
        self.assertEqual(areas, sorted(areas))

    def test_exactly_one_line_fits(self):
        line = 16000 / 3600
        r = survey(LIGHT, replace(SIMPLE, battery_wh=(2 + line) / 0.8))
        self.assertEqual(r["lines"], 1)
        self.assertAlmostEqual(r["area_whole_lines_m2"], 400 * 50)   # one line: line length x footprint

    def test_part_line_before_the_first_whole_line(self):
        r = survey(LIGHT, replace(SIMPLE, battery_wh=(2 + 16000 / 3600 / 2) / 0.8))   # half a line of energy
        self.assertEqual(r["lines"], 0)
        self.assertAlmostEqual(r["area_planning_m2"], 0.5 * 400 * 50)

    def test_area_counts_overlap_once(self):
        scenario = SIMPLE
        self.assertAlmostEqual(net_area_m2(1, scenario), 400 * 50)
        self.assertAlmostEqual(net_area_m2(2, scenario), 400 * (50 + 25))   # second line adds only 25 m of new width
        self.assertEqual(net_area_m2(0, scenario), 0.0)
        # With no overlap the second line adds a full footprint
        self.assertAlmostEqual(net_area_m2(2, replace(scenario, side_overlap=0.0)), 400 * 100)

    def test_planning_equals_whole_lines_when_the_fit_is_exact(self):
        line = 16000 / 3600
        r = survey(LIGHT, replace(SIMPLE, battery_wh=(2 + 5 * line) / 0.8))
        self.assertEqual(r["lines"], 5)
        self.assertAlmostEqual(r["area_planning_m2"], r["area_whole_lines_m2"])


class Comparison(unittest.TestCase):
    def test_heavier_is_never_larger_and_loss_is_against_the_lightest(self):
        results = compare({0: LIGHT, 250: dict(LIGHT, cruise_power_w=450.0), 500: HEAVY}, SIMPLE)
        self.assertEqual(results[0]["loss_planning_percent"], 0.0)
        self.assertGreater(results[0]["area_planning_m2"], results[250]["area_planning_m2"])
        self.assertGreater(results[250]["area_planning_m2"], results[500]["area_planning_m2"])
        self.assertAlmostEqual(results[500]["loss_planning_percent"],
                               100 * (1 - results[500]["area_planning_m2"] / results[0]["area_planning_m2"]))

    def test_area_grows_when_the_reserve_shrinks(self):
        areas = [survey(LIGHT, replace(Scenario(), reserve=r))["area_planning_m2"] for r in (0.4, 0.3, 0.2, 0.1, 0.0)]
        self.assertEqual(areas, sorted(areas))

    def test_break_even_footprint_matches_the_light_area(self):
        both = {0: LIGHT, 500: HEAVY}
        wide = break_even_footprint(both, 500, SIMPLE)
        self.assertGreater(wide, SIMPLE.footprint_m)
        target = survey(LIGHT, SIMPLE)["area_planning_m2"]
        self.assertAlmostEqual(survey(HEAVY, replace(SIMPLE, footprint_m=wide))["area_planning_m2"], target, delta=1.0)

    def test_break_even_is_none_when_nothing_can_match(self):
        # The heavy aircraft spends all 3 Wh climbing, so no footprint gives it any area.
        scenario = replace(SIMPLE, battery_wh=3.0, reserve=0.0)
        self.assertIsNone(break_even_footprint({0: LIGHT, 500: dict(HEAVY, climb_wh=5.0)}, 500, scenario))


if __name__ == "__main__":
    unittest.main()
