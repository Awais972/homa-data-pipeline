"""Build every number in the payload study, in one place.

    py -m homa.payload_report                 # results/payload_study/summary.json and the printed tables

Labels used throughout: MEASURED (from the flight data), CALCULATED (arithmetic on measured numbers),
ASSUMED (a scenario choice with no measurement behind it).
"""
import argparse
import itertools
import json
import warnings
from dataclasses import replace
from pathlib import Path

from homa import payload_data, payload_study, payload_survey
from homa.payload_survey import Scenario

SPEED_SCENARIOS_MPS = (6, 8, 10)

SENSITIVITY = {
    "reserve": (0.10, 0.20, 0.30, 0.40),
    "footprint_m": (40.0, 60.0, 80.0),
    "side_overlap": (0.10, 0.30, 0.50, 0.60),
    "transit_m": (0.0, 400.0, 1000.0, 2000.0),
    "battery_wh": (99.9, 129.96),
    "line_length_m": (200.0, 400.0, 800.0),
    "turn_s": (5.0, 10.0, 20.0),
}


def _areas(inputs, scenario):
    result = payload_survey.compare(inputs, scenario)
    return {g: result[g]["area_planning_m2"] for g in result}


def sensitivity(inputs):
    """Vary one scenario number at a time; list area (ha) and loss (%) for each payload."""
    rows = []
    for name, values in SENSITIVITY.items():
        for value in values:
            result = payload_survey.compare(inputs, replace(Scenario(), **{name: value}))
            rows.append({"parameter": name, "value": value,
                         "area_ha": {g: r["area_planning_m2"] / 1e4 for g, r in result.items()},
                         "loss_percent": {g: r["loss_planning_percent"] for g, r in result.items()},
                         "whole_lines_loss_percent": {g: r["loss_whole_lines_percent"] for g, r in result.items()}})
    return rows


def ordering_check(inputs_by_speed):
    """Across every combination of the scenario numbers and speeds: is 0 g > 250 g > 500 g always?

    This is a check that the code behaves, not evidence about aircraft: a heavier payload has higher
    cruise, turn, climb and descent energy, so the ordering is close to built in. Completed-lines-only
    can tie because it moves in whole-line steps.
    """
    combos = list(itertools.product(*SENSITIVITY.values()))
    out = {}
    for key in ("planning", "whole_lines"):
        strict = ties = inverted = 0
        for inputs in inputs_by_speed.values():
            for combo in combos:
                result = payload_survey.compare(inputs, replace(Scenario(), **dict(zip(SENSITIVITY, combo))))
                a = {g: result[g][f"area_{key}_m2"] for g in result}
                if a[0] > a[250] > a[500]:
                    strict += 1
                elif a[0] >= a[250] >= a[500]:
                    ties += 1
                else:
                    inverted += 1
        out[key] = {"cases": strict + ties + inverted, "strictly_ordered": strict, "ties": ties, "inverted": inverted}
    return out


def power_uncertainty(inputs, intervals):
    """Re-run with each payload's cruise power at the ends of its day-bootstrap 95% interval.

    'heavy high, light low' is the least favourable for the heavier payloads.
    """
    out = {}
    for label, lo_hi in (("light low, heavy high", (0, 2)), ("light high, heavy low", (2, 0)), ("all at the centre", (1, 1))):
        adjusted = {}
        for g, values in inputs.items():
            index = lo_hi[0] if g == 0 else lo_hi[1]
            power = intervals[g]["power_w"] if index == 1 else intervals[g]["interval_w"][index]
            adjusted[g] = dict(values, cruise_power_w=power)
        result = payload_survey.compare(adjusted)
        out[label] = {g: {"area_ha": r["area_planning_m2"] / 1e4, "loss_percent": r["loss_planning_percent"]} for g, r in result.items()}
    return out


def bootstrap_survey_loss(flights, speed, scenario, repeats=2000, seed=payload_study.SEED):
    """Resample whole test days and redo the entire calculation (power, climb, descent, area) each time.

    Returns the 2.5th, 50th and 97.5th percentile loss in planning area for 250 g and 500 g, and how many
    resamples could not be used (a resample can lose every flight of one payload at this speed).
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    days = sorted({r["date"] for r in flights})
    by_day = {d: [r for r in flights if r["date"] == d] for d in days}
    losses = {250: [], 500: []}
    skipped = 0
    for _ in range(repeats):
        sample = [r for k in rng.choice(len(days), size=len(days), replace=True) for r in by_day[days[k]]]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")       # a resample with no flight of one payload gives a mean of nothing; it is skipped below
                inputs = payload_study.survey_inputs(sample, speed, payload_survey.SURVEY_ALTITUDE_M)
                result = payload_survey.compare(inputs, scenario)
        except (ValueError, KeyError, ZeroDivisionError):
            skipped += 1
            continue
        if not all(np.isfinite(result[g]["loss_planning_percent"]) for g in (250, 500)):
            skipped += 1
            continue
        for g in losses:
            losses[g].append(result[g]["loss_planning_percent"])
    return {"loss_percent": {g: [float(x) for x in np.percentile(v, [2.5, 50, 97.5])] for g, v in losses.items()},
            "repeats": repeats, "skipped": skipped}


def build(folder=payload_data.DEFAULT_FOLDER):
    table = payload_study.build_table(folder)
    kept = payload_study.used(table)
    reconciliation = payload_study.reconcile(table)
    earlier = payload_study.payload_means(payload_study.used(payload_study.build_table(folder, moving_fraction=0.5)))
    cells = payload_study.balanced_cells(kept)
    speed = payload_survey.SPEED_MPS
    inputs_by_speed = {s: payload_study.survey_inputs(kept, s, payload_survey.SURVEY_ALTITUDE_M) for s in SPEED_SCENARIOS_MPS}
    inputs = inputs_by_speed[speed]
    intervals = payload_study.payload_summary(kept, {speed})
    scenario = Scenario()
    result = payload_survey.compare(inputs, scenario)
    by_speed = {s: {g: r["area_planning_m2"] / 1e4 for g, r in payload_survey.compare(i, scenario).items()} for s, i in inputs_by_speed.items()}
    break_even = {g: payload_survey.break_even_footprint(inputs, g, scenario) for g in payload_study.PAYLOADS_G if g}
    return {
        "source": {"paper_doi": payload_data.PAPER_DOI, "data_doi": payload_data.DATASET_DOI, "licence": payload_data.LICENCE,
                   "authors_stated": {"flights_total": 209, "route_flights": 195, "hover_and_idle": 14,
                                      "takeoff_mass_g": {"0": 3680, "250": 3930, "500": 4180}}},
        "reconciliation": reconciliation,
        "cells_with_all_three_payloads": len(cells),
        "cells_possible": len(payload_study.SPEEDS_MPS) * len(payload_study.ALTITUDES_M),
        "cruise_power_all_speeds": payload_study.payload_summary(kept),
        "cruise_power_8_mps": intervals,
        "earlier_scratch_definition_w": earlier,
        "holdout": payload_study.date_holdout(kept),
        "within_day_effect_percent": payload_study.within_day_effect(kept),
        "days_mixing_payloads": sum(len(d["payloads_g"]) > 1 for d in payload_study.day_mix(kept)),
        "step_250_to_500_w": intervals[500]["power_w"] - intervals[250]["power_w"],
        "step_0_to_250_w": intervals[250]["power_w"] - intervals[0]["power_w"],
        "survey_loss_day_bootstrap": bootstrap_survey_loss(kept, speed, scenario),
        "day_mix": payload_study.day_mix(kept),
        "scenario": {"battery_wh": scenario.battery_wh, "reserve": scenario.reserve, "transit_m": scenario.transit_m,
                     "line_length_m": scenario.line_length_m, "footprint_m": scenario.footprint_m,
                     "side_overlap": scenario.side_overlap, "turn_s": scenario.turn_s, "speed_mps": speed,
                     "survey_altitude_m": payload_survey.SURVEY_ALTITUDE_M},
        "inputs_by_speed": {str(s): {str(g): v for g, v in i.items()} for s, i in inputs_by_speed.items()},
        "result": {str(g): r for g, r in result.items()},
        "area_ha_by_speed": {str(s): {str(g): a for g, a in v.items()} for s, v in by_speed.items()},
        "break_even_footprint_m": {str(g): v for g, v in break_even.items()},
        "sensitivity": sensitivity(inputs),
        "power_uncertainty": power_uncertainty(inputs, intervals),
        "ordering_check": ordering_check(inputs_by_speed),
    }


def print_tables(summary):
    r = summary["reconciliation"]
    print(f"flights: {r['flights_in_parameters_csv']} listed, {r['standard_route_r1']} on the standard route, {r['used']} used "
          f"(excluded: {r['excluded_by_reason']}); cells with all three payloads: {summary['cells_with_all_three_payloads']} of {summary['cells_possible']}")
    print("\nMEASURED cruise power at 8 m/s commanded (day-bootstrap 95% interval)")
    for g, v in summary["cruise_power_8_mps"].items():
        print(f"  {g:>3} g  {v['power_w']:6.1f} W  [{v['interval_w'][0]:.0f}, {v['interval_w'][2]:.0f}]")
    print("\nCALCULATED survey area, example scenario:", summary["scenario"])
    print("  payload  lines  planning ha  loss    whole-line ha  loss    line Wh  fixed Wh  left Wh")
    for g, v in summary["result"].items():
        fixed = v["climb_wh"] + v["transit_wh"] + v["descent_wh"]
        print(f"  {g:>5} g {v['exact_lines']:6.2f} {v['area_planning_m2'] / 1e4:9.2f} {v['loss_planning_percent']:7.1f}% {v['area_whole_lines_m2'] / 1e4:11.2f} {v['loss_whole_lines_percent']:7.1f}%   {v['line_wh']:6.2f}   {fixed:6.2f}   {v['left_for_survey_wh']:6.2f}")
    print("\nordering check:", summary["ordering_check"])
    print("break-even footprint (m):", summary["break_even_footprint_m"])
    print("area (ha) by speed:", summary["area_ha_by_speed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args()
    folder = payload_data.ensure_dataset()
    summary = build(folder)
    payload_study.RESULTS.mkdir(parents=True, exist_ok=True)
    payload_study.write_flight_table(payload_study.build_table(folder), payload_study.RESULTS / "flight_table.csv")
    (payload_study.RESULTS / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print_tables(summary)


if __name__ == "__main__":
    main()
