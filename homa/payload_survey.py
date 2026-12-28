"""From measured battery power to a survey area (a planning estimate, not a measurement).

The question: with the same battery and the same reserve, how much area is left to survey
when the aircraft carries a heavier camera?

Method, in the order the energy is spent. Everything below the battery line is in watt-hours.

    battery                              E_batt        (a scenario number, see below)
    - reserve held back, never spent     reserve x E_batt
    = usable energy
    - climb to survey height             measured, from the flights at that height
    - fly out to the area and back       transit distance / speed x cruise power
    - descent and landing                measured, from the flights at that height
    = energy left for surveying
    lines flown one after another:       each line   = cruise power x line length / speed
                                         each turn   = slow-phase power x turn time (between lines only)

The survey is a lawnmower pattern of N parallel lines, each `line_length` long, spaced
`footprint x (1 - side_overlap)` apart. Net unique area counts the overlap strip once:

    area = line_length x (footprint + (N - 1) x spacing)

Two areas are reported, because the energy left rarely pays for a whole number of lines:
    area_planning_m2     counts the part-flown last line in proportion (smooth; the planning estimate)
    area_whole_lines_m2  counts only completed lines (the lower bound; steps from line to line)

What the power numbers are: the Matrice 100 measurements in homa.payload_study. They were taken
with 0, 250 and 500 g hung under the aircraft; here those masses stand in for a camera of that extra
mass, with the view (footprint, height, speed) held the same. They apply only to that aircraft.
"""
from dataclasses import dataclass, replace

# Illustrative scenario. None of these is a rule for real operations.
BATTERY_WH = 129.96        # nominal DJI TB48D, 5700 mAh x 22.8 V; the authors' energy paper (arXiv 2111.11463) uses 130 Wh
RESERVE = 0.20
TRANSIT_M = 400.0          # out and back, in total
LINE_LENGTH_M = 400.0
FOOTPRINT_M = 60.0         # ground width one pass sees (about 63 degrees across-track at 50 m)
SIDE_OVERLAP = 0.30
TURN_S = 10.0              # time to stop, turn and set off along the next line
SPEED_MPS = 8
SURVEY_ALTITUDE_M = 50


@dataclass(frozen=True)
class Scenario:
    battery_wh: float = BATTERY_WH
    reserve: float = RESERVE
    transit_m: float = TRANSIT_M
    line_length_m: float = LINE_LENGTH_M
    footprint_m: float = FOOTPRINT_M
    side_overlap: float = SIDE_OVERLAP
    turn_s: float = TURN_S

    def spacing_m(self):
        return self.footprint_m * (1 - self.side_overlap)


def line_energy_wh(inputs, scenario):
    return inputs["cruise_power_w"] * scenario.line_length_m / inputs["cruise_speed_mps"] / 3600


def turn_energy_wh(inputs, scenario):
    return inputs["slow_power_w"] * scenario.turn_s / 3600


def transit_energy_wh(inputs, scenario):
    return inputs["cruise_power_w"] * scenario.transit_m / inputs["cruise_speed_mps"] / 3600


def net_area_m2(lines, scenario):
    """Net unique area of `lines` parallel lines (overlap counted once). Zero lines: zero area."""
    if lines <= 0:
        return 0.0
    return scenario.line_length_m * (scenario.footprint_m + (lines - 1) * scenario.spacing_m())


def partial_area_m2(exact_lines, scenario):
    """Upper bound: area if the last, part-flown line were counted in proportion."""
    if exact_lines >= 1:
        return scenario.line_length_m * (scenario.footprint_m + (exact_lines - 1) * scenario.spacing_m())
    return exact_lines * scenario.line_length_m * scenario.footprint_m


def survey(inputs, scenario=Scenario()):
    """The energy ledger and the area for one payload. `inputs` is one payload's measured numbers."""
    usable = scenario.battery_wh * (1 - scenario.reserve)
    fixed = inputs["climb_wh"] + inputs["descent_wh"] + transit_energy_wh(inputs, scenario)
    left = usable - fixed
    line, turn = line_energy_wh(inputs, scenario), turn_energy_wh(inputs, scenario)
    # N lines cost N x line + (N - 1) x turn, so N <= (left + turn) / (line + turn) once at least one
    # line fits. Before that, the energy only buys part of the first line (no turn comes before it).
    if left <= 0:
        exact_lines = 0.0
    elif left < line:
        exact_lines = left / line
    else:
        exact_lines = (left + turn) / (line + turn)
    lines = int(exact_lines + 1e-9)            # tolerance so an exact fit is not lost to rounding
    spent_on_survey = lines * line + max(lines - 1, 0) * turn
    return {"usable_wh": usable, "reserve_wh": scenario.battery_wh - usable,
            "climb_wh": inputs["climb_wh"], "transit_wh": transit_energy_wh(inputs, scenario),
            "descent_wh": inputs["descent_wh"], "left_for_survey_wh": left,
            "line_wh": line, "turn_wh": turn, "lines": lines, "exact_lines": exact_lines,
            "survey_wh": spent_on_survey, "unspent_wh": left - spent_on_survey if left > 0 else 0.0,
            "survey_s": lines * scenario.line_length_m / inputs["cruise_speed_mps"] + max(lines - 1, 0) * scenario.turn_s,
            "area_whole_lines_m2": net_area_m2(lines, scenario),
            "area_planning_m2": partial_area_m2(exact_lines, scenario)}


def compare(inputs_by_payload, scenario=Scenario()):
    """Both areas for each payload, and each one's loss against the lightest payload, in per cent."""
    results = {g: survey(inputs, scenario) for g, inputs in inputs_by_payload.items()}
    light = results[min(results)]
    for r in results.values():
        for key in ("planning", "whole_lines"):
            base = light[f"area_{key}_m2"]
            r[f"loss_{key}_percent"] = 100 * (1 - r[f"area_{key}_m2"] / base) if base > 0 else float("nan")
    return results


def break_even_footprint(inputs_by_payload, payload, scenario=Scenario()):
    """Footprint (m) that gives a payload the same planning area as the lightest payload at the scenario footprint.

    Spacing is kept at the same fraction of the footprint. Returns None if no footprint up to
    ten times the scenario's can match it (for example, when the energy left is zero).
    """
    target = survey(inputs_by_payload[min(inputs_by_payload)], scenario)["area_planning_m2"]
    low, high = scenario.footprint_m, scenario.footprint_m * 10
    if survey(inputs_by_payload[payload], replace(scenario, footprint_m=high))["area_planning_m2"] < target:
        return None
    for _ in range(60):
        mid = (low + high) / 2
        if survey(inputs_by_payload[payload], replace(scenario, footprint_m=mid))["area_planning_m2"] >= target:
            high = mid
        else:
            low = mid
    return high
