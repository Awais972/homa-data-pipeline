"""Flight-level power and energy from the CMU DJI Matrice 100 data (measured results).

Each flight is one row: the unit of evidence is a flight, never a sample. A flight has about
1,200 rows at roughly 8 Hz, but those rows are one battery discharge on one day, so counting
them as independent would make the results look far more certain than they are.

Phases of a standard-route (R1) flight, found from the recorded height above the start:
    climb       first current above 5 A  ->  first time at 85% of the set altitude
    at altitude                              85% of the set altitude (leaves it on the way down)
      moving    ground speed >= 75% of the commanded speed  (the straight legs)
      slow      the rest of the time at altitude            (stops and turns at the corners)
    descent     last time at 85% of the set altitude  ->  end of file

Handling of bad data:
    * a sample with voltage outside 15-27 V, current below -0.5 A or a non-finite value is missing;
    * a time step longer than 0.5 s (the median is 0.12 s) is a gap, and no power is invented across it;
    * a phase's mean power uses only valid steps; its energy is that mean times the phase duration;
    * a flight is excluded if it never reached altitude, has under 15 s of valid moving time, or
      more than 20% of its time at altitude is gap.

    py -m homa.payload_study                 # print the flight-level results and write flight_table.csv
    py -m homa.payload_report                # every number in the study
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from homa import payload_data

MAX_STEP_S = 0.5
VOLTAGE_RANGE_V = (15.0, 27.0)       # six-cell pack: 19.8 V empty, 25.2 V full
MIN_CURRENT_A = -0.5
AT_ALTITUDE = 0.85
MOVING_FRACTION = 0.75
MIN_MOVING_S = 15.0
MAX_GAP_FRACTION = 0.20
MOTORS_ON_A = 5.0
PAYLOADS_G = (0, 250, 500)
SPEEDS_MPS = (4, 6, 8, 10, 12)
ALTITUDES_M = (25, 50, 75, 100)
BOOTSTRAP_REPEATS = 2000
SEED = 20261226

RESULTS = Path(__file__).resolve().parent.parent / "results" / "payload_study"


def _window(power, step, valid, mask):
    """(mean power W, valid seconds, total seconds) over the steps in `mask`."""
    total = step[mask].sum()
    ok = mask & valid
    seconds = step[ok].sum()
    return (float(np.sum(power[ok] * step[ok]) / seconds) if seconds > 0 else float("nan")), float(seconds), float(total)


def summarise_flight(params, samples, moving_fraction=MOVING_FRACTION):
    """One flight's row. `exclusion` says why a flight is not used, or None."""
    row = dict(params, exclusion=None)
    t = samples["time"]
    volts, amps = samples["battery_voltage"], samples["battery_current"]
    sample_ok = (np.isfinite(t) & np.isfinite(volts) & np.isfinite(amps) & (volts >= VOLTAGE_RANGE_V[0])
                 & (volts <= VOLTAGE_RANGE_V[1]) & (amps >= MIN_CURRENT_A))
    step = np.diff(t)
    valid = sample_ok[:-1] & sample_ok[1:] & (step > 0) & (step <= MAX_STEP_S)
    power = 0.5 * (volts[:-1] * amps[:-1] + volts[1:] * amps[1:])      # W, battery output (V x I)
    row.update(rows=len(t), duration_s=float(t[-1] - t[0]), bad_samples=int((~sample_ok).sum()),
               gaps=int((step > MAX_STEP_S).sum()), gap_s=float(step[step > MAX_STEP_S].sum()),
               whole_flight_wh=float(np.sum(power[valid] * step[valid]) / 3600))
    if params["route"] != "R1" or params["altitude_m"] is None:
        row["exclusion"] = "not the standard route (R1)"
        return row
    if params["payload_g"] not in PAYLOADS_G:
        row["exclusion"] = "payload is not 0, 250 or 500 g"
        return row
    height = samples["position_z"] - np.median(samples["position_z"][:5])
    level = AT_ALTITUDE * params["altitude_m"]
    up = np.flatnonzero(height >= level)
    if len(up) == 0:
        row["exclusion"] = "never reached the cruise altitude"
        return row
    motors = np.flatnonzero(amps > MOTORS_ON_A)
    start, reach, leave = (motors[0] if len(motors) else 0), up[0], up[-1]
    idx = np.arange(len(step))
    speed = np.hypot(samples["velocity_x"], samples["velocity_y"])[:-1]
    at_altitude = (idx >= reach) & (idx < leave)
    moving = at_altitude & (speed >= moving_fraction * params["speed_mps"])
    slow = at_altitude & ~moving
    p_move, move_s, _ = _window(power, step, valid, moving)
    p_slow, slow_s, _ = _window(power, step, valid, slow)
    _, alt_valid_s, alt_total_s = _window(power, step, valid, at_altitude)
    p_up, _, up_s = _window(power, step, valid, (idx >= start) & (idx < reach))
    p_down, _, down_s = _window(power, step, valid, idx >= leave)
    row.update(p_cruise_w=p_move, moving_s=move_s, p_slow_w=p_slow, slow_s=slow_s,
               v_cruise_mps=float(np.sum(speed[moving & valid] * step[moving & valid]) / move_s) if move_s > 0 else float("nan"),
               climb_s=up_s, climb_wh=p_up * up_s / 3600, descent_s=down_s, descent_wh=p_down * down_s / 3600,
               gap_fraction_at_altitude=float(1 - alt_valid_s / alt_total_s) if alt_total_s > 0 else 1.0,
               anemometer_mps=float(np.nanmean(samples["wind_speed"][:-1][moving])) if moving.any() else float("nan"))
    if move_s < MIN_MOVING_S:
        row["exclusion"] = "under 15 s of valid moving time"
    elif row["gap_fraction_at_altitude"] > MAX_GAP_FRACTION:
        row["exclusion"] = "more than 20% of the time at altitude is a gap"
    return row


def build_table(folder=payload_data.DEFAULT_FOLDER, moving_fraction=MOVING_FRACTION):
    parameters = payload_data.load_parameters(folder)
    samples = payload_data.load_samples(folder)
    return [summarise_flight(p, samples[p["flight"]], moving_fraction) for p in parameters]


def used(table):
    return [r for r in table if r["exclusion"] is None]


def reconcile(table):
    """Counts from the authors' 209 down to the flights each comparison uses."""
    by_route = {}
    for r in table:
        by_route[r["route"]] = by_route.get(r["route"], 0) + 1
    reasons = {}
    for r in table:
        if r["exclusion"]:
            reasons[r["exclusion"]] = reasons.get(r["exclusion"], 0) + 1
    kept = used(table)
    return {"flights_in_parameters_csv": len(table), "flights_in_flights_csv": len(table),
            "by_route": dict(sorted(by_route.items())),
            "standard_route_r1": by_route.get("R1", 0),
            "excluded_by_reason": reasons, "used": len(kept),
            "used_by_payload_g": {g: sum(r["payload_g"] == g for r in kept) for g in PAYLOADS_G},
            "dates_used": len({r["date"] for r in kept}),
            "flights_with_a_gap_over_0p5_s": sum(r["gaps"] > 0 for r in table),
            "total_gaps_over_0p5_s": sum(r["gaps"] for r in table),
            "samples_marked_invalid": sum(r["bad_samples"] for r in table)}


def balanced_cells(flights, field="p_cruise_w", speeds=None):
    """{(speed, altitude): {payload: mean}} keeping only cells that have all three payloads."""
    cells = {}
    for r in flights:
        if speeds is not None and r["speed_mps"] not in speeds:
            continue
        cells.setdefault((r["speed_mps"], r["altitude_m"]), {}).setdefault(r["payload_g"], []).append(r[field])
    return {k: {g: float(np.mean(v)) for g, v in by.items()} for k, by in cells.items()
            if all(g in by for g in PAYLOADS_G)}


def payload_means(flights, field="p_cruise_w", speeds=None):
    """Mean of `field` for each payload, averaging the speed x altitude cells equally.

    Because every cell holds all three payloads, the three means differ only by payload
    (and by chance), not because one payload happened to be flown at easier settings.
    """
    cells = balanced_cells(flights, field, speeds)
    if not cells:
        return None
    return {g: float(np.mean([c[g] for c in cells.values()])) for g in PAYLOADS_G}


def bootstrap_by_date(flights, statistic, repeats=BOOTSTRAP_REPEATS, seed=SEED):
    """Resample whole test days with replacement; return the 2.5th, 50th and 97.5th percentiles.

    Flights from one day share weather and battery condition, so the day is the unit that is resampled.
    """
    rng = np.random.default_rng(seed)
    days = sorted({r["date"] for r in flights})
    by_day = {d: [r for r in flights if r["date"] == d] for d in days}
    values = []
    for _ in range(repeats):
        picked = rng.choice(len(days), size=len(days), replace=True)
        sample = [r for k in picked for r in by_day[days[k]]]
        result = statistic(sample)
        if result is not None and np.isfinite(result):
            values.append(result)
    return [float(v) for v in np.percentile(values, [2.5, 50, 97.5])], len(values)


def payload_summary(flights, speeds=None):
    """Mean cruise power per payload with day-bootstrap intervals, and the increase on 0 g."""
    mean = payload_means(flights, speeds=speeds)
    out = {}
    for g in PAYLOADS_G:
        interval, _ = bootstrap_by_date(flights, lambda s, g=g: (payload_means(s, speeds=speeds) or {}).get(g))
        out[g] = {"power_w": mean[g], "interval_w": interval}
        if g:
            diff = lambda s, g=g: (lambda m: None if m is None else m[g] - m[0])(payload_means(s, speeds=speeds))
            rel = lambda s, g=g: (lambda m: None if m is None else 100 * (m[g] / m[0] - 1))(payload_means(s, speeds=speeds))
            out[g]["increase_w"] = mean[g] - mean[0]
            out[g]["increase_interval_w"] = bootstrap_by_date(flights, diff)[0]
            out[g]["increase_percent"] = 100 * (mean[g] / mean[0] - 1)
            out[g]["increase_interval_percent"] = bootstrap_by_date(flights, rel)[0]
    return out


def date_holdout(flights):
    """Predict each flight's cruise power from a model fitted without any flight from its day.

    Baselines and models, all scored the same way (root-mean-square error in watts):
        training mean | payload only | payload + commanded speed | payload + speed + speed squared
    """
    days = sorted({r["date"] for r in flights})
    payload = np.array([r["payload_g"] for r in flights]) / 1000
    speed = np.array([r["speed_mps"] for r in flights], dtype=float)
    power = np.array([r["p_cruise_w"] for r in flights])
    day = np.array([r["date"] for r in flights])
    designs = {"training mean": lambda: np.ones((len(power), 1)),
               "payload only": lambda: np.column_stack([np.ones(len(power)), payload]),
               "payload + speed": lambda: np.column_stack([np.ones(len(power)), payload, speed]),
               "payload + speed + speed squared": lambda: np.column_stack([np.ones(len(power)), payload, speed, speed ** 2])}
    out = {}
    for name, make in designs.items():
        x = make()
        errors, per_day = [], []
        for d in days:
            test = day == d
            beta, *_ = np.linalg.lstsq(x[~test], power[~test], rcond=None)
            e = power[test] - x[test] @ beta
            errors.append(e)
            per_day.append(float(np.sqrt(np.mean(e ** 2))))
        e = np.concatenate(errors)
        out[name] = {"rmse_w": float(np.sqrt(np.mean(e ** 2))), "rmse_percent_of_mean": float(100 * np.sqrt(np.mean(e ** 2)) / power.mean()),
                     "best_day_rmse_w": min(per_day), "worst_day_rmse_w": max(per_day), "days": len(days), "flights": len(power)}
    return out


def within_day_effect(flights):
    """Payload effect with test day and speed x altitude cell both held fixed (per cent change in power).

    Regress log(power) on a dummy for each day, each speed x altitude cell, and the payload (250 g, 500 g).
    The payload coefficients then compare flights on the same day at the same settings.
    """
    days = sorted({r["date"] for r in flights})
    cells = sorted({(r["speed_mps"], r["altitude_m"]) for r in flights})
    columns = []
    for r in flights:
        row = [float(r["date"] == d) for d in days] + [float((r["speed_mps"], r["altitude_m"]) == c) for c in cells[1:]]
        row += [float(r["payload_g"] == 250), float(r["payload_g"] == 500)]
        columns.append(row)
    beta, *_ = np.linalg.lstsq(np.array(columns), np.log([r["p_cruise_w"] for r in flights]), rcond=None)
    return {250: float(100 * (np.exp(beta[-2]) - 1)), 500: float(100 * (np.exp(beta[-1]) - 1))}


def day_mix(flights):
    """For each test day: how many flights, and which payloads and speeds were flown."""
    rows = []
    for d in sorted({r["date"] for r in flights}):
        f = [r for r in flights if r["date"] == d]
        rows.append({"date": d, "flights": len(f), "payloads_g": sorted({r["payload_g"] for r in f}),
                     "speeds_mps": sorted({r["speed_mps"] for r in f})})
    return rows


def survey_inputs(flights, speed, survey_altitude):
    """The measured numbers the survey model needs, for each payload, at one commanded speed.

    Cruise power and speed come from the cells at this commanded speed (all four altitudes, balanced).
    Climb and descent energy come from flights at the survey altitude (any speed: the climb is vertical).
    The slow-phase power is the mean power while stopped or turning at altitude.
    """
    at_speed = [r for r in flights if r["speed_mps"] == speed]
    cells = balanced_cells(at_speed)
    inputs = {}
    for g in PAYLOADS_G:
        in_cells = [r for r in at_speed if r["payload_g"] == g and (r["speed_mps"], r["altitude_m"]) in cells]
        high = [r for r in flights if r["payload_g"] == g and r["altitude_m"] == survey_altitude]
        cruise_power = [c[g] for c in cells.values()]
        inputs[g] = {"cruise_power_w": float(np.mean(cruise_power)),
                     "cruise_speed_mps": float(np.mean([r["v_cruise_mps"] for r in in_cells])),
                     "slow_power_w": float(np.mean([r["p_slow_w"] for r in in_cells])),
                     "climb_wh": float(np.mean([r["climb_wh"] for r in high])),
                     "descent_wh": float(np.mean([r["descent_wh"] for r in high])),
                     "flights_cruise": len(in_cells), "flights_climb": len(high)}
    return inputs


def write_flight_table(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["flight", "date", "route", "speed_mps", "payload_g", "altitude_m", "exclusion", "p_cruise_w", "v_cruise_mps",
              "moving_s", "p_slow_w", "slow_s", "climb_s", "climb_wh", "descent_s", "descent_wh", "whole_flight_wh",
              "gaps", "gap_s", "duration_s"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in table:
            writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", default=str(payload_data.DEFAULT_FOLDER))
    args = parser.parse_args()
    folder = payload_data.ensure_dataset(args.folder)
    table = build_table(folder)
    kept = used(table)
    print(json.dumps(reconcile(table), indent=1))
    write_flight_table(table, RESULTS / "flight_table.csv")
    for label, speeds in (("all speeds", None), ("8 m/s only", {8})):
        print("\ncruise power by payload,", label)
        for g, v in payload_summary(kept, speeds).items():
            print(f"  {g:4d} g  {v['power_w']:6.1f} W  [{v['interval_w'][0]:.0f}, {v['interval_w'][2]:.0f}]"
                  + (f"   +{v['increase_w']:.1f} W ({v['increase_percent']:.1f}%)  [{v['increase_interval_percent'][0]:.1f}, {v['increase_interval_percent'][2]:.1f}]%" if g else ""))
    print("\nwhole-day hold-out")
    for name, v in date_holdout(kept).items():
        print(f"  {name:34s} RMSE {v['rmse_w']:5.1f} W ({v['rmse_percent_of_mean']:.1f}%)  days {v['best_day_rmse_w']:.0f}-{v['worst_day_rmse_w']:.0f} W")


if __name__ == "__main__":
    main()
