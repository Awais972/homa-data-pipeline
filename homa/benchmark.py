"""Exploratory benchmark: RMS threshold vs Random Forest vs Isolation Forest.

Run from the project folder, inside the virtual environment, after homa.features:
    python -m homa.benchmark

Writes results/benchmark.md. Only training flights are used to fit models and
choose thresholds. There is no healthy test flight, so the table reports the
share of faulty-flight windows flagged and nothing about false alarms.
"""
import hashlib
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from homa.features import FEATURE_COLUMNS, SENSORS, SKIP_SECONDS, load_features
from homa.import_padre import DATA_DIR
from homa.vibration_input import SAMPLE_RATE_HZ, WINDOW_SAMPLES

REPORT_PATH = Path(__file__).resolve().parent.parent / "results" / "benchmark.md"

SEED = 0                  # the per-flight tables use this seed
SEEDS = range(5)          # the summary also shows how far recall moves between these
HEALTHY_QUANTILE = 0.99   # fixed in advance: threshold that 99% of healthy training windows pass
FOREST_PROBABILITY = 0.5  # fixed in advance, not tuned
RF_SETTINGS = {"n_estimators": 200, "class_weight": "balanced", "n_jobs": 1}
IF_SETTINGS = {"n_estimators": 200, "max_samples": 256, "n_jobs": 1}

# Predictors are named one by one, so the flight ID, label, split, start time and
# clipping count can never reach a model.
FEATURE_SETS = {
    "all sensors": FEATURE_COLUMNS,
    "without sensor A": [c for c in FEATURE_COLUMNS if not c.startswith("a_")],
}


def matrix(rows, columns):
    return np.array([[float(row[c]) for c in columns] for row in rows])


def healthy_only(rows):
    healthy = [row for row in rows if row["label"] == "healthy"]
    if not healthy:
        raise ValueError("no healthy training windows")
    return healthy


def fit_rms(train, columns, seed=SEED):
    """Score: the largest sensor RMS, each divided by its healthy training median."""
    rms = [c for c in columns if c.endswith("_rms_mps2")]
    healthy = matrix(healthy_only(train), rms)
    reference = np.median(healthy, axis=0)

    def score(rows):
        return (matrix(rows, rms) / reference).max(axis=1)

    threshold = float(np.quantile(score(healthy_only(train)), HEALTHY_QUANTILE))
    return lambda rows: score(rows) > threshold, {"threshold": threshold}


def fit_random_forest(train, columns, seed=SEED):
    """Supervised: healthy and faulty training windows."""
    model = RandomForestClassifier(**RF_SETTINGS, random_state=seed)
    model.fit(matrix(train, columns), [row["label"] == "faulty" for row in train])
    faulty = list(model.classes_).index(True)
    return (lambda rows: model.predict_proba(matrix(rows, columns))[:, faulty]
            > FOREST_PROBABILITY), {"threshold": FOREST_PROBABILITY}


def fit_isolation_forest(train, columns, seed=SEED):
    """Unsupervised: healthy training windows only."""
    healthy = matrix(healthy_only(train), columns)
    model = IsolationForest(**IF_SETTINGS, random_state=seed).fit(healthy)

    def score(values):
        return -model.score_samples(values)  # larger means more unusual

    threshold = float(np.quantile(score(healthy), HEALTHY_QUANTILE))
    return lambda rows: score(matrix(rows, columns)) > threshold, {"threshold": threshold}


DETECTORS = {"RMS threshold": fit_rms, "Random Forest": fit_random_forest,
             "Isolation Forest": fit_isolation_forest}


def flight_result(flags, start_s):
    """Count flags in one flight, and time the first one from the start of scoring.

    The time is to the end of the first flagged window. PADRE does not say when a
    fault began, so this is not a detection delay.
    """
    first = next((float(s) for s, flag in zip(start_s, flags) if flag), None)
    if first is not None:
        first += WINDOW_SAMPLES / SAMPLE_RATE_HZ - SKIP_SECONDS
    return {"flagged": int(sum(flags)), "windows": len(flags), "first_flag_s": first}


def rate(flagged, total):
    """A share with its denominator, or N/A when there is nothing to divide by."""
    return f"{100 * flagged / total:.1f}% ({flagged}/{total})" if total else "N/A (0 windows)"


def run(rows, seed=SEED):
    """Fit on training rows, then score each held-out faulty flight.

    Returns {(detector, feature set): {"settings": ..., "flights": {id: result}}}.
    """
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    shared = {r["flight_id"] for r in train} & {r["flight_id"] for r in test}
    if shared:
        raise ValueError(f"flights on both sides: {sorted(shared)}")
    if any(row["label"] != "faulty" for row in test):
        # A healthy test flight is good news, but the report would be wrong about it.
        raise ValueError("healthy test windows found: add false alarm reporting first")

    flights = {}
    for row in test:
        flights.setdefault(row["flight_id"], []).append(row)
    for windows in flights.values():
        windows.sort(key=lambda row: float(row["start_s"]))

    results = {}
    for set_name, columns in FEATURE_SETS.items():
        for name, fit in DETECTORS.items():
            flag, settings = fit(train, columns, seed)
            in_sample = flag(healthy_only(train))
            results[name, set_name] = {"settings": settings,
                                       "training_healthy": (int(sum(in_sample)), len(in_sample)),
                                       "flights": {
                flight: flight_result(flag(windows), [w["start_s"] for w in windows])
                for flight, windows in sorted(flights.items())}}
    return results


def window_recall(result):
    """(flagged, total) over all the test flights."""
    values = result["flights"].values()
    return sum(v["flagged"] for v in values), sum(v["windows"] for v in values)


def later_healthy_check(rows):
    """Fit without the second half of the healthy training flight, then flag that half.

    A diagnostic inside one training flight, using no test data. It is not a false
    alarm rate: the two halves share a flight. One window is left out between the
    halves because neighbouring windows overlap.
    """
    train = [row for row in rows if row["split"] == "train"]
    healthy = sorted(healthy_only(train), key=lambda row: float(row["start_s"]))
    middle = len(healthy) // 2
    early, late = healthy[:middle], healthy[middle + 1:]
    fit_on = early + [row for row in train if row["label"] != "healthy"]
    checks = {}
    for set_name, columns in FEATURE_SETS.items():
        for name, fit in DETECTORS.items():
            flags = fit(fit_on, columns)[0](late)
            checks[name, set_name] = (int(sum(flags)), len(late))
    return checks


def table(header, lines):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *("| " + " | ".join(line) + " |" for line in lines)])


def report(seed_results, checks, rows, features_sha256):
    """The Markdown report. It has no timestamps, so a rerun gives the same text."""
    results = seed_results[0]
    flights = list(next(iter(results.values()))["flights"])
    count = {side: {kind: len({r["flight_id"] for r in rows
                               if r["split"] == side and r["label"] == kind})
                    for kind in ("healthy", "faulty")} for side in ("train", "test")}

    summary = []
    for (name, set_name), result in results.items():
        values = result["flights"].values()
        times = [v["first_flag_s"] for v in values if v["first_flag_s"] is not None]
        summary.append([
            name, set_name,
            rate(*window_recall(result)),
            "{:.1f}% to {:.1f}%".format(*(100 * f(flagged / total for flagged, total in (
                window_recall(r[name, set_name]) for r in seed_results)) for f in (min, max))),
            rate(*result["training_healthy"]),
            rate(*checks[name, set_name]),
            f"{sum(v['flagged'] > 0 for v in values)}/{len(flights)}",
            f"{min(times):.2f} to {max(times):.2f}" if times else "none flagged",
            "N/A", "N/A"])
    total = window_recall(next(iter(results.values())))[1]
    first_possible = WINDOW_SAMPLES / SAMPLE_RATE_HZ  # scoring starts with the first window
    summary.append(["*Always flag (reference)*", "none", rate(total, total), "100.0% to 100.0%",
                    "all", "all", f"{len(flights)}/{len(flights)}",
                    f"{first_possible:.2f} to {first_possible:.2f}", "N/A", "N/A"])

    per_flight, first_flag = [], []
    for flight in flights:
        cells = [r["flights"][flight] for r in results.values()]
        per_flight.append([flight, *(rate(c["flagged"], c["windows"]) for c in cells)])
        first_flag.append([flight, *("none" if c["first_flag_s"] is None
                                     else f"{c['first_flag_s']:.2f}" for c in cells)])
    names = [f"{name}, {set_name}" for name, set_name in results]
    thresholds = [[name, set_name, f"{r['settings']['threshold']:.4f}"]
                  for (name, set_name), r in results.items()]

    return f"""# Exploratory benchmark

Generated by `python -m homa.benchmark`. Do not edit by hand.

**This is not a validation and reports no accuracy.** There is {count['train']['healthy']} healthy training flight, \
{count['train']['faulty']} faulty training flights, {count['test']['faulty']} faulty test flights and \
**{count['test']['healthy']} healthy test flights**. False alarms per minute and specificity cannot be measured. \
A detector that flags everything scores 100% recall, so a high number below does not show that a detector works.

## Summary

Recall is the share of windows from faulty test flights that were flagged. Windows overlap by half, so they are not independent samples.

The two "healthy" columns come from the one healthy **training** flight and are **not false alarm rates**. "Training" is what each fitted detector flags on the windows it was fitted or tuned on. "Later half" refits without the second half of that flight and flags that half.

- A recall near a detector's healthy flag rate is no evidence of detection.
- "Flights with a flag" is weak evidence: at 1% of windows, a healthy flight of 631 windows would get about 6 flags.

{table(["Detector", "Features", f"Window recall (seed {SEED})",
        f"Recall, seeds {SEEDS[0]} to {SEEDS[-1]}", "Healthy: training", "Healthy: later half",
        "Flights with a flag",
        "First flag (s), range", "False alarms/min", "Specificity"], summary)}

## Recall by test flight

{table(["Flight", *names], per_flight)}

## Time to first flag (s)

Measured from the start of the scoring interval, {SKIP_SECONDS} s into each recording, to the end of the first flagged window. It is **not** detection delay: the faults were present before the recording began.

{table(["Flight", *names], first_flag)}

## Settings

- Features per sensor: RMS, peak frequency, 50 to 250 Hz power and crest factor. All sensors: {", ".join(SENSORS)}.
- Flight ID, label, split, start time and clipped-sample count are not predictors.
- RMS threshold: the largest of the sensors' RMS values, each divided by its median on the healthy training flight. Flag above the {HEALTHY_QUANTILE:.0%} quantile of healthy training windows.
- Random Forest: `{RF_SETTINGS}`. Flag above a fixed probability of {FOREST_PROBABILITY}.
- Isolation Forest: `{IF_SETTINGS}`, fitted on the healthy training flight. Flag above the {HEALTHY_QUANTILE:.0%} quantile of its own training scores.

{table(["Detector", "Features", "Threshold"], thresholds)}

The three thresholds are not matched to the same false alarm rate, and without healthy test data they cannot be. So their recalls are not a fair ranking.

## Caveats

- One healthy flight: a model can learn that flight, such as how it was flown, instead of what healthy means.
- The RMS and Isolation Forest thresholds come from the same windows the detector was fitted on, so their real false alarm rate is unknown and may be well above 1%.
- Random Forest flags none or almost none of the windows it trained on. The later-half column shows it flags more of healthy data it has not seen, so part of its recall may only mean "unlike that part of flight 0000".
- The Isolation Forest result moves a lot with the random seed. Read its range, not one number.
- The first {SKIP_SECONDS} s of every flight are excluded. That limit was chosen after looking at all flights, including test flights.
- Some damage appears only in test: training has no bent tip on propeller B and no chipped edge on propeller C.
- Clipping at 16 g affects the features of some windows.
- Sensor A is suspect, but it is also the sensor beside propeller A. Removing it takes away the sensor lettered like propeller A for the test flights with damage there (`1000`, `1002`, `1100`, `1102`, `1120`), so a fall in recall on them does not say whether the sensor is sound.
- No model file is saved: there is no basis for choosing a best model.

## Reproducibility

- `features.csv` SHA-256: `{features_sha256}`
- numpy {np.__version__}, scikit-learn {sklearn.__version__}, seeds {SEEDS[0]} to {SEEDS[-1]}
"""


def main():
    path = DATA_DIR / "features.csv"
    rows = load_features(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    text = report([run(rows, seed) for seed in SEEDS], later_healthy_check(rows), rows, digest)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(text.split("## Recall by test flight")[0])
    print(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
