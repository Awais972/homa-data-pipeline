"""FFT (Fast Fourier Transform) features for each window of the PADRE flights.

Run from the project folder, inside the virtual environment:
    python -m homa.features

Writes data/padre/features.csv, one row per window, with all four sensors on the
same row. README.md gives the preprocessing and the units.
"""
import collections
import csv
import os

import numpy as np

from homa.detect import STEP_SAMPLES
from homa.import_padre import DATA_DIR, G_TO_MPS2, fetch
from homa.padre_flights import (RANGE_FLIGHTS, check_no_leakage, exploratory_split,
                                flight_id, label, range_name)
from homa.vibration_input import SAMPLE_RATE_HZ, WINDOW_SAMPLES

SENSORS = "ABCD"
FEATURES = ("rms_mps2", "peak_hz", "band_power_50_250_m2ps4", "crest_factor")
FEATURE_COLUMNS = [f"{s.lower()}_{f}" for s in SENSORS for f in FEATURES]
COLUMNS = ["flight_id", "split", "label", "start_s", "clipped_samples", *FEATURE_COLUMNS]

SKIP_SECONDS = 10          # motors are off or starting for up to 6.5 s of some flights
FLIGHT_SAMPLES = 86016     # documented by PADRE
BAND_HZ = (50, 250)        # rotor vibration band; 250 Hz is the Nyquist limit
CLIP_G = 15.999            # the sensor's limit is 16 g
WINDOWS_PER_FLIGHT = (FLIGHT_SAMPLES - SKIP_SECONDS * SAMPLE_RATE_HZ
                      - WINDOW_SAMPLES) // STEP_SAMPLES + 1

HANN = np.hanning(WINDOW_SAMPLES + 1)[:-1]  # periodic Hann window
BIN_HZ = np.fft.rfftfreq(WINDOW_SAMPLES, 1 / SAMPLE_RATE_HZ)


def window_features(window):
    """Features of one window of shape (256, 3): x, y, z acceleration in m/s^2."""
    window = np.asarray(window, dtype=float)
    if window.shape != (WINDOW_SAMPLES, 3) or not np.isfinite(window).all():
        raise ValueError(f"need {WINDOW_SAMPLES} finite samples of 3 axes, got {window.shape}")
    vibration = window - window.mean(axis=0)
    magnitude = np.sqrt((vibration ** 2).sum(axis=1))
    rms = float(np.sqrt((magnitude ** 2).mean()))
    if rms < 1e-9:  # nothing is moving, so there is no peak to report
        return dict.fromkeys(FEATURES, 0.0)

    # One-sided power per frequency, summed over the axes. It is scaled so that
    # adding up every bin gives the Hann-weighted mean square in (m/s^2)^2.
    spectrum = np.fft.rfft(vibration * HANN[:, None], axis=0)
    power = (np.abs(spectrum) ** 2).sum(axis=1) / (WINDOW_SAMPLES * (HANN ** 2).sum())
    power[1:-1] *= 2  # every bin except 0 Hz and 250 Hz also stands for a negative frequency

    in_band = (BIN_HZ >= BAND_HZ[0]) & (BIN_HZ <= BAND_HZ[1])
    return {
        "rms_mps2": rms,
        "peak_hz": float(BIN_HZ[1:][np.argmax(power[1:])]),
        "band_power_50_250_m2ps4": float(power[in_band].sum()),
        "crest_factor": float(magnitude.max() / rms),
    }


def read_flight(path):
    """Return the four accelerometers of a Range_data file in g, shape (samples, 4, 3)."""
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
        values = np.loadtxt(f, delimiter=",")
    wanted = [header.index(f"{s}_a{axis}") for s in SENSORS for axis in "XYZ"]
    if len(values) != FLIGHT_SAMPLES or not np.isfinite(values[:, wanted]).all():
        raise ValueError(f"{path}: expected {FLIGHT_SAMPLES} finite samples, got {len(values)}")
    return values[:, wanted].reshape(-1, len(SENSORS), 3)


def flight_rows(accel_g):
    """Yield (start time in s, clipped sample count, features) for each complete window."""
    first = SKIP_SECONDS * SAMPLE_RATE_HZ
    for start in range(first, len(accel_g) - WINDOW_SAMPLES + 1, STEP_SAMPLES):
        window = accel_g[start:start + WINDOW_SAMPLES]
        clipped = int((np.abs(window) >= CLIP_G).any(axis=(1, 2)).sum())
        features = {}
        for i, sensor in enumerate(SENSORS):
            for name, value in window_features(window[:, i] * G_TO_MPS2).items():
                features[f"{sensor.lower()}_{name}"] = value
        yield start / SAMPLE_RATE_HZ, clipped, features


def check_feature_rows(rows):
    """Raise unless a features table is complete and follows the flight split."""
    split = exploratory_split()
    expected = {flight_id(range_name(code)): (side, label(code)) for code, side in split.items()}
    check_no_leakage((row["flight_id"].replace("Bebop2_", "Bebop2_range_"), row["split"])
                     for row in rows)
    for row in rows:
        if expected.get(row["flight_id"]) != (row["split"], row["label"]):
            raise ValueError(f"{row['flight_id']}: {row['split']}/{row['label']} "
                             "does not match the split")
    counts = collections.Counter(row["flight_id"] for row in rows)
    if counts != dict.fromkeys(expected, WINDOWS_PER_FLIGHT):
        raise ValueError(f"need {WINDOWS_PER_FLIGHT} windows for each of {len(expected)} flights")


def load_features(path=DATA_DIR / "features.csv"):
    """Read features.csv for training or testing, checking it first."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: unexpected columns, rebuild it with homa.features")
        rows = list(reader)
    check_feature_rows(rows)
    return rows


def main():
    split = exploratory_split()
    output = DATA_DIR / "features.csv"
    unfinished = DATA_DIR / "features.csv.part"  # so a failed run leaves no half table
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(unfinished, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for code, digest in RANGE_FLIGHTS.items():
            name = range_name(code)
            rows = list(flight_rows(read_flight(fetch(name, digest))))
            for start_s, clipped, features in rows:
                writer.writerow({
                    "flight_id": flight_id(name), "split": split[code], "label": label(code),
                    "start_s": f"{start_s:.3f}", "clipped_samples": clipped,
                    **{key: f"{value:.10g}" for key, value in features.items()}})
            print(f"{flight_id(name)}: {len(rows)} windows, {split[code]}", flush=True)
    load_features(unfinished)
    os.replace(unfinished, output)
    print(f"wrote {output}")
    print("The split is exploratory: the only healthy flight is in training.")


if __name__ == "__main__":
    main()
