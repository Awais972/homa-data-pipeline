"""The vibration input format, and the loader that enforces it.

README.md describes the format. Anything that reads a recording should use
load_recording(), so bad data stops here instead of skewing a detector.
"""
import csv
import math

SAMPLE_RATE_HZ = 500
WINDOW_SAMPLES = 256  # the detector's planned window, so also the shortest usable recording
COLUMNS = ["t_s", "ax_mps2", "ay_mps2", "az_mps2"]

STEP_TOLERANCE = 0.10  # any one time step may be 10% off, which still catches a lost sample
RATE_TOLERANCE = 0.01  # the average rate may be 1% off


def load_recording(path):
    """Return {column name: list of floats}, or raise ValueError saying what is wrong."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}, got {header}")
        rows = []
        for row in reader:
            try:
                values = [float(v) for v in row]
            except ValueError:
                raise ValueError(f"{path}: line {reader.line_num} is not numeric") from None
            if len(values) != len(COLUMNS) or not all(map(math.isfinite, values)):
                raise ValueError(
                    f"{path}: line {reader.line_num} needs {len(COLUMNS)} finite numbers")
            rows.append(values)

    if len(rows) < WINDOW_SAMPLES:
        raise ValueError(f"{path}: {len(rows)} samples, need at least {WINDOW_SAMPLES}")

    t = [row[0] for row in rows]
    expected_step = 1 / SAMPLE_RATE_HZ
    for i in range(1, len(t)):
        step = t[i] - t[i - 1]
        if abs(step - expected_step) > STEP_TOLERANCE * expected_step:
            raise ValueError(
                f"{path}: time step of {step:.6f} s before t={t[i]} s, "
                f"expected {expected_step} s")
    # Small errors that all lean one way pass the step test, so check the average too.
    rate = (len(t) - 1) / (t[-1] - t[0])
    if abs(rate - SAMPLE_RATE_HZ) > RATE_TOLERANCE * SAMPLE_RATE_HZ:
        raise ValueError(f"{path}: average rate {rate:.1f} Hz, expected {SAMPLE_RATE_HZ} Hz")

    return {name: [row[i] for row in rows] for i, name in enumerate(COLUMNS)}
