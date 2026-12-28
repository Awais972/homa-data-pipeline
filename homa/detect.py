"""Baseline detector: flag windows whose vibration RMS (Root Mean Square) is above a threshold.

Run from the project folder:
    py -m homa.detect fixtures/synthetic_healthy.csv fixtures/synthetic_high_vibration.csv
"""
import argparse
import math
from statistics import median, pvariance

from homa.vibration_input import SAMPLE_RATE_HZ, WINDOW_SAMPLES, load_recording

STEP_SAMPLES = WINDOW_SAMPLES // 2  # 50% overlap, as both project plans specify
AXES = ("ax_mps2", "ay_mps2", "az_mps2")

# In m/s^2. Chosen by hand to sit between the two synthetic recordings (about 0.6 and 1.6).
# It is NOT calibrated for any real drone, sensor or mounting.
THRESHOLD_MPS2 = 1.0


def window_rms(recording, skip_seconds=0.0):
    """Return the vibration RMS of every complete window after the first skip_seconds.

    Each axis has its own window mean removed, which takes out gravity and any steady
    offset. The three axes are then combined as sqrt(rms_x^2 + rms_y^2 + rms_z^2),
    so the result does not depend on which way the sensor is turned.
    """
    first = round(skip_seconds * SAMPLE_RATE_HZ)
    last_start = len(recording[AXES[0]]) - WINDOW_SAMPLES
    return [
        math.sqrt(sum(pvariance(recording[axis][start:start + WINDOW_SAMPLES]) for axis in AXES))
        for start in range(first, last_start + 1, STEP_SAMPLES)
    ]


def is_flagged(rms, threshold=THRESHOLD_MPS2):
    return rms > threshold


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score recordings with the RMS baseline.")
    parser.add_argument("recordings", nargs="+", help="CSV files in the Homa input format")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_MPS2,
                        help="flag windows above this RMS in m/s^2 (default: %(default)s)")
    parser.add_argument("--skip-seconds", type=float, default=0.0,
                        help="ignore this much of the start of every recording")
    args = parser.parse_args(argv)
    if args.skip_seconds < 0:
        parser.error("--skip-seconds cannot be negative")

    print(f"threshold {args.threshold} m/s^2, skipped {args.skip_seconds} s, "
          f"{WINDOW_SAMPLES}-sample windows every {STEP_SAMPLES} samples")
    for path in args.recordings:
        values = window_rms(load_recording(path), args.skip_seconds)
        if not values:
            parser.error(f"{path}: no complete window left after skipping")
        flagged = sum(is_flagged(v, args.threshold) for v in values)
        print(f"{path}\n  RMS m/s^2: min {min(values):.2f}, median {median(values):.2f}, "
              f"max {max(values):.2f}\n  flagged: {flagged} of {len(values)} windows")


if __name__ == "__main__":
    main()
