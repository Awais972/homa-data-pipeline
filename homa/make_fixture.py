"""Generate the two demo recordings. SYNTHETIC: invented numbers, not flight data.

Run from the project folder:  py -m homa.make_fixture

Models one accelerometer beside one motor at a constant 6,000 RPM with a
two-blade propeller, and no manoeuvres or wind.
"""
import math
from pathlib import Path
import random

from homa.vibration_input import COLUMNS, SAMPLE_RATE_HZ

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_PATH = FIXTURE_DIR / "synthetic_healthy.csv"
HIGH_VIBRATION_PATH = FIXTURE_DIR / "synthetic_high_vibration.csv"

SEED = 1
DURATION_S = 4
ROTOR_HZ = 100          # 6,000 RPM / 60
BLADE_PASS_HZ = 200     # two blades pass per turn
GRAVITY_MPS2 = 9.81

# Amplitudes in m/s^2. Illustrative guesses, not measurements.
IMBALANCE = 0.5         # the small imbalance any real propeller has; rotates in the x-y plane
BLADE_PASS = 0.2        # thrust ripple along z
NOISE_STD = 0.2         # random sensor noise on every axis
HIGH_IMBALANCE = 1.5    # the only change in the higher-vibration recording


def high_vibration_csv():
    """The healthy recording with a stronger 100 Hz imbalance. Not a model of a real fault."""
    return healthy_csv(HIGH_IMBALANCE)


def healthy_csv(imbalance=IMBALANCE):
    """Return the whole recording as CSV text. The same seed always gives the same text."""
    rng = random.Random(SEED)
    lines = [",".join(COLUMNS)]
    for i in range(DURATION_S * SAMPLE_RATE_HZ):
        t = i / SAMPLE_RATE_HZ
        rotor = 2 * math.pi * ROTOR_HZ * t
        blade = 2 * math.pi * BLADE_PASS_HZ * t
        ax = imbalance * math.cos(rotor) + rng.gauss(0, NOISE_STD)
        ay = imbalance * math.sin(rotor) + rng.gauss(0, NOISE_STD)
        az = GRAVITY_MPS2 + BLADE_PASS * math.sin(blade) + rng.gauss(0, NOISE_STD)
        lines.append(f"{t:.3f},{ax:.4f},{ay:.4f},{az:.4f}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    FIXTURE_DIR.mkdir(exist_ok=True)
    for path, text in ((FIXTURE_PATH, healthy_csv()), (HIGH_VIBRATION_PATH, high_vibration_csv())):
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {path}")
