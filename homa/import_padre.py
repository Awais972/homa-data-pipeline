"""Import one healthy and one faulty PADRE flight into the Homa input format.

Run from the project folder:  py -m homa.import_padre

PADRE is a public set of real drone flights with damaged propellers:
https://github.com/AeroLabPUT/UAV_measurement_data
The first run downloads about 40 MB into data/, which Git ignores. Later runs
work offline. README.md records what the dataset does and does not document.
"""
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

from homa.vibration_input import COLUMNS, SAMPLE_RATE_HZ, load_recording

# Pinned to one commit and checked by hash, so everyone imports the same bytes.
SOURCE_URL = ("https://raw.githubusercontent.com/AeroLabPUT/UAV_measurement_data/"
              "0613a4faec3bf627eddef74ed7e48e1eb7f0a659/Parrot_Bebop_2/Range_data/{}.csv")
SHA256 = {
    "Bebop2_16g_1kdps_range_0000":
        "21c1869e7bc5624f774b5c852b6f15bc8e56acb786598b52e3ab872d691bfff7",
    "Bebop2_16g_1kdps_range_0100":
        "2ce56681739d7e3f988b27fd146f3a2462b311c0f0946246677b731613036c74",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "padre"
SENSOR = "B"  # the accelerometer by propeller B, which is the damaged one in 0100
FAULTS = {"0": "no fault", "1": "chipped edge", "2": "bent tip"}
G_TO_MPS2 = 9.80665


def propeller_faults(recording_id):
    """Decode the last four digits of a PADRE ID: one fault digit for each propeller A to D."""
    return {propeller: FAULTS[digit] for propeller, digit in zip("ABCD", recording_id[-4:])}


def imported_path(recording_id):
    return DATA_DIR / f"{recording_id}_sensor_{SENSOR}.csv"


def fetch(recording_id, sha256=None):
    """Return the path of the untouched PADRE file, downloading it if it is not there yet."""
    path = DATA_DIR / "source" / f"{recording_id}.csv"
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(SOURCE_URL.format(recording_id), timeout=60) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != (sha256 or SHA256[recording_id]):
        raise ValueError(f"{path}: contents differ from the pinned PADRE file. "
                         "If the file exists, delete it and run again.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")  # so an interrupted write is never reused
        unfinished.write_bytes(content)
        unfinished.replace(path)
    return path


def convert(source, destination):
    """Keep one accelerometer, change g to m/s^2, and add the time column PADRE lacks."""
    with open(source, newline="", encoding="utf-8") as src, \
            open(destination, "w", newline="\n", encoding="utf-8") as dst:
        dst.write(",".join(COLUMNS) + "\n")
        for i, row in enumerate(csv.DictReader(src)):
            accel = [float(row[f"{SENSOR}_a{axis}"]) * G_TO_MPS2 for axis in "XYZ"]
            dst.write(f"{i / SAMPLE_RATE_HZ:.3f}," + ",".join(f"{a:.4f}" for a in accel) + "\n")


if __name__ == "__main__":
    for recording_id in SHA256:
        output = imported_path(recording_id)
        convert(fetch(recording_id), output)
        samples = len(load_recording(output)["t_s"])
        print(f"{recording_id}: {samples} samples, "
              f"propeller {SENSOR}: {propeller_faults(recording_id)[SENSOR]}")
        print(f"  wrote {output}")
