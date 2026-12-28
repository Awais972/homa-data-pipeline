"""Download, check and read the Carnegie Mellon DJI Matrice 100 energy data set.

Source (open access, CC BY 4.0):
    Rodrigues, T. A., Patrikar, J., Choudhry, A., Feldgoise, J., Arcot, V., Gahlaut, A.,
    Lau, S., Moon, B., Wagner, B., Matthews, H. S., Scherer, S., Samaras, C. (2021)
    "In-flight positional and energy use data set of a DJI Matrice 100 quadcopter for
    small package delivery", Scientific Data 8, 155. https://doi.org/10.1038/s41597-021-00930-x
    Data: https://doi.org/10.1184/R1/12683453.v1 (Carnegie Mellon KiltHub, same files on Figshare).

The raw files are about 107 MB, so they are never committed. `ensure_dataset` fetches them
into the git-ignored data/ folder and checks each file's MD5 against the value Figshare
published, so a changed or damaged download stops the analysis instead of giving odd numbers.

    py -m homa.payload_data          # download (if needed) and print what is there
"""
import csv
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

DATASET_DOI = "10.1184/R1/12683453.v1"
PAPER_DOI = "10.1038/s41597-021-00930-x"
LICENCE = "CC BY 4.0"

DEFAULT_FOLDER = Path(__file__).resolve().parent.parent / "data" / "cmu_m100"

# name -> (download address, MD5 published by Figshare for this version)
FILES = {
    "parameters.csv": ("https://ndownloader.figshare.com/files/26385034", "7daa897a1af7847b592ccb7a459477ee"),
    "README.txt": ("https://ndownloader.figshare.com/files/26405786", "af6afbb550286df945c9ecaf4c5f72a4"),
    "flights.csv": ("https://ndownloader.figshare.com/files/26385151", "93630afc334df8a4eafe4fd87e3c253f"),
}

# The columns this study reads from flights.csv (the file has 28).
SAMPLE_COLUMNS = ("flight", "time", "wind_speed", "battery_voltage", "battery_current",
                  "position_z", "velocity_x", "velocity_y")


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_dataset(folder=DEFAULT_FOLDER):
    """Download any missing file and check every file's MD5. Returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = folder / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(request, timeout=120) as reply, open(path, "wb") as out:
                while block := reply.read(1 << 20):
                    out.write(block)
        found = md5_of(path)
        if found != expected:
            raise ValueError(f"{name}: MD5 {found} does not match the published {expected}; delete it and retry")
    return folder


def load_parameters(folder=DEFAULT_FOLDER):
    """One dict per flight from parameters.csv (the authors' own log of the settings).

    altitude is None for the idle flights (0) and for route R7, which changes altitude
    mid-flight ("25-50-100-25"); those are not used for cruise comparisons.
    """
    flights = []
    with open(Path(folder) / "parameters.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                altitude = float(row["altitude"])
            except ValueError:
                altitude = None
            flights.append({"flight": int(row["flight"]), "speed_mps": float(row["speed"]),
                            "payload_g": float(row["payload"]), "altitude_m": altitude,
                            "date": row["date"], "local_time": row["local_time"], "route": row["route"]})
    return flights


def load_samples(folder=DEFAULT_FOLDER):
    """Read flights.csv into {flight number: {column: numpy array}} (only SAMPLE_COLUMNS)."""
    path = Path(folder) / "flights.csv"
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    wanted = [header.index(name) for name in SAMPLE_COLUMNS]
    table = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=wanted)
    flight_numbers = table[:, 0].astype(int)
    samples = {}
    for number in np.unique(flight_numbers):
        rows = table[flight_numbers == number]
        samples[int(number)] = {name: rows[:, k] for k, name in enumerate(SAMPLE_COLUMNS)}
    return samples


if __name__ == "__main__":
    where = ensure_dataset()
    print("data folder:", where)
    for name, (_, md5) in FILES.items():
        print(f"  {name:15s} {(where / name).stat().st_size / 1e6:7.1f} MB   MD5 ok ({md5})")
    print(len(load_parameters(where)), "flights listed in parameters.csv")
