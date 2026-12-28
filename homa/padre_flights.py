"""Which PADRE Bebop 2 flights exist, what they are labelled, and how they are split.

Run from the project folder to print the inventory and the split:
    py -m homa.padre_flights

The unit of the split is one flight. The same flight appears in PADRE as raw,
range, normalized, FFT and other files, and as four sensors. All of those belong
to one flight and must stay on one side.
"""
import hashlib
import re

# The last four digits of a recording ID give the fault on propellers A, B, C and D.
FAULT_NAMES = {"0": "no fault", "1": "chipped edge", "2": "bent tip",
               "3": "cut off tip", "4": "bent tip and cut off tip"}

# The 20 flights with files in Parrot_Bebop_2/Range_data, and each file's SHA-256.
RANGE_FLIGHTS = {
    "0000": "21c1869e7bc5624f774b5c852b6f15bc8e56acb786598b52e3ab872d691bfff7",
    "0001": "292393f9d404b36cdacb1f1bd695b706e2b3bc2ffb158aa22297537bb3570f01",
    "0002": "994c6dbee56c81c0d267fac482fe074aa273947637c86d1b41f1a905040a30f3",
    "0010": "7ab22e6e0cb4fb686c791dfdea848e18594169cb54181ab588bfb6fabfef0569",
    "0020": "71f25267449b0867add9dda32074ad1fe6972225b4e57319c9f02b060d5e8b52",
    "0022": "57d2640d646c9ce4af9a9637d4a5a97a707b7bcdd505f4bbcfa571adf9501ee1",
    "0100": "2ce56681739d7e3f988b27fd146f3a2462b311c0f0946246677b731613036c74",
    "0102": "e8c216672de242b468c50f90cda0a7e7a46f70d08e34903e2fff24d47e38eeb4",
    "0120": "f60d919e774b942f5914aa174de98f0779e546fb4a5a2783f4bfbbb63e093163",
    "0122": "837888549de10ef2ca137e10282aa197f6de65f6b669bf8e497348c392f3a905",
    "0200": "fbf9369b2c57411572441c7dcf29fe068f247304ef8b286e2b781cf895cf9b8b",
    "1000": "28c9bcbc4671ff7288de7d3e937a2d980b48d29638e00c663baa37a92000a8d4",
    "1002": "1bec14768187ff5e15ad495774692487988c99b7e7160da960fa473690e9fdd4",
    "1020": "26b534ea26eeaab2f2ea67d10f928b21813638205238154eeb1ad3639a7b8b1c",
    "1022": "26104a08eb97635db8d4f8d71d05998e8a302c8e3e30448ac9867546a33584e0",
    "1100": "e0ca9c32b88241066ec821d852b5dfb85a528bb2bb5e2ae06a0ea41eba0cc754",
    "1102": "2111700093eb2965003accbcd7ae61e958467110459fa467be63f6a9a199bca2",
    "1120": "a8b4b99251d414bc2e01e45461a3b3a04716c116d8972189a8a5738e3f468ef7",
    "1122": "74e473096e2e09e2e184c65373f737bfe8dd76880aa93f9901c8d382396fd5a4",
    "2000": "a6ea9635349011b6ccf0a0ba5b32b34f3dfc727e3bb6abc73ae228cf826ea81d",
}

# Flights that only have a file in Raw_data (hexadecimal register values).
RAW_ONLY_FLIGHTS = ["0003", "0004", "0030", "0040", "0300", "0400", "3000", "4000"]


def range_name(code):
    return f"Bebop2_16g_1kdps_range_{code}"


def flight_id(name):
    """Map any Bebop 2 file name, whatever its processing or sensor, to its flight."""
    match = re.fullmatch(r"Bebop2_.*_(\d{4})(?:_sensor_[A-D])?(?:\.csv)?", name)
    if not match or set(match.group(1)) - set(FAULT_NAMES):
        raise ValueError(f"not a PADRE Bebop 2 recording name: {name}")
    return f"Bebop2_{match.group(1)}"


def label(code):
    return "healthy" if code == "0000" else "faulty"


def exploratory_split():
    """Return {fault code: "train" or "test"} for the 20 Range_data flights.

    PADRE has one healthy Bebop 2 flight, so this cannot be a validation split.
    That flight goes to training, because all three detectors need healthy
    data to fit or tune. Faulty flights are grouped by how many propellers are
    damaged, and half of each group (rounded down) goes to test. The order within
    a group comes from a hash of the code, so it is fixed and not hand-picked.
    """
    split = {"0000": "train"}
    for damaged in (1, 2, 3, 4):
        group = sorted((c for c in RANGE_FLIGHTS if sum(d != "0" for d in c) == damaged),
                       key=lambda c: hashlib.sha256(c.encode()).hexdigest())
        for position, code in enumerate(group):
            split[code] = "test" if position < len(group) // 2 else "train"
    return split


def check_no_leakage(assignments):
    """Raise if one flight is on both sides. Takes (recording name, side) pairs."""
    sides = {}
    for name, side in assignments:
        flight = flight_id(name)
        if sides.setdefault(flight, side) != side:
            raise ValueError(f"{flight} is in both {sides[flight]} and {side}")


def class_counts(split):
    counts = {side: {"healthy": 0, "faulty": 0} for side in ("train", "test")}
    for code, side in split.items():
        counts[side][label(code)] += 1
    return counts


def validation_gate_open(split):
    """True while either side lacks a healthy flight, so the benchmark cannot be validated."""
    return any(side["healthy"] == 0 for side in class_counts(split).values())


def main():
    split = exploratory_split()
    check_no_leakage((range_name(code), side) for code, side in split.items())
    print("flight        propellers A, B, C, D                 split")
    for code in sorted([*RANGE_FLIGHTS, *RAW_ONLY_FLIGHTS]):
        faults = ", ".join(FAULT_NAMES[d] for d in code)
        print(f"Bebop2_{code}  {faults:<54} {split.get(code, 'not used (raw file only)')}")
    print("flights per class:", class_counts(split))
    if validation_gate_open(split):
        print("VALIDATION GATE OPEN: no healthy flight on the test side. This split is "
              "exploratory and cannot measure false alarms.")


if __name__ == "__main__":
    main()
