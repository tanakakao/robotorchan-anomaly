"""Fixed synthetic streams and the chronological SECOM split."""

import itertools
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

from robotorchan_anomaly import TimeInterval

CORE_SHA = "4b4be1857db9450dbc3761a72205c5848c6ce1af"
SECOM_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
SECOM_SHA256 = "eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e"
SECOM_CUTS = (0, 783, 1018, 1253, 1567)
REFERENCE_SEEDS = (13, 29, 47, 71, 89, 101, 113, 127, 151, 173)
TICK_SECONDS = 60
RANGES = ((72, 96), (200, 224), (356, 380))
TRAIN_LOWER = np.array([0.18, 0.20])
TRAIN_UPPER = np.array([0.74, 0.80])


@dataclass(frozen=True)
class Stream:
    x: NDArray
    y: NDArray
    fault: NDArray
    support: NDArray
    normal_intervals: tuple[TimeInterval, ...]
    fault_intervals: tuple[TimeInterval, ...]


def mean_response(x):
    speed, load = x.T
    return 0.35 + 2.35 * speed**2 + 0.55 * load + 0.23 * np.sin(7 * speed)


def synthetic_reference(rng, size):
    x = rng.uniform(TRAIN_LOWER, TRAIN_UPPER, size=(size, 2))
    return x, mean_response(x) + rng.normal(0, 0.10, size)


def synthetic_stream(rng, *, shifted):
    x, y = synthetic_reference(rng, 480)
    time = np.arange(len(x))
    x[:, 0] = 0.46 + 0.28 * np.sin(2 * np.pi * time / 96 + rng.uniform(0, 2 * np.pi))
    if shifted:
        x[116:185, 0] = 0.92
        x[328:402, 0] = 0.94
    y = mean_response(x) + rng.normal(0, 0.10, size=len(x))
    fault = np.zeros(len(x), dtype=bool)
    for (start, end), shift in zip(RANGES, (0.34, -0.42, 0.45), strict=True):
        y[start:end] += shift
        fault[start:end] = True
    y[56:60] = np.nan
    y[206:210] = np.nan
    supported = ((x >= TRAIN_LOWER) & (x <= TRAIN_UPPER)).all(axis=1)
    bounds = [0, *(edge for interval in RANGES for edge in interval), len(x)]
    intervals = [
        TimeInterval(a * TICK_SECONDS, b * TICK_SECONDS) for a, b in itertools.pairwise(bounds)
    ]
    return Stream(
        x,
        y,
        fault,
        np.where(supported, "in_support", "out_of_support"),
        tuple(intervals[::2]),
        tuple(intervals[1::2]),
    )


def load_secom(archive: Path):
    payload = archive.read_bytes()
    if sha256(payload).hexdigest() != SECOM_SHA256:
        raise ValueError("SECOM archive SHA-256 does not match the fixed dataset version.")
    with ZipFile(archive) as dataset:
        with dataset.open("secom.data") as samples:
            x = np.loadtxt(samples)
        with dataset.open("secom_labels.data") as labels:
            lines = labels.read().decode("utf-8").splitlines()
    dates = [datetime.strptime(line.split('"')[1], "%d/%m/%Y %H:%M:%S") for line in lines]
    if x.shape != (1567, 590) or len(lines) != len(x):
        raise ValueError("SECOM features and labels must align.")
    raw = np.array([int(line.split()[0]) for line in lines])
    if not np.isin(raw, [-1, 1]).all():
        raise ValueError("Unexpected SECOM quality labels.")
    order = sorted(range(len(dates)), key=dates.__getitem__)
    if any(dates[order[cut - 1]] >= dates[order[cut]] for cut in SECOM_CUTS[1:-1]):
        raise ValueError("A SECOM split boundary separates identical timestamps.")
    x, y = x[order], raw[order] == 1
    return tuple((x[a:b], y[a:b]) for a, b in itertools.pairwise(SECOM_CUTS))


def download_secom(path: Path) -> None:
    """Fetch the pinned public archive into a caller-controlled output directory."""
    if path.exists():
        return
    with urlopen(SECOM_URL, timeout=45) as response:
        payload = response.read()
    if sha256(payload).hexdigest() != SECOM_SHA256:
        raise ValueError("Downloaded SECOM data does not match the fixed SHA-256.")
    path.write_bytes(payload)
