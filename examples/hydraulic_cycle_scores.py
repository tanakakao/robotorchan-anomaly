"""Score cycles from an original UCI hydraulic ZIP as rows of a table."""

import argparse
import csv
import sys
from zipfile import ZipFile

import numpy as np

from robotorchan_anomaly import RankCalibrator, gaussian_innovation_scores

COMPONENTS = ("cooler", "valve", "pump", "accumulator")
NORMAL = np.array([100, 100, 0, 130])


def score_cycles(path):
    with ZipFile(path) as archive:
        with archive.open("profile.txt") as source:
            profile = np.loadtxt(source, dtype=int)
        channels = []
        for file in ("PS1.txt", "FS1.txt", "TS1.txt"):
            with archive.open(file) as source:
                channels.append(
                    np.fromiter(
                        (np.fromstring(row, sep="\t").mean() for row in source), dtype=float
                    )
                )
    x = np.column_stack(channels)
    if len(x) != len(profile) or not np.isfinite(x).all():
        raise ValueError("Sensor files must be finite and align with profile.txt")

    stable = profile[:, 4] == 0
    changes = profile[:, :4] != NORMAL
    changed = changes.sum(axis=1)
    healthy = stable & (changed == 0)
    normal_rows = np.flatnonzero(healthy)
    if len(normal_rows) != 10:
        raise ValueError("Expected 10 stable healthy cycles in the original UCI archive")
    train, calibration = np.split(normal_rows, 2)
    mean = x[train].mean(axis=0)
    # Shrink 25% toward a diagonal covariance due to the tiny reference set.
    sample = np.cov(x[train], rowvar=False)
    covariance = 0.75 * sample + 0.25 * np.diag(sample.diagonal())
    scores = gaussian_innovation_scores(
        x, mean=np.broadcast_to(mean, x.shape), covariance=covariance
    ).nis
    rank = RankCalibrator(alpha=0.05, score_id="cycle-nis", profile_id="uci-hydraulic")
    ranks = rank.fit(scores[calibration]).p_values(scores)

    groups = [("normal-calibration", "-", np.isin(np.arange(len(x)), calibration))]
    for i, name in enumerate(COMPONENTS):
        single_fault = stable & (changed == 1) & changes[:, i]
        for level in np.unique(profile[single_fault, i]):
            groups.append((name, str(level), single_fault & (profile[:, i] == level)))
    return [
        (
            name,
            level,
            int(mask.sum()),
            float(np.median(scores[mask])),
            float(np.median(ranks[mask])),
        )
        for name, level, mask in groups
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", help="Original UCI hydraulic data archive")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("profile_component", "level", "cycles", "median_nis", "median_rank"))
    writer.writerows(score_cycles(args.zip))
