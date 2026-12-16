from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pytest

pytest.importorskip("sklearn")

from benchmarks import datasets, run


def test_operating_point_checks_each_candidate_even_when_event_rates_are_nonmonotonic():
    entries = [
        (0.005, {"rate": 0.2, "recall": 0.5}),
        (0.01, {"rate": 0.8, "recall": 0.9}),
        (0.02, {"rate": 0.4, "recall": 0.7}),
    ]
    assert run._choose(entries, "rate", 0.5)[0] == 0.02
    assert run._choose(entries, "rate", 0.1) == (None, None)


def test_secom_hash_rejection_and_synthetic_time_exposure(tmp_path):
    archive = tmp_path / "secom.zip"
    archive.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="SHA-256"):
        datasets.load_secom(archive)

    stream = datasets.synthetic_stream(np.random.default_rng(29), shifted=True)
    assert len(stream.y) == 480
    assert np.count_nonzero(stream.fault) == 72
    assert np.count_nonzero(stream.support == "out_of_support") == 143
    assert sum(interval.end - interval.start for interval in stream.normal_intervals) == 408 * 60
    assert np.isnan(stream.y).sum() == 8


def test_secom_orders_labels_and_rejects_a_cut_through_equal_times(tmp_path, monkeypatch):
    archive = tmp_path / "secom.zip"
    lines = [
        '-1 "19/07/2008 11:55:00"',
        '1 "19/07/2008 11:55:00"',
        '-1 "19/07/2008 12:55:00"',
    ]
    # Preserve the public feature shape and exercise the guard with a substituted fixture.
    row = " ".join(["0"] * 590)
    with ZipFile(archive, "w") as output:
        output.writestr("secom.data", "\n".join([row] * 1567))
        output.writestr(
            "secom_labels.data", "\n".join([lines[0]] * 783 + [lines[1]] + [lines[2]] * 783)
        )
    monkeypatch.setattr(datasets, "SECOM_SHA256", sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="identical timestamps"):
        datasets.load_secom(archive)
