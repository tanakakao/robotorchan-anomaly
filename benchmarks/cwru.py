"""Convert locally downloaded CWRU MATLAB files to a vibration manifest."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def convert(rows, source, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    seen = set()
    for row in rows:
        path = source / row["file"]
        raw = sha256(path.read_bytes()).hexdigest()
        if raw in seen:
            raise ValueError("Duplicate source recording.")
        seen.add(raw)
        data = loadmat(path)
        keys = [
            key for key in data
            if re.fullmatch(r"x?\d*[_\s]*de[_\s]*time", key.strip(), re.IGNORECASE)
        ]
        if "channel" in row:
            keys = [key for key in keys if key == row["channel"]]
        if len(keys) != 1:
            available = sorted(key for key in data if not key.startswith("__"))
            raise ValueError(
                f"Expected exactly one drive-end channel in {path.name}; keys={available}"
            )
        wave = np.asarray(data[keys[0]], dtype=float).reshape(-1)
        rate = row["sample_rate"]
        if rate not in (12000, 48000):
            raise ValueError("Specify the original sampling rate explicitly.")
        if rate == 48000:
            from scipy.signal import resample_poly

            wave = resample_poly(wave, 1, 4)
        target = output / f"{raw}.npy"
        np.save(target, wave, allow_pickle=False)
        manifest.append({
            **row,
            "path": target.name,
            "sample_rate": 12000,
            "original_sample_rate": rate,
            "source_sha256": raw,
            "sha256": sha256(target.read_bytes()).hexdigest(),
            "channel": keys[0],
        })
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(convert(json.loads(args.spec.read_text()), args.source, args.output))


if __name__ == "__main__":
    main()
