"""Download CWRU recordings from official table links and evaluate a fixed split."""

import argparse
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

from .cwru import convert
from .vibration import evaluate

BASE = "https://engineering.case.edu/bearingdatacenter/"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = {}
        self.href = None
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs).get("href")
            self.parts = []

    def handle_data(self, data):
        if self.href:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links["".join(self.parts).strip()] = self.href
            self.href = None


def acquire(root):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for page, names in (
        ("normal-baseline-data", [f"Normal_{i}" for i in range(4)]),
        ("12k-drive-end-bearing-fault-data",
         [f"{kind}{size}_{load}" for kind in ("IR", "B")
          for size in ("007", "014", "021") for load in range(4)]),
    ):
        url = BASE + page
        parser = Links()
        with urlopen(url, timeout=60) as response:
            parser.feed(response.read().decode("utf-8"))
        for name in names:
            link = urljoin(url, parser.links[name])
            path = root / f"{name}.mat"
            if not path.exists():
                with urlopen(link, timeout=60) as response:
                    path.write_bytes(response.read())
            normal = name.startswith("Normal")
            load = int(name[-1])
            split = ("fit" if load < 2 else "calibration" if load == 2 else "test")
            row = {
                "file": path.name, "source_url": link, "sample_rate": 48000 if normal else 12000,
                "split": split if normal else "test", "fault": not normal, "load_hp": load,
            }
            if normal:
                row["channel"] = f"X{97 + load:03d}_DE_time"
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gp", action="store_true")
    args = parser.parse_args()
    source = args.output / "raw"
    rows = acquire(source)
    manifest = convert(rows, source, args.output / "converted")
    records = json.loads(manifest.read_text())
    result = {}
    for held_out in range(4):
        calibration = (held_out - 1) % 4
        fold = []
        for row in records:
            load = row["load_hp"]
            if row["fault"] and load != held_out:
                continue
            split = "test" if load == held_out else "calibration" if load == calibration else "fit"
            fold.append(dict(row, split=split, nominal_rpm=(1797, 1772, 1750, 1730)[load]))
        result[str(held_out)] = evaluate(fold, manifest.parent, include_gp=args.gp)
        result[f"{held_out}_physical"] = evaluate(
            fold, manifest.parent, include_gp=args.gp, physical_features=True
        )
    (args.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
