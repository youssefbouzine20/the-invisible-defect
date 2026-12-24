"""Recompute all 15 categories from frozen predictions and compare the six published tables."""

import json
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from .compare import CATEGORIES, RUNS, compare, digest, publish


ORIGINAL = Path("outputs/comparison/all15")
TABLES = {
    "image_metrics": 75,
    "pixel_metrics": 60,
    "macro": 5,
    "per_image": 8625,
    "by_defect": 365,
    "by_size": 170,
}


def read_protocol(folder):
    return json.loads((folder / "protocol.json").read_text(encoding="utf-8"))


def check_inputs(protocol):
    paths = [Path("splits") / f"{cat}.json" for cat in CATEGORIES]
    for run, _ in RUNS.values():
        paths.extend(Path("outputs") / run / name for name in ("predictions.csv", "run.json"))
    expected = protocol["sha256"]
    if len(paths) != 23 or set(expected) != {p.as_posix() for p in paths}:
        raise ValueError("Unexpected list of comparison inputs")
    for path in paths:
        if digest(path) != expected[path.as_posix()]:
            raise ValueError(f"Changed input: {path}")
    print("23 input hashes agree.", flush=True)


def compare_table(folder, name, count):
    filename = f"{name}.csv"
    saved = pd.read_csv(ORIGINAL / filename, float_precision="round_trip")
    repeat = pd.read_csv(folder / filename, float_precision="round_trip")
    if len(saved) != count or len(repeat) != count:
        raise ValueError(f"{filename}: expected {count} rows in each table")
    for column in ("score", "threshold", "alert", "sample_id", "peak_hit", "size_band"):
        if column in saved:
            pd.testing.assert_series_equal(saved[column], repeat[column], check_exact=True)
    pd.testing.assert_frame_equal(saved, repeat, check_exact=False, rtol=1e-10, atol=1e-12)
    print(f"{filename}: {count:,} rows agree.", flush=True)


def main():
    protocol = read_protocol(ORIGINAL)
    check_inputs(protocol)
    target = Path(mkdtemp(prefix="review-", dir="outputs")) / "comparison"
    print(f"New result folder: {target}", flush=True)
    tables, sources = compare()
    publish(target, tables, sources)
    if read_protocol(target) != protocol:
        raise ValueError("The new comparison protocol differs from the original")
    for name, count in TABLES.items():
        compare_table(target, name, count)
    print("PASS - all 6 tables agree with the original comparison.")


if __name__ == "__main__":
    main()
