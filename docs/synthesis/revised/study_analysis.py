"""Reproduce Table 7 and redraw Figures 4 and 7 of the 72-page report.

From the repository root, using requirements.txt:
    python docs/synthesis/revised/study_analysis.py
    python docs/synthesis/revised/study_analysis.py --out path/to/a/new/folder

The default creates a unique folder under outputs/_local. Inputs and the
reference CSV beside this script are read only. Image AUROC differences and
intervals are in percentage points. The percentile intervals condition on the
observed categories and trained models. They exclude refitting uncertainty.
"""
import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "outputs/comparison/all15"
CSV_NAME = "paired-intervals.csv"
MODELS = ["CAE Reference", "CAE Adjusted", "VAE Raw", "VAE Adjusted", "PatchCore"]
PAIRS = [(4, 3), (3, 2), (1, 0), (3, 1)]
N = 5000
SEED = 42


def rows(name):
    with (BASE / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def observations():
    groups, areas = {}, {}
    for row in rows("per_image.csv"):
        cat, sid, model = row["category"], row["sample_id"], row["model"]
        scores = groups.setdefault(cat, {}).setdefault(sid, {})
        if model in scores or model not in MODELS or sid.split("/")[2] != row["defect"]:
            raise ValueError((sid, model))
        if not sid.startswith(f"{cat}/test/"):
            raise ValueError(sid)
        scores[model] = float(row["score"])
        if row["defect"] != "good":
            area = float(row["mask_fraction"])
            if not 0 < area <= 1 or areas.setdefault(sid, area) != area:
                raise ValueError(f"Inconsistent annotation area for {sid}")
    if len(groups) != 15 or sum(map(len, groups.values())) != 1725 or len(areas) != 1258:
        raise ValueError("Incomplete test set")
    return groups, {c: 100 * np.array([areas[s] for s in sorted(g) if s in areas])
                    for c, g in groups.items()}


def compare(group, rng):
    # Each column represents a model, with all predictions aligned by image ID.
    def subset(normal):
        result = np.array([[group[sid][m] for m in MODELS]
                           for sid in sorted(group) if ("/good/" in sid) == normal])
        if not len(result) or not np.isfinite(result).all():
            raise ValueError("Missing class or invalid scores")
        return result

    def weights(n):
        # Multiplicities of n images drawn uniformly with replacement.
        return rng.multinomial(n, [1 / n] * n, size=N) / n

    # Fix the random stream order, drawing defective images before healthy ones.
    pos, neg = subset(False), subset(True)
    wp, wn = weights(len(pos)), weights(len(neg))
    # Pairwise AUROC, giving half credit to ties. Same draws for all models.
    a, b = pos[:, None, :], neg[None, :, :]
    wins = (a > b).astype(float) + 0.5 * (a == b)
    samples = np.column_stack([((wp @ w) * wn).sum(axis=1)
                               for w in wins.transpose(2, 0, 1)])
    return wins.mean(axis=(0, 1)), samples


def intervals(groups):
    rng = np.random.default_rng(SEED)
    records = list(rows("image_metrics.csv"))
    metrics = {(r["category"], r["model"]): float(r["image_auroc"]) for r in records}
    if len(records) != 75 or len(metrics) != 75:
        raise ValueError("Expected 75 distinct category/model rows")
    results = {}
    for cat, group in sorted(groups.items()):
        point, draws = compare(group, rng)
        np.testing.assert_allclose(point, [metrics[cat, m] for m in MODELS],
                                   atol=1e-12, rtol=0, err_msg=cat)
        results[cat] = point, draws
    # Average across categories within each replicate before taking percentiles.
    macro = tuple(np.mean(x, axis=0) for x in zip(*results.values()))
    for cat, (point, draws) in {"macro": macro, **results}.items():
        for i, j in PAIRS:
            diff = 100 * (point[i] - point[j])
            lo, hi = np.percentile(100 * (draws[:, i] - draws[:, j]), [2.5, 97.5])
            yield [cat, MODELS[i], MODELS[j], diff, lo, hi, N, SEED]


def check_reference(values):
    reference = HERE / CSV_NAME
    if reference.exists():
        with reference.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            for actual, saved in zip(values, reader, strict=True):
                if actual[:3] != saved[:3] or list(map(str, actual[6:])) != saved[6:]:
                    raise ValueError(f"Unexpected comparison in {saved}")
                np.testing.assert_allclose(actual[3:6], list(map(float, saved[3:6])),
                                           rtol=0, atol=1e-9)


def figures(out, areas, values):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter

    def panel(labels):
        fig = Figure(figsize=(7.6, 4.2), layout="constrained")
        ax = fig.subplots()
        ax.set_yticks(range(len(labels)), [c.replace("_", " ").capitalize() for c in labels])
        ax.tick_params(axis="both", length=0, labelsize=9, colors="#203951")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dbe3eb", linewidth=0.6)
        return fig, ax

    # One marker per defective image. Jitter uses an independent random stream.
    rng = np.random.default_rng(SEED)
    cats = sorted(areas, key=lambda c: np.median(areas[c]))
    fig, ax = panel(cats)
    for y, cat in enumerate(cats):
        x = areas[cat]
        ax.scatter(x, y + rng.uniform(-.28, .28, len(x)), s=4, alpha=.45,
                   color="#008989", edgecolors="none")
        ax.scatter(np.median(x), y, marker="D", s=20, color="#182f48")
    ax.set_xscale("log")
    ax.set_xlim(min(.01, min(x.min() for x in areas.values())), 100)
    ax.xaxis.set_major_locator(FixedLocator([.01, .1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    ax.set_xlabel("Annotated fraction of the original frame (log scale)", fontsize=10)
    fig.savefig(out / "defect-area.pdf", metadata={"CreationDate": None})

    pairs = sorted((r for r in values if r[1:3] == ["PatchCore", "VAE Adjusted"]),
                   key=lambda r: r[3])
    fig, ax = panel([r[0] for r in pairs])
    ax.axvline(0, color="#284968", linestyle="--", linewidth=1)
    for y, (cat, _, _, point, low, high, *_) in enumerate(pairs):
        color = "#b54818" if cat == "macro" else "#007e7c"
        ax.hlines(y, low, high, linewidth=1.3, color=color)
        ax.scatter(point, y, color=color, s=17, zorder=3)
    ax.set_xlabel("Image AUROC difference in percentage points   ·   PatchCore minus adjusted VAE",
                  fontsize=9)
    fig.savefig(out / "paired-auroc.pdf", metadata={"CreationDate": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for the CSV and plots")
    args = parser.parse_args()
    groups, areas = observations()
    values = list(intervals(groups))
    check_reference(values)
    out = args.out
    if out is None:
        parent = ROOT / "outputs/_local"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=parent, prefix="study-"))
    else:
        out.mkdir(parents=True, exist_ok=False)
    with (out / CSV_NAME).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["category", "first", "second", "difference_pp",
                         "low95_pp", "high95_pp", "resamples", "seed"])
        writer.writerows(values)
    figures(out, areas, values)
    print("75 AUROCs verified. Defect area P10, median and P90 (%)",
          np.percentile(np.concatenate(list(areas.values())), [10, 50, 90]))
    for _, first, second, point, low, high, *_ in values[:4]:
        print(f"{first} minus {second}   {point:+.2f} pp   [{low:.2f}, {high:.2f}]")
    print("Saved to", out)


if __name__ == "__main__":
    main()
