"""Draw VAE diagnostics and reconstruct category counts from the saved exports."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs"
RUNS = ("CAE Reference", "CAE Adjusted", "VAE Raw", "VAE Adjusted", "PatchCore")


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_ecdf(metrics):
    scores = rows("vae/run-all15/predictions.csv")
    pdf = Canvas(str(HERE / "figures/normal_scores.pdf"), pagesize=(512, 213), invariant=1)
    pdf.setTitle("Normal VAE scores at the original thresholds")
    ink, blue, orange = "#192e44", "#126091", "#ad4216"

    def label(x, y, text, size=10, align="center", bold=False):
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.setFillColor(ink)
        func = {"center": pdf.drawCentredString, "left": pdf.drawString, "right": pdf.drawRightString}
        func[align](x, y, text)

    def line(x, y, x2, y2, color, width=1):
        pdf.setLineWidth(width)
        pdf.setStrokeColor(color)
        pdf.line(x, y, x2, y2)

    for i, (cat, low, step) in enumerate([("leather", .15, .05), ("carpet", .2, .15)]):
        x = 36 + i * 256
        y = 38
        metric = metrics[cat, "VAE Raw"]
        cutoff = float(metric["threshold"])
        groups = [sorted(float(r["anomaly_score"]) for r in scores
                         if r["category"] == cat and r["split"] == split and r["label"] == "0")
                  for split in ("validation", "test")]
        assert len(groups[0]) == int(metric["n_validation"])
        assert abs(groups[0][int(metric["rank"]) - 1] - cutoff) < 1e-10
        assert sum(s > cutoff for s in groups[1]) == int(metric["false_positives"])
        assert len(groups[1]) == int(metric["false_positives"]) + int(metric["true_negatives"])
        label(x, 196, cat.title(), 12, "left", True)
        label(x + 203, 196, f"Cutoff {cutoff:.4f}", 10, "right")
        for tick in range(5):
            v = y + tick * 35
            line(x, v, x+203, v, "#d1dae1", .55)
            label(x-5, v-3, f"{tick*25}%", 9, "right")
        high = low + 5*step
        while max(map(max, groups)) > high:
            high += step
        while min(map(min, groups)) < low:
            low -= step

        def xpos(s):
            return x + 203*(s-low)/(high-low)

        for tick in range(round((high-low)/step)+1):
            val = low + tick*step
            label(xpos(val), y-13, f"{val:.2f}", 9)
        for sample, color in zip(groups, [blue, orange]):
            path = pdf.beginPath()
            path.moveTo(x, y)
            for j, s in enumerate(sample):
                path.lineTo(xpos(s), y + 140*j/len(sample))
                path.lineTo(xpos(s), y + 140*(j+1)/len(sample))
            path.lineTo(x+203, y+140)
            pdf.setLineWidth(1.55)
            pdf.setStrokeColor(color)
            pdf.drawPath(path)
        pdf.setDash(3, 2)
        line(xpos(cutoff), y, xpos(cutoff), y+142, ink)
        pdf.setDash()
    for x, color, title in [(95, blue, "Normal validation"), (233, orange, "Normal test")]:
        line(x, 8, x+20, 8, color, 2)
        label(x+26, 5, title, 10, "left")
    pdf.setDash(3, 2)
    line(348, 8, 368, 8, ink)
    label(374, 5, "Fixed cutoff", 10, "left")
    pdf.save()


def draw_vae_groups():
    """Compare raw image and resized-mask pixel AUROC from the same VAE export."""
    import json

    records = json.loads((OUT / "vae/run-all15/run.json").read_text(encoding="utf-8"))["per_category"]
    assert len({r["category"] for r in records}) == len(records) == 15
    pdf = Canvas(str(HERE / "figures/vae_groups.pdf"), pagesize=(516, 264), invariant=1)
    pdf.setTitle("ConvVAE ranking of images and pixels by product")
    ink, blue, red = "#192e44", "#126091", "#ad4216"

    def text(x, y, value, bold=False, color=ink):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", 10)
        pdf.drawString(x, y, value)

    def xpos(v):
        return 104 + (v - 30) * 4.35

    def mark(x, y, image):
        pdf.setFillColor(blue if image else red)
        if image:
            pdf.circle(x, y, 3.2, stroke=0, fill=1)
        else:
            pdf.rect(x-2.8, y-2.8, 5.6, 5.6, stroke=0, fill=1)

    text(2, 252, "AUROC (%)", True)
    for x, image, name in [(153, True, "Image (raw score)"), (281, False, "Pixel (resized mask)")]:
        mark(x, 255, image)
        text(x+9, 252, name)
    text(438, 234, "Image", True, blue)
    text(485, 234, "Pixel", True, red)
    for tick in range(30, 101, 10):
        x = xpos(tick)
        text(x-(8 if tick == 100 else 5), 234, str(tick))
        pdf.setStrokeColor("#dbe2ea")
        pdf.setLineWidth(.55)
        pdf.line(x, 4, x, 229)
    for group, start, count in [("object", 218, 10), ("texture", 64, 5)]:
        items = sorted((r for r in records if r["group"] == group), key=lambda r: r["category"])
        assert len(items) == count
        text(2, start+14, group.title()+"s", True)
        for i, r in enumerate(items):
            y = start - 14*i
            text(2, y-3, r["category"].replace("_", " ").capitalize())
            a, b = r["image_auroc"], r["pixel_auroc"]
            assert 30 <= min(a, b) <= max(a, b) <= 100
            pdf.setStrokeColor("#95a5b4")
            pdf.setLineWidth(1.2)
            pdf.line(xpos(a), y, xpos(b), y)
            mark(xpos(a), y, True)
            mark(xpos(b), y, False)
            text(440, y-3, f"{a:.1f}", color=blue)
            text(485, y-3, f"{b:.1f}", color=red)
    pdf.save()


def paired_rows(metrics):
    """Join frozen predictions by the full image path before counting disagreements."""
    from collections import Counter, defaultdict
    from statistics import mean

    cases = defaultdict(dict)
    status = {}
    for row in rows("comparison/all15/per_image.csv"):
        key, model = row["sample_id"], row["model"]
        category, split, defect, _ = key.split("/")
        assert (category, split, defect) == (row["category"], "test", row["defect"])
        assert model in RUNS and model not in cases[key]
        cutoff = float(metrics[category, model]["threshold"])
        assert float(row["threshold"]) == cutoff
        decision = float(row["score"]) > cutoff
        assert str(decision) == row["alert"]
        cases[key][model] = decision
        status[key] = defect != "good"
    assert Counter(status.values()) == {True: 1258, False: 467}
    assert all(set(case) == set(RUNS) for case in cases.values())
    for (category, model), metric in metrics.items():
        cells = Counter((status[key], case[model]) for key, case in cases.items()
                        if key.split("/")[0] == category)
        assert [cells[1, 1], cells[1, 0], cells[0, 1], cells[0, 0]] == [
            int(metric[name]) for name in ("true_positives", "false_negatives",
                                          "false_positives", "true_negatives")]

    pairs = [("PatchCore", "VAE Adjusted"),
             ("VAE Adjusted", "VAE Raw"),
             ("CAE Adjusted", "CAE Reference")]
    lines = [r"\newcommand{\pairedrows}{%"]
    for i, (left, right) in enumerate(pairs):
        if i:
            lines.append(r"\addlinespace")
        for faulty, label in [(True, "Defective"), (False, "Normal")]:
            counts = Counter((case[left], case[right]) for key, case in cases.items()
                             if status[key] == faulty)
            cells = [left if faulty else "", right if faulty else "", label]
            cells += [str(counts[k]) for k in [(1, 1), (1, 0), (0, 1), (0, 0)]]
            lines.append(" & ".join(cells) + r"\\")
    lines.append("}")
    missed = Counter(k.split("/")[0] for k, case in cases.items()
                     if status[k] and not any(case.values()))
    print("Defects missed by all five", sum(missed.values()), missed.most_common(3))
    for faulty in (True, False):
        print("All five alerts, defective =", faulty,
              sum(all(c.values()) for k, c in cases.items() if status[k] == faulty))
    categories = sorted({c for c, _ in metrics})
    for run in ("CAE Reference", "CAE Adjusted"):
        print("Image AUROC excluding Bottle", run,
              mean(float(metrics[c, run]["image_auroc"]) for c in categories if c != "bottle"))
    pix = {(r["category"], r["map_family"]): r for r in rows("comparison/all15/pixel_metrics.csv")}
    for source, field, other in [(metrics, "image_auroc", "VAE Adjusted"), (pix, "pixel_ap", "VAE")]:
        gaps = {c: 100*(float(source[c, "PatchCore"][field]) - float(source[c, other][field]))
                for c in categories}
        reduced = [mean(gaps[k] for k in categories if k != c) for c in categories]
        print("PatchCore gap in pp", field, mean(gaps.values()),
              "range omitting one category", min(reduced), max(reduced))
    return lines


def category_rows(metrics):
    categories = sorted({c for c, _ in metrics})
    assert len(categories) == 15 and len(metrics) == 75
    totals = [0]*10
    lines = []
    for cat in categories:
        group = [metrics[cat, run] for run in RUNS]
        def counts(row):
            return [int(row[k]) for k in ("true_positives", "false_negatives",
                                          "false_positives", "true_negatives")]
        tp, fn, fp, tn = counts(group[0])
        defective, normal = tp+fn, fp+tn
        cells = [cat.replace("_", " ").capitalize(), str(defective), str(normal)]
        for i, row in enumerate(group):
            t, miss, f, correct = counts(row)
            assert (t+miss, f+correct) == (defective, normal)
            totals[2*i] += t
            totals[2*i+1] += f
            cells.append(f"{t} / {f}")
        lines.append(" & ".join(cells) + r"\\")
    assert totals == [247, 43, 334, 47, 418, 64, 414, 53, 632, 29]
    lines = [r"\newcommand{\categoryrows}{%", *lines, "}"]
    lines.extend(paired_rows(metrics))
    (HERE / "category_rows.tex").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    records = rows("comparison/all15/image_metrics.csv")
    assert len(records) == 75
    index = {(r["category"], r["model"]): r for r in records}
    draw_ecdf(index)
    draw_vae_groups()
    category_rows(index)
