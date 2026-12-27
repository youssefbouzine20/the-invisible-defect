"""Reproduce the training appendix from saved traces, without running a model."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRACE = HERE / "loss_history.csv"
SUMMARY = HERE / "selected_losses.csv"
MODELS = ("CAE", "VAE")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent training history: {context}")


def write_table(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def extract():
    """Only the initial extraction needs PyTorch and the local VAE checkpoints."""
    import torch

    cae = ROOT / "outputs/cae/reference-cae16"
    adjusted = ROOT / "outputs/cae/adjusted-cae16"
    vae = ROOT / "checkpoints/vae/run-all15"
    runs = read_json(cae / "run.json")["categories"]
    refs = read_json(adjusted / "run.json")["categories"]
    cats = read_json(ROOT / "outputs/comparison/all15/protocol.json")["categories"]
    require(len(cats) == 15 and set(cats) == set(runs) == set(refs), "categories")
    rows = []
    for cat in sorted(cats):
        path = cae / "checkpoints" / f"{cat}.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == refs[cat]["checkpoint_sha256"], cat)
        other = adjusted / "checkpoints" / path.name
        require(hashlib.sha256(other.read_bytes()).hexdigest() == digest, cat)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        h = ck["history"]
        require(ck["metadata"]["category"] == cat, cat)
        require(runs[cat]["selection_window"] == len(h), cat)
        require(runs[cat]["best_epoch"] == ck["metadata"]["best_epoch"] ==
                refs[cat]["best_epoch"] == min(h, key=lambda r: r["validation_l1"])["epoch"], cat)
        rows.extend((cat, "CAE", r["epoch"], r["train_l1"], r["validation_l1"]) for r in h)
        h = read_json(vae / cat / f"history_{cat}.json")["history"]
        ck = torch.load(vae / cat / f"best_vae_{cat}.pth", map_location="cpu", weights_only=True)
        best = min(h, key=lambda r: r["val"])
        require(len(h) == 150 and ck["category"] == cat and ck["epoch"] == best["epoch"]
                and ck["val_loss"] == best["val"], cat)
        rows.extend((cat, "VAE", r["epoch"], r["train"], r["val"]) for r in h)
    validate(rows)
    write_table(TRACE, ["category", "model", "epoch", "train_loss", "validation_loss"], rows)


def validate(rows):
    series = {}
    for cat, model, epoch, train, val in rows:
        key = (cat, model)
        seq = series.setdefault(key, [])
        require(epoch == len(seq)+1 and model in MODELS, key)
        require(all(math.isfinite(x) and x > 0 for x in (train, val)), key)
        seq.append((epoch, train, val))
    cats = sorted({c for c, _ in series})
    require(len(cats) == 15 and len(series) == 30, "missing categories")
    for (cat, model), seq in series.items():
        require(len(seq) == 150 if model == "VAE" else len(seq) <= 100, (cat, model))
    return cats, series


def load():
    with TRACE.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        cats, series = validate((c, m, int(e), float(t), float(v)) for c, m, e, t, v in reader)
    selected = {k: min(h, key=lambda r: r[2]) for k, h in series.items()}
    rows = [(c, m, len(series[c, m]), *selected[c, m]) for c in cats for m in MODELS]
    write_table(SUMMARY, ["category", "model", "epochs_run", "best_epoch",
                          "train_loss_at_best", "best_validation_loss"], rows)
    return cats, series, selected

def draw(cats, series, selected):
    from reportlab.pdfgen.canvas import Canvas

    pdf = Canvas(str(HERE / "figures/convergence.pdf"), pagesize=(630, 650), invariant=1)
    pdf.setTitle("Training and validation loss at each selected epoch")
    pdf.setAuthor("The Invisible Defect project team")
    ink, muted, train, val = "#162c43", "#435c71", "#1a5884", "#b04414"

    def label(x, y, value, size=11, color=ink, bold=False, align="right"):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        {"right": pdf.drawRightString, "left": pdf.drawString,
         "center": pdf.drawCentredString}[align](x, y, value)

    def line(x1, y1, x2, y2, color, width=1):
        pdf.setLineWidth(width)
        pdf.setStrokeColor(color)
        pdf.line(x1, y1, x2, y2)

    def traces(x, y, h, marker, model):
        # A fixed horizontal scale preserves early stops. Both curves in a cell
        # share one logarithmic axis. No interpolation beyond the last epoch.
        limit = 100 if model == "CAE" else 150
        low, high = (0.01, 0.4) if model == "CAE" else (0.05, 160)
        def point(e, value):
            require(low <= value <= high, (model, e, value))
            return (x + 95.5 * (e-1)/(limit-1),
                    y - 14 + 28 * math.log(value/low)/math.log(high/low))

        for e in (1, limit//2, limit):
            xx = point(e, low)[0]
            line(xx, y-14, xx, y+14, "#dce3e8", .65)
        for j, color in [(1, train), (2, val)]:
            path = pdf.beginPath()
            for i, row in enumerate(h):
                (path.lineTo if i else path.moveTo)(*point(row[0], row[j]))
            pdf.setStrokeColor(color)
            pdf.setLineWidth(1.1)
            pdf.setDash(2.4, 1.5) if j == 1 else pdf.setDash()
            pdf.drawPath(path)
            pdf.setDash()
        pdf.setFillColor(val)
        pdf.setStrokeColorRGB(1, 1, 1)
        pdf.setLineWidth(.65)
        pdf.circle(*point(marker[0], marker[2]), 2.65, stroke=1, fill=1)

    label(1, 611, "Category", 11, bold=True, align="left")
    for left, model, cap in [(72, "CAE", 100), (354, "VAE", 150)]:
        label(left+135, 635, "CAE-16" if model == "CAE" else "ConvVAE",
              14, bold=True, align="center")
        line(left, 628, left+275, 628, muted)
        label(left+32, 611, "Best / run", 10, muted, True, "center")
        label(left+109, 611, "Train", 11, train, True)
        label(left+168, 611, "Validation", 10, val, True)
        label(left+226, 611, f"Epochs 1 to {cap}", 10, muted, True, "center")
    for i, c in enumerate(cats):
        y = 584 - i * 37
        line(0, y+18, 630, y+18, "#c5d1da", .6)
        label(1, y-4, c.replace("_", " ").capitalize(), 11, bold=True, align="left")
        for left, m in [(72, "CAE"), (354, "VAE")]:
            h = series[c, m]
            best = selected[c, m]
            label(left+32, y-4, f"{best[0]} / {len(h)}", 11, align="center")
            for j, right in [(1, 109), (2, 168)]:
                label(left+right, y-4, f"{best[j]:.6f}")
            traces(left+177, y, h, best, m)
    line(0, 47, 630, 47, ink)
    label(1, 30, "Mean", 11, bold=True, align="left")
    for left, m in [(72, "CAE"), (354, "VAE")]:
        for j, right in [(1, 109), (2, 168)]:
            v = statistics.mean(selected[c, m][j] for c in cats)
            label(left+right, 30, f"{v:.6f}", 11, bold=True)
    pdf.setDash(3, 2)
    line(92, 10, 116, 10, train, 1.6)
    pdf.setDash()
    label(123, 6, "Training objective", 11, align="left")
    line(251, 10, 275, 10, val, 1.6)
    label(282, 6, "Validation loss", 11, align="left")
    pdf.setFillColor(val)
    pdf.circle(413, 10, 3, fill=1, stroke=0)
    label(422, 6, "Selected checkpoint", 11, align="left")
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true",
                        help="Rebuild the full history CSV from the original checkpoints")
    args = parser.parse_args()
    if args.extract:
        extract()
    else:
        draw(*load())
