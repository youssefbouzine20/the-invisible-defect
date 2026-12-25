"""Read-only MVTec AD viewer. Start from the repository root with python app/server.py."""
import csv
import hashlib
import importlib.util
import io
import json
import sys
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageFilter, UnidentifiedImageError

APP = Path(__file__).resolve().parent
ROOT = APP.parent
DATA = ROOT / "data/raw/mvtec-ad"
OUT = ROOT / "outputs"
STUDY = OUT / "comparison/all15"
PAIR = OUT / "bottle-width-demo"
TIMING = OUT / "benchmarks/t4-002"
FOLDERS = {
    "CAE Reference": OUT / "cae/reference-cae16",
    "CAE Adjusted": OUT / "cae/adjusted-cae16",
    "VAE": OUT / "vae/run-all15",
    "PatchCore": OUT / "patchcore/all-001",
    "CAE-16": PAIR / "cae-16",
    "CAE-8": PAIR / "cae-8",
}
MODELS = ("CAE Reference", "CAE Adjusted", "VAE Raw", "VAE Adjusted", "PatchCore")
LAB = ("CAE-16", "CAE-8")
ORIGIN = "http://127.0.0.1:8765"
TORCH = importlib.util.find_spec("torch") is not None
lock = threading.Lock()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Invalid asset path")
    return path


def reading(score, cutoff, alert, hit=None):
    score, cutoff = float(score), float(cutoff)
    if str(score > cutoff) != alert:
        raise ValueError("Decision and cutoff disagree")
    return dict(score=score, cutoff=cutoff, alert=score > cutoff,
                hit={"True": True, "False": False}.get(hit))


def catalog():
    cases = {}
    for r in rows(STUDY / "per_image.csv"):
        key = r["sample_id"]
        item = cases.setdefault(key, dict(id=key, area=float(r["mask_fraction"] or 0),
                                          scores={}, pair={}))
        item["scores"][r["model"]] = reading(r["score"], r["threshold"], r["alert"], r["peak_hit"])
    cuts = {r["model"]: r["cutoff"] for r in rows(PAIR / "validation.csv")}
    for r in rows(PAIR / "paired_decisions.csv"):
        for model in LAB:
            width = model.split("-")[1]
            cases[r["sample_id"]]["pair"][model] = reading(
                r["score_" + width], cuts[model], r["alert_" + width])
    if len(cases) != 1725 or any(set(c["scores"]) != set(MODELS) for c in cases.values()):
        raise ValueError("Incomplete five-score comparison")
    if sum(set(c["pair"]) == set(LAB) for c in cases.values()) != 83:
        raise ValueError("Incomplete Bottle experiment")
    return list(cases.values())


def benchmark():
    pixels = {(r["category"], r["map_family"]): r for r in rows(STUDY / "pixel_metrics.csv")}
    times = {(r.get("category", "All"), r["model"]): r for file in ("by_category", "overall")
             for r in rows(TIMING / (file + ".csv"))}
    result = {}
    for r in rows(STUDY / "macro.csv") + rows(STUDY / "image_metrics.csv"):
        cat, model = r.get("category", "All"), r["model"]
        merged = {**r, **pixels.get((cat, r["map_family"]), {}), **times[cat, model]}
        result.setdefault(cat, {})[model] = {k: float(merged[k]) for k in (
            "image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "f1", "recall",
            "fpr", "median_ms", "p95_ms")}
    return result


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


# A relative scale per map. Never use these display values for the decision.
PALETTE = ["111535", "232665", "493294", "8e339d", "d53d76", "ff7041", "ffbd42", "fff9aa"]
colors = np.array([list(bytes.fromhex(x)) for x in PALETTE])
lut = np.stack([np.interp(np.linspace(0, 7, 256), np.arange(8), c)
                for c in colors.T], axis=-1).astype("uint8")


def heatmap(values):
    if values.shape != (224, 224) or not np.isfinite(values).all():
        raise ValueError("Invalid heatmap")
    span = float(np.ptp(values))
    unit = (values - values.min()) / span if span else np.zeros_like(values)
    return png(Image.fromarray(lut[np.rint(unit * 255).astype("uint8")]))


@lru_cache(maxsize=60)
def asset(index, kind):
    key = cases[index]["id"]
    cat, _, defect, file = key.split("/")
    if kind == "source":
        return safe_path(DATA, key).read_bytes()
    if kind == "thumb":
        with Image.open(safe_path(DATA, key)) as im:
            im.thumbnail((192, 192))
            return png(im.convert("RGB"))
    if kind == "mask":
        name = f"{cat}/ground_truth/{defect}/{Path(file).stem}_mask.png"
        with Image.open(safe_path(DATA, name)) as mask:
            mask = mask.convert("L").point(lambda x: 255 if x else 0)
        w = max(1, mask.width // 360)
        m = np.asarray(mask)
        edge = np.asarray(mask.filter(ImageFilter.MaxFilter(w * 2 + 1))) != np.asarray(
            mask.filter(ImageFilter.MinFilter(w * 2 + 1)))
        layer = Image.new("RGB", mask.size, "#16f1cd")
        layer.putalpha(Image.fromarray(np.where(edge, 255, m // 5).astype("uint8")))
        return png(layer)
    return heatmap(np.load(maps[kind, key], allow_pickle=False))


@lru_cache(maxsize=1)
def networks():
    import torch
    from torch import nn
    sys.path.insert(0, str(ROOT))
    from models.cae.model import BottleCAE
    torch.set_num_threads(1)
    nets = {}
    for model, width in zip(LAB, (16, 8)):
        base = FOLDERS[model]
        info = json.loads((base / "frozen.json").read_bytes())
        weights = (base / "weights.pt").read_bytes()
        if info["width"] != width or hashlib.sha256(weights).hexdigest() != info["weights_sha256"]:
            raise ValueError("Checkpoint mismatch")
        net = BottleCAE()
        if width == 8:
            net.encoder[-1] = nn.Conv2d(128, 8, 1)
            net.decoder[1] = nn.Conv2d(8, 96, 3, padding=1)
        net.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
        nets[model] = net.eval(), info["cutoff"]
    return nets


def live(raw):
    import base64
    import torch
    nets = networks()
    from data_tools.preparation import prepare_image
    from models.cae.model import reconstruction_scores
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as im:
        if im.width * im.height > 12_000_000:
            raise ValueError("Image too large")
    x = torch.from_numpy(prepare_image(io.BytesIO(raw)))[None]
    result = {}
    with torch.inference_mode():
        for name, (model, cutoff) in nets.items():
            score, error = reconstruction_scores(x, model(x))
            score = score.item()
            result[name] = dict(score=score, cutoff=cutoff, alert=score > cutoff,
                                map="data:image/png;base64," + base64.b64encode(
                                    heatmap(error[0].numpy())).decode())
    return json.dumps(result, allow_nan=False).encode()


class Handler(BaseHTTPRequestHandler):
    def reply(self, content, mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "private, max-age=600" if mime == "image/png" else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; "
                         "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if self.headers.get("Host") != ORIGIN[7:]:
            return self.send_error(403)
        if path == "/study":
            return self.reply(payload)
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/site.css": ("site.css", "text/css"), "/site.js": ("site.js", "text/javascript")}
        if path in static:
            file, mime = static[path]
            return self.reply((APP / file).read_bytes(), mime)
        if path.startswith("/image/"):
            try:
                _, _, num, kind = path.split("/")
                if num.isdecimal() and int(num) < len(cases):
                    if kind.isdecimal():
                        kind = list(FOLDERS)[int(kind)]
                    return self.reply(asset(int(num), kind), "image/png")
            except (IndexError, KeyError, ValueError, OSError):
                pass
        self.send_error(404)

    def do_POST(self):
        if (self.path != "/live" or self.headers.get("Origin") != ORIGIN
                or self.headers.get("Host") != ORIGIN[7:] or not TORCH):
            return self.send_error(403)
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or not 0 < int(size) <= 10_000_000:
            return self.send_error(413)
        try:
            raw = self.rfile.read(int(size))
            with lock:
                data = live(raw)
            self.reply(data)
        except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError,
                ImportError, RuntimeError, KeyError):
            self.send_error(422)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    cases = catalog()
    maps = {(name, r["sample_id"]): safe_path(folder, r["map_path"])
            for name, folder in FOLDERS.items() for r in rows(folder / "predictions.csv")
            if r["split"] == "test"}
    payload = json.dumps(dict(cases=cases, models=MODELS, families=list(FOLDERS), bench=benchmark(),
                              pair=rows(PAIR / "summary.csv"), palette=PALETTE, torch=TORCH),
                         allow_nan=False, separators=(",", ":")).encode()
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print(f"Open {ORIGIN}   |   Ctrl+C to stop", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
