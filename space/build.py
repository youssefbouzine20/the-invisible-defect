"""Export the read-only viewer to a new directory for a Hugging Face Static Space."""
import argparse
import base64
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = ROOT / "outputs/_local"
sys.path.insert(0, str(ROOT))
from app import server as viewer


def export_cases(dest):
    # Reuse the local catalog and PNG renderer without starting its HTTP server.
    viewer.cases = viewer.catalog()
    viewer.maps = {
        (name, row["sample_id"]): viewer.safe_path(folder, row["map_path"])
        for name, folder in viewer.FOLDERS.items()
        for row in viewer.rows(folder / "predictions.csv") if row["split"] == "test"
    }
    for kind in ("source", "mask", "maps", "thumb"):
        (dest / kind).mkdir()
    thumbs = set()
    for index, case in enumerate(viewer.cases):
        category, _, defect, _ = case["id"].split("/")
        if defect == "good" and category not in thumbs:
            (dest / "thumb" / f"{index}.png").write_bytes(viewer.asset(index, "thumb"))
            thumbs.add(category)
    if len(thumbs) != 15:
        raise ValueError("Expected a normal thumbnail for every category")

    def export_one(item):
        index, case = item
        key = case["id"]
        filename = f"{index}.png"
        (dest / "source" / filename).write_bytes(viewer.asset(index, "source"))
        if key.split("/")[2] != "good":
            (dest / "mask" / filename).write_bytes(viewer.asset(index, "mask"))

        # One lossless indexed PNG per case. Each 224px tile uses the viewer's
        # original per-map color scale. Bottle includes the two extra CAE maps.
        tiles = []
        for name in list(viewer.FOLDERS)[:6 if case["pair"] else 4]:
            array = np.load(viewer.maps[name, key], allow_pickle=False)
            if array.shape != (224, 224) or not np.isfinite(array).all():
                raise ValueError(f"Invalid map for {key} / {name}")
            span = float(np.ptp(array))
            unit = (array - array.min()) / span if span else np.zeros_like(array)
            tiles.append(np.rint(unit * 255).astype("uint8"))
        sheet = Image.fromarray(np.hstack(tiles))
        sheet.putpalette(viewer.lut.tobytes())
        sheet.save(dest / "maps" / filename, compress_level=3)
        return len(tiles)

    total = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, count in enumerate(pool.map(export_one, enumerate(viewer.cases)), 1):
            total += count
            if n % 200 == 0:
                print(f"Prepared {n} images", flush=True)
    if total != 7066:
        raise ValueError(f"Unexpected number of maps: {total}")
    study = dict(cases=viewer.cases, models=viewer.MODELS, families=list(viewer.FOLDERS),
                 bench=viewer.benchmark(), pair=viewer.rows(viewer.PAIR / "summary.csv"),
                 lut=viewer.lut.tolist(), palette=viewer.PALETTE)
    (dest / "study.json").write_text(json.dumps(study, allow_nan=False, separators=(",", ":")),
                                     encoding="utf8")
    print(f"Exported {len(viewer.cases)} images and {total} maps", flush=True)


def export_models(dest):
    # These optional build packages stay out of the working viewer environment.
    sys.path.insert(0, str(LOCAL / "space-tools"))
    import torch
    from models.cae.model import reconstruction_scores

    class Detector(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, image):
            return reconstruction_scores(image, self.net(image))

    folder = dest / "models"
    folder.mkdir(exist_ok=True)
    for model, (net, cutoff) in viewer.networks().items():
        summary = next(r for r in viewer.rows(viewer.PAIR / "validation.csv")
                       if r["model"] == model)
        if cutoff != float(summary["cutoff"]):
            raise ValueError(f"Cutoff mismatch for {model}")
        # Fixed input shape. Include the original residual and top-502 mean in
        # the graph, but keep the strict comparison to the saved cutoff in JS.
        path = folder / (model + ".onnx")
        torch.onnx.export(Detector(net).eval(), torch.zeros(1, 3, 224, 224), str(path),
                          dynamo=False, opset_version=17, input_names=["image"],
                          output_names=["score", "heatmap"])
        print(f"{model}: {path.stat().st_size:,} bytes", flush=True)


ORT_VERSION = "1.23.2"
ORT_DIGEST = "T09JUtMn+CZLk3mFwqiH0lgQf+4S7+oYHHtk6uhaYAAJI95bTcKi5bOOZYwORXfS/RLZCjDDEXGWIuOCAFlEjg=="


def bundle_runtime(dest):
    folder = dest / "runtime"
    folder.mkdir(exist_ok=True)
    archive = LOCAL / f"ort-web-{ORT_VERSION}.tgz"
    if not archive.exists():
        url = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
        with urllib.request.urlopen(url, timeout=60) as response:
            archive.write_bytes(response.read())
    data = archive.read_bytes()
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != ORT_DIGEST:
        raise ValueError("Unexpected ONNX Runtime package digest")
    with tarfile.open(fileobj=io.BytesIO(data)) as package:
        for file in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
            (folder / file).write_bytes(package.extractfile("package/dist/" + file).read())
    for file in ("LICENSE", "ThirdPartyNotices.txt"):
        url = f"https://raw.githubusercontent.com/microsoft/onnxruntime/v{ORT_VERSION}/{file}"
        with urllib.request.urlopen(url, timeout=30) as response:
            (folder / file).write_bytes(response.read())


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Viewer integration point changed: {old[:60]}")
    return text.replace(old, new, 1)


def render_site(dest):
    # Derive the deployment files from app/ at build time. No local edits.
    app = viewer.APP
    js = (app / "site.js").read_text(encoding="utf8")
    js = replace_once(js, '"/image/"+c.index+"/"+kind', '"./"+kind+"/"+c.index+".png"')
    js = replace_once(js, 'fetch("/study")', 'fetch("./study.json")')
    js = replace_once(js, 'showImage($("heat"),live?s.map:src(current,data.families.indexOf(family)));',
                       '''const index = live ? 0 : data.families.indexOf(family);
  const columns = live ? 1 : current.cat === "bottle" ? 6 : 4;
  $("heat").style.width = columns * 100 + "%";
  $("heat").style.left = -index * 100 + "%";
  showImage($("heat"), live ? s.map : src(current,"maps"));''')
    start = js.index('  $("upload").disabled=$("rerun").disabled=!data.torch;')
    end = js.index('\n}', start)
    js = js[:start] + '''  $("availability").textContent =
    "Run this sample or choose a top-down Bottle photo. PNG or JPEG, up to 10 MB and 12 MP. Photos stay in this browser.";''' + js[end:]
    start = js.index('    const body=file ||')
    end = js.index('    if(!lab() || initial!==current)', start)
    js = js[:start] + '''    const { predict } = await import("./browser.js");
    const body = file || await (await fetch(src(initial,"source"))).blob();
    const out = await predict(body, initial.pair, data.lut);
''' + js[end:]
    js = replace_once(js, "Running CAE-16 and CAE-8 locally…",
                      "Running both models in your browser. The first run downloads the models and runtime…")
    js = replace_once(js, "CPU run failed. Check the weights, PyTorch installation and image dimensions.",
                      "Browser inference failed. Check your connection, WebAssembly support and image size.")
    js = replace_once(js, "Start python app/server.py from the project root and open http://127.0.0.1:8765.",
                      "Refresh the page or try again after the Space finishes loading.")
    js = replace_once(js, "Check that the dataset and exports are present.", "Check your connection and reload.")
    js = replace_once(js, 'live?"Live CPU inference"', 'live?"Live browser inference"')
    if any(marker in js for marker in ("127.0.0.1", "/live", "data.torch", "app/server.py")):
        raise ValueError("Unexpected Python server dependency in static build")
    html = (app / "index.html").read_text(encoding="utf8")
    html = replace_once(html, "Only a CPU run in that tab computes a new prediction.",
                        "Only a CPU run in that tab computes a new prediction. Both models run in this browser. "
                        "Image decoding and floating-point differences can affect decisions near a cutoff.")
    html = replace_once(html, "</dialog>", """<p>Images and masks © 2019 MVTec Software GmbH.
<a href="https://www.mvtec.com/research-teaching/datasets/mvtec-ad" target="_blank" rel="noopener">MVTec AD</a>
and derived previews are shared under
<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noopener">CC BY-NC-SA 4.0</a>.</p>
</dialog>""")
    (dest / "site.js").write_text(js, encoding="utf8", newline="\n")
    (dest / "index.html").write_text(html, encoding="utf8", newline="\n")
    shutil.copyfile(app / "site.css", dest / "site.css")
    shutil.copyfile(HERE / "browser.js", dest / "browser.js")
    shutil.copyfile(HERE / "README.md", dest / "README.md")
    shutil.copyfile(viewer.DATA / "license.txt", dest / "dataset-license.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="hf-space", help="New folder under outputs/_local")
    parser.add_argument("--ui-only", action="store_true", help="Refresh web files in an existing export")
    args = parser.parse_args()
    if not args.name.startswith("hf-space") or Path(args.name).name != args.name:
        parser.error("Use a single folder name starting with hf-space")
    out = LOCAL / args.name
    if not out.resolve().is_relative_to(LOCAL.resolve()):
        parser.error("Expected a folder inside outputs/_local")
    if args.ui_only:
        if not (out / "study.json").is_file():
            parser.error("The study export is incomplete")
    else:
        out.mkdir(parents=True, exist_ok=False)
        export_models(out)
        bundle_runtime(out)
        export_cases(out)
    render_site(out)
    print(f"Static release: {out.relative_to(ROOT)}")
