# Build the Static Space

The local application remains in `app/`. The deployment target is the public [invisible-defect-demo Space](https://huggingface.co/spaces/YoussefBZBZ/invisible-defect-demo). The publisher reads `outputs/_local/hf-space/` and prepares a compact upload in memory. The directory contains the generated site, model graphs, study data, WebAssembly runtime and attribution files. The Space needs no server, GitHub credentials or Hugging Face token in its files.

## Preview an existing export

From the project root, run

```bash
python -m http.server 8766 --bind 127.0.0.1 --directory outputs/_local/hf-space
```

Open [the preview](http://127.0.0.1:8766/) in a browser. Port 8765 belongs to the original Python viewer. Opening the HTML directly from disk blocks browser module and data loading.

**Inspection** and **Results** use the saved benchmark. Every source PNG is copied as-is. Each map sheet holds the four main maps in local viewer order. Bottle has two more tiles for the width study. The two VAE scores share a tile.

**Bottle lab** runs the two ONNX graphs with ONNX Runtime Web on a single WebAssembly thread. They include the original reconstruction error map and mean of the highest 502 errors. The browser compares those scores against the two frozen cutoffs. Decoding, resizing and floating-point rounding may affect values near a cutoff. The archived scores remain the reporting reference.

For the first live rehearsal select **Large break · Sample 013** and **Run both on CPU**. Check the **Live browser inference** label. The recorded CAE-16 score is 0.2360 (clear) and CAE-8 is 0.2542 (alert). Selecting **Show saved sample** restores the archived values.

## Publish the compact site

The original Space reached its 1 GB limit while uploading the source images. Leave that repository intact. The public Static HTML Space `invisible-defect-demo` hosts the compact release. Revision `0111ce650085` passed the 3,012-file check. Open [Bottle lab](https://youssefbzbz-invisible-defect-demo.static.hf.space/#lab) for the live demonstration.

The uploader reads the existing export and adapts the hosted viewer in memory. It omits the 1,725 originals already available at GitHub revision `eaebaae`. The hosted viewer requests one original at a time from `raw.githubusercontent.com`. If that host is unavailable, saved originals and inference on those samples will be affected. The remaining 3,012 files total about 241 MB. Browser inference and the models stay on the Space. Keep the full local export for rehearsals.

Use the Python environment that provides the authenticated `hf` command. Check `hf auth whoami` first. The token needs write access only to the target Space. From the project root, run

```bash
python -B space/publish.py
```

This publishes to the public Space immediately. The script checks the account and Space, then sends only the named release files. It uploads images in batches and commits the viewer and models last. Each commit checks the previous revision. If a transfer stops, keep the same release and rerun the command. Files that already match the remote revision are skipped. No remote files are deleted.

Wait for the final count of 3,012 verified files, then open the Space and repeat the Bottle 013 check. File verification alone cannot confirm that the hosted browser runtime works.

## Rebuild from the project root

Use the existing demo environment (Python 3.13, PyTorch CPU, NumPy and Pillow). The optional export libraries are isolated under `outputs/_local/space-tools`. If that directory is absent, install them once.

```bash
source "$HOME/.venvs/invisible-defect-demo/Scripts/activate"
python -m pip install --only-binary=:all: --no-deps --target outputs/_local/space-tools onnx==1.20.1 ml_dtypes==0.5.4 protobuf==6.33.5
```

The first full export needs network access for the pinned runtime and its notices. It reads the original study and two verified Bottle checkpoints. It refuses to replace an existing export.

```bash
python space/build.py
```

For another full build use `python space/build.py --name hf-space-next`. To regenerate the web files in the original export after editing the interface, use `python space/build.py --ui-only`. This does not update study data, checkpoints or the runtime. The generated root README contains the Space settings. Never upload `outputs/_local/` itself.
