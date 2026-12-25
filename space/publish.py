"""Publish the generated demo to the team's existing public Static Space."""

import hashlib
import json
import re
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.hf_api import RepoFile

SPACE = "YoussefBZBZ/invisible-defect-demo"
ROOT = Path(__file__).resolve().parents[1] / "outputs/_local/hf-space"
# Keep the existing landing page until the assets are available.
SITE = [
    "README.md", "dataset-license.txt", "index.html", "browser.js", "site.js",
    "site.css", "study.json", "models/CAE-16.onnx", "models/CAE-8.onnx",
    "runtime/LICENSE", "runtime/ThirdPartyNotices.txt", "runtime/ort.wasm.min.mjs",
    "runtime/ort-wasm-simd-threaded.mjs", "runtime/ort-wasm-simd-threaded.wasm",
]


REVISION = "eaebaae2a5f2a0a7088cba0b4d4e30e0f95490ea"
ORIGINALS = (
    "https://raw.githubusercontent.com/youssefbouzine20/the-invisible-defect/"
    f"{REVISION}/data/raw/mvtec-ad/"
)


def hosted_files():
    """Rewrite URLs in memory. The local preview keeps its own source PNGs."""
    cases = json.loads((ROOT / "study.json").read_bytes())["cases"]
    paths = {case["id"] for case in cases}
    if len(cases) != 1725 or len(paths) != 1725 or any(
        not re.fullmatch(r"[a-z0-9_]+/test/[a-z0-9_]+/[0-9]+\.png", path) for path in paths
    ):
        raise SystemExit("Unexpected image paths in study.json.")
    viewer = (ROOT / "site.js").read_text(encoding="utf-8")
    old = 'const src = (c,kind) => "./"+kind+"/"+c.index+".png";'
    hosted = f'''const originals = "{ORIGINALS}";
const src = (c,kind) => kind === "source"
  ? originals + c.id.split("/").map(encodeURIComponent).join("/")
  : "./"+kind+"/"+c.index+".png";'''
    if viewer.count(old) != 1:
        raise SystemExit("Unrecognized image URL function. Review site.js before publication.")
    viewer = viewer.replace(old, hosted)
    card = (ROOT / "README.md").read_text(encoding="utf-8")
    card += (
        "\n## Image hosting\n\n"
        "The viewer loads the selected MVTec AD original from [the project archive]"
        f"(https://github.com/youssefbouzine20/the-invisible-defect/tree/{REVISION}/data/raw/mvtec-ad). "
        "A network connection to raw.githubusercontent.com is required for those originals. "
        "Personal photos selected in Bottle lab stay in the browser.\n"
    )
    return {"site.js": viewer.encode(), "README.md": card.encode()}


def inventory():
    if ROOT.resolve() != ROOT:
        raise SystemExit("The release directory is redirected.")
    images = []
    for folder, count in (("maps", 1725), ("mask", 1258), ("thumb", 15)):
        expected = {f"{folder}/{i}.png" for i in range(1725)}
        paths = sorted(name for name in expected if (ROOT / name).is_file())
        if len(paths) != count:
            raise SystemExit(f"Expected {count} images in {folder}, found {len(paths)}.")
        images.extend(paths)
    for name in images + SITE:
        path = ROOT / name
        if (not path.is_file() or not path.stat().st_size or
                path.resolve() != path):
            raise SystemExit(f"Missing, empty or redirected file: {name}")
    header = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[:10]
    if "sdk: static" not in header or "app_file: index.html" not in header:
        raise SystemExit("Check the Static Space settings in the release README.")
    return images


def remote_files(api, revision):
    entries = api.list_repo_tree(SPACE, repo_type="space", revision=revision, recursive=True)
    return {entry.path: entry for entry in entries if isinstance(entry, RepoFile)}


def matches(name, entry, edits):
    if entry is None:
        return False
    data = edits[name] if name in edits else (ROOT / name).read_bytes()
    if len(data) != entry.size:
        return False
    if entry.lfs:
        return hashlib.sha256(data).hexdigest() == entry.lfs.sha256
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest() == entry.blob_id


def batches(names):
    group, size = [], 0
    for name in names:
        length = (ROOT / name).stat().st_size
        if group and (len(group) >= 200 or size + length > 64 * 1024**2):
            yield group
            group, size = [], 0
        group.append(name)
        size += length
    if group:
        yield group


def main():
    images = inventory()
    edits = hosted_files()
    api = HfApi(endpoint="https://huggingface.co", token=True)
    if api.whoami()["name"] != SPACE.split("/")[0]:
        raise SystemExit("Wrong account. Check hf auth whoami.")
    info = api.space_info(SPACE, revision="main")
    if info.id != SPACE or info.sdk != "static" or info.private or not info.sha:
        raise SystemExit("Expected the existing public Static Space on main.")
    used = getattr(info, "used_storage", None)
    if used is not None and used > 750_000_000:
        raise SystemExit("Insufficient headroom. Check Space storage before continuing.")
    head = info.sha
    print(f"Public Space: {SPACE} | {len(images) + len(SITE)} release files", flush=True)
    remote = remote_files(api, head)
    pending = [name for name in images if not matches(name, remote.get(name), edits)]
    site = [name for name in SITE if not matches(name, remote.get(name), edits)]
    print(f"Pending: {len(pending)} images and {len(site)} site files", flush=True)
    if any(path.startswith("source/") for path in remote):
        raise SystemExit("This Space contains an older image upload. Use the clean target.")
    jobs = [(group, "Upload maps, masks and thumbnails") for group in batches(pending)]
    if site:
        jobs.append((site, "Publish The Invisible Defect static viewer and Bottle lab"))
    for number, (group, message) in enumerate(jobs, 1):
        print(f"[{number}/{len(jobs)}] {message} ({len(group)} files)", flush=True)
        result = api.create_commit(
            repo_type="space", repo_id=SPACE, revision="main", parent_commit=head,
            operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=edits.get(n, ROOT / n))
                        for n in group],
            commit_message=message, num_threads=4,
        )
        head = result.oid
    print("Checking the published files against the local release...", flush=True)
    remote = remote_files(api, head)
    errors = [name for name in images + SITE if not matches(name, remote.get(name), edits)]
    if errors:
        raise SystemExit(f"Files missing or different: {len(errors)}. First: {errors[0]}")
    if api.space_info(SPACE, revision="main").sha != head:
        raise SystemExit("The remote branch changed during verification. Check main.")
    print(f"Verified {len(images) + len(SITE)} files on main at {head[:12]}.")
    print(f"https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
