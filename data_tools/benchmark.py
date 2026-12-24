"""Matched batch-one GPU benchmark for the all-category study. Run via the Colab notebook."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
import torch

from data_tools import inference as inf

WARMUP = 10
PASSES = 3
MIB = 2**20
REVISION = "7f1aede16ec1d83e1e503095dfcf0f95af7a193c"


class SingleModel(inf.Predictor):
    """Use the validated inference path, loading just one configuration's assets."""

    def __init__(self, study, cat, name, reference_path):
        self.study, self.category, self.name = study, cat, name
        self.device = torch.device("cuda:0")
        self.reference = None
        aux_bytes = 0
        cae_path, stats, vae_path, bank_path = study.files(cat)
        if name in ("CAE Reference", "CAE Adjusted"):
            state = inf.load_tensor_file(cae_path)
            if state["metadata"]["category"] != cat:
                raise ValueError("Unexpected CAE category")
            inf.check_split(inf.ROOT / "splits" / f"{cat}.json", state["metadata"]["split_sha256"])
            self.cae = network = inf.BottleCAE()
            network.load_state_dict(state["weights"], strict=True)
            if name == "CAE Adjusted":
                with np.load(stats, allow_pickle=False) as ref:
                    self.median, self.scale = ref["median"], ref["scale"]
                aux_bytes = self.median.nbytes + self.scale.nbytes
        elif name in ("VAE Raw", "VAE Adjusted"):
            state = inf.load_tensor_file(vae_path)
            if state["category"] != cat or state["latent_dim"] != 128:
                raise ValueError("Unexpected VAE metadata")
            self.vae = network = inf.ConvVAE(latent_dim=128)
            network.load_state_dict(state["model_state_dict"], strict=True)
            if name == "VAE Adjusted":
                with np.load(reference_path, allow_pickle=False) as ref:
                    median, mad, floor = ref["median"], ref["mad"], float(ref["floor"].item())
                    if (tuple(ref["training_ids"].tolist()) != study.splits[cat][0] or floor != 0.01
                            or any(x.shape != (224, 224) or not np.isfinite(x).all() for x in (median, mad))
                            or (mad < 0).any()):
                        raise ValueError(f"Invalid training reference for {cat}")
                    self.reference = inf.LocationReference(median, mad, floor)
                    aux_bytes = self.reference.median.nbytes + self.reference.mad.nbytes
        elif name == "PatchCore":
            state = inf.load_tensor_file(bank_path)
            bank = state["memory_bank"]
            count = study.metadata["PatchCore"]["categories"][cat]["memory_bank_patch_count"]
            if (state["category"] != cat or state["backbone"] != "torchvision.resnet18.IMAGENET1K_V1"
                    or state["feature_layers"] != ["layer2", "layer3"] or bank.shape != (count, 384)
                    or bank.dtype != torch.float32 or not torch.isfinite(bank).all()):
                raise ValueError("Unexpected PatchCore bank")
            self.bank = bank.to(self.device)
            self.extractor = network = inf.pc.PatchCoreFeatureExtractor(self.device)
            aux_bytes = bank.numel() * bank.element_size()
        else:
            raise ValueError(name)
        network.to(self.device).eval()
        self.state_bytes = aux_bytes + sum(t.numel() * t.element_size() for t in network.state_dict().values())

    def one(self, image):
        return self.infer(image, (self.name,))[self.name]


def image_ids(study, cat):
    warm = study.splits[cat][1][:WARMUP]
    test = inf.category_image_ids(inf.DATA, inf.ROOT / "splits" / f"{cat}.json", cat, "test")
    if len(warm) != WARMUP or set(warm).intersection(test):
        raise ValueError("Invalid warm-up split")
    return list(warm), test


def run_worker(cat, name, job):
    """Run exactly one category and score in a fresh Linux process."""
    if not torch.cuda.is_available():
        raise RuntimeError("A Colab CUDA runtime is required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    study = inf.Study()
    warm, test = image_ids(study, cat)
    runner = SingleModel(study, cat, name, job / "reference.npz")
    images = np.load(job / "inputs.npy", allow_pickle=False)
    if images.shape != (len(warm) + len(test), 3, 224, 224) or images.dtype != np.float32:
        raise ValueError("Unexpected prepared inputs")
    family, column = study.columns[name]
    warm_scores = []
    for key, image in zip(warm, images[:WARMUP], strict=True):
        result = runner.one(image)
        saved = float(study.expected[family][key][column])
        warm_scores.append([key, saved, result.score])
    del result
    # A gross mismatch on validation warrants inspection before timing.
    for key, saved, score in warm_scores:
        if not np.isclose(score, saved, rtol=1e-3, atol=1e-4):
            raise ValueError(f"Review warm-up {name} {key}: saved={saved}, current={score}")
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    test_inputs = images[WARMUP:]
    for _ in range(PASSES):
        durations = []
        for image in test_inputs:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = runner.one(image)
            torch.cuda.synchronize()
            elapsed = time.perf_counter_ns() - start
            durations.append(elapsed)
            del result
        measurements.append(durations)
    peak_gpu = torch.cuda.max_memory_allocated() / MIB
    # VmHWM refers to this executable's address space, excluding pre-exec parent RSS.
    peak_ram = next(int(line.split()[1]) for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("VmHWM:")) / 1024
    record = dict(category=cat, model=name, validation=warm_scores, test_ids=test,
                  ns=measurements, peak_gpu_mib=peak_gpu, peak_process_rss_mib=peak_ram,
                  state_mib=runner.state_bytes / MIB, prepared_inputs_mib=images.nbytes / MIB)
    with (job / "result.json").open("x", encoding="utf8") as out:
        json.dump(record, out, allow_nan=False)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def save_new(path, value):
    """Publish only complete records. Interrupted writes have a unique partial name."""
    if path.exists():
        raise FileExistsError(path)
    payload = canonical({"sha256": digest(value), "data": value})
    pending = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    with pending.open("xb") as stream:
        stream.write(payload)
    if pending.read_bytes() != payload or path.exists():
        raise RuntimeError(f"Write verification failed for {path.name}")
    pending.rename(path)
    if path.read_bytes() != payload:
        raise RuntimeError(f"Read-back failed for {path.name}")


def read_record(path):
    envelope = inf.read_json(path)
    if digest(envelope["data"]) != envelope["sha256"]:
        raise ValueError(f"Damaged record: {path.name}")
    return envelope["data"]


def result_path(directory, cat, name):
    return directory / f"{cat}__{name.lower().replace(' ', '_')}.json"


def check_record(record, cat, name, warm, test, signature):
    ns = np.asarray(record["ns"])
    if (record["category"] != cat or record["model"] != name or record["protocol"] != signature
            or record["test_ids"] != test or [r[0] for r in record["validation"]] != warm
            or ns.shape != (PASSES, len(test)) or ns.dtype.kind not in "iu" or np.any(ns <= 0)
            or not all(0 < record[k] < float("inf") for k in ("peak_gpu_mib", "peak_process_rss_mib", "state_mib"))):
        raise ValueError(f"Inconsistent benchmark result: {cat}, {name}")


def summarize(record):
    ms = np.asarray(record["ns"], dtype=np.float64).ravel() / 1e6
    return dict(category=record["category"], model=record["model"], calls=len(ms),
                median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                images_per_s=float(1000 / ms.mean()),
                peak_gpu_mib=record["peak_gpu_mib"], peak_process_rss_mib=record["peak_process_rss_mib"],
                state_mib=record["state_mib"], prepared_inputs_mib=record["prepared_inputs_mib"],
                warmup_max_error=max(abs(a-b) for _, a, b in record["validation"]))


def prepare_job(study, cat, references, folder):
    """Prepare identical, ordered CPU inputs once for all five workers."""
    warm, test = image_ids(study, cat)
    path = folder / "inputs.npy"
    images = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                      shape=(len(warm) + len(test), 3, 224, 224))
    for index, key in enumerate(warm + test):
        images[index] = inf.prepare_image(inf.DATA / key)
    images.flush()
    del images
    ref_dir = references / cat
    expected = inf.read_json(ref_dir / "complete.json")["reference.npz"]
    ref = inf.checked(ref_dir / "reference.npz", expected)
    (folder / "reference.npz").write_bytes(ref.read_bytes())
    inf.checked(folder / "reference.npz", expected)


def run_category(study, cat, references, destination, protocol):
    """Each finished configuration becomes a recoverable Drive checkpoint."""
    signature = digest(protocol)
    if digest(read_record(destination / "protocol.json")) != signature:
        raise ValueError("The selected run uses a different protocol")
    warm, test = image_ids(study, cat)
    summaries = []
    offset = study.categories.index(cat) % len(inf.MODELS)
    order = inf.MODELS[offset:] + inf.MODELS[:offset]
    with tempfile.TemporaryDirectory(prefix="timing-") as temp:
        folder = Path(temp)
        for name in order:
            path = result_path(destination, cat, name)
            if path.exists():
                record = read_record(path)
                status = "verified"
            else:
                if not (folder / "inputs.npy").exists():
                    prepare_job(study, cat, references, folder)
                    inf.checked(folder / "reference.npz", protocol["references"][cat])
                work = folder / str(inf.MODELS.index(name))
                work.mkdir()
                for file in ("inputs.npy", "reference.npz"):
                    os.link(folder / file, work / file)
                print(f"Timing {cat} / {name}", flush=True)
                env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
                child = subprocess.run([sys.executable, "-m", "data_tools.benchmark",
                                        cat, name, str(work)], cwd=inf.ROOT, env=env,
                                       capture_output=True, text=True)
                if child.returncode:
                    raise RuntimeError(f"{cat} / {name}: worker exit {child.returncode}\n"
                                       + (child.stderr or child.stdout)[-2500:])
                record = inf.read_json(work / "result.json")
                record["protocol"] = signature
                check_record(record, cat, name, warm, test, signature)
                save_new(path, record)
                record = read_record(path)
                status = "saved"
            check_record(record, cat, name, warm, test, signature)
            summary = summarize(record)
            summaries.append(summary)
            print(f"{cat} / {name} | {summary['calls']} calls | "
                  f"median {summary['median_ms']:.3f} ms | {status}", flush=True)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=sorted(inf.ASSETS))
    parser.add_argument("model", choices=inf.MODELS)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    run_worker(args.category, args.model, args.job)
