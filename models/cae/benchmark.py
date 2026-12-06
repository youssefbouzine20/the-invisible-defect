"""Measure CAE score-and-map inference at batch size one."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from data_tools.preparation import category_image_ids, prepare_image

from .export import load_checkpoint
from .model import predict, reconstruction_error
from .normal_error import adjusted_prediction, adjusted_prediction_torch


def benchmark(root, checkpoint, device, reference_path=None, backend="numpy", clip=True):
    model, saved = load_checkpoint(checkpoint, device)
    category = saved["metadata"]["category"]
    manifest = Path("splits") / f"{category}.json"
    validation = category_image_ids(root, manifest, category, "validation")[:10]
    test = category_image_ids(root, manifest, category, "test")
    inputs = [torch.from_numpy(prepare_image(root / name)).unsqueeze(0) for name in test]
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(device)

    reference = None
    if reference_path is not None:
        with np.load(reference_path, allow_pickle=False) as archive:
            reference = archive["median"], archive["scale"]
        if backend == "torch":
            reference = tuple(torch.from_numpy(array).to(device) for array in reference)

    @torch.inference_mode()
    def score_on_cpu(image):
        image = image.to(device)
        if reference is not None:
            error = reconstruction_error(image, model(image))[0]
            if backend == "torch":
                score, heatmap = adjusted_prediction_torch(error, *reference, clip=clip)
                return score.cpu(), heatmap.cpu()
            return adjusted_prediction(error.cpu().numpy(), *reference, clip=clip)
        score, heatmap = predict(model, image)
        return score.cpu(), heatmap.cpu()

    for name in validation:
        score_on_cpu(torch.from_numpy(prepare_image(root / name)).unsqueeze(0))

    elapsed = []
    for _ in range(3):
        for image in inputs:
            if on_cuda:
                torch.cuda.synchronize(device)
            start = perf_counter()
            score_on_cpu(image)
            if on_cuda:
                torch.cuda.synchronize(device)
            elapsed.append((perf_counter() - start) * 1000)

    memory = psutil.Process().memory_info()
    peak_ram = getattr(memory, "peak_wset", None)
    if sys.platform in ("linux", "darwin"):
        import resource
        peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "linux":
            peak_ram *= 1024
    return {
        "category": category, "device": str(device), "gpu": torch.cuda.get_device_name(device) if on_cuda else None,
        "precision": "float32", "batch_size": 1, "cpu_threads": torch.get_num_threads(),
        "parameters": sum(param.numel() for param in model.parameters()),
        "scoring": "location-adjusted" if reference is not None else "raw",
        "normalization_backend": backend if reference is not None else None,
        "clipped": clip if reference is not None else None,
        "warmup_images": len(validation), "test_passes": 3, "measurements": len(elapsed),
        "median_ms": float(np.median(elapsed)), "p95_ms": float(np.percentile(elapsed, 95)),
        "peak_process_ram_bytes": peak_ram,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device) if on_cuda else None,
        "timing_scope": "prepared image in CPU memory to score and map in CPU memory",
        "ram_scope": "fresh process including prepared test inputs",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/raw/mvtec-ad"))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--reference", type=Path, help="Fitted normal-error reference for the same checkpoint.")
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--signed", action="store_true", help="Preserve negative adjusted errors.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but this PyTorch environment cannot access it.")
    if args.reference is None and (args.signed or args.backend == "torch"):
        parser.error("Adjusted scoring requires --reference.")
    results = benchmark(args.root, args.checkpoint, torch.device(args.device), args.reference, args.backend,
                        clip=not args.signed)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")
    print(f"Median {results['median_ms']:.3f} ms, p95 {results['p95_ms']:.3f} ms")
