import os
import time
import json
import argparse
import tracemalloc
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

try:
    from .models.vae import ConvVAE
    from .score import compute_anomaly_map, percentile_score
    from .dataset import MVTecTestDataset, MVTEC_CATEGORIES
except ImportError:
    from models.vae import ConvVAE
    from score import compute_anomaly_map, percentile_score
    from dataset import MVTecTestDataset, MVTEC_CATEGORIES


def _load_model(category, checkpoint_dir, latent_dim, device):
    path = os.path.join(checkpoint_dir, category, f"best_vae_{category}.pth")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = ConvVAE(latent_dim=latent_dim, in_channels=3).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def benchmark_category(category, args, device, transform):
    model = _load_model(category, args.checkpoint_dir, args.latent_dim, device)
    if model is None:
        print(f"  [!] {category}: no checkpoint — skipping benchmark.")
        return None

    test_ds = MVTecTestDataset(args.data_dir, category, image_size=224)
    if len(test_ds) == 0:
        return None
    sample_id = test_ds.samples[0]["sample_id"]
    image = transform(Image.open(os.path.join(args.data_dir, sample_id)).convert("RGB")).unsqueeze(0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tracemalloc.start()
    # Warm-ups (prepared input in CPU memory, batch size 1).
    with torch.inference_mode():
        for _ in range(args.warmup):
            t = image.to(device)
            recon, _, _ = model(t)
            _ = compute_anomaly_map(t, recon)

    latencies = []
    with torch.inference_mode():
        for _ in range(args.repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            t = image.to(device)
            recon, _, _ = model(t)
            heat = compute_anomaly_map(t, recon)
            score = percentile_score(heat, 99.5)

            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

    current, peak_host = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_gpu_mib = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    latencies = np.array(latencies)
    result = {
        "category": category,
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "peak_host_mib": float(peak_host / (1024 ** 2)),
        "peak_gpu_mib": float(peak_gpu_mib),
        "repeats": args.repeats,
        "score_sample": float(score),
    }
    print(f"  [{category:<11}] median {result['median_ms']:.3f} ms | p95 {result['p95_ms']:.3f} ms | "
          f"host {result['peak_host_mib']:.1f} MiB | GPU {result['peak_gpu_mib']:.2f} MiB")
    return result


def main():
    parser = argparse.ArgumentParser(description="Batch-1 latency and memory benchmark for ConvVAE (all categories)")
    parser.add_argument("--data_dir", type=str, default="./data/raw/mvtec-ad")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--categories", type=str, default="all")
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up iterations (not timed)")
    parser.add_argument("--repeats", type=int, default=50, help="Timed iterations")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default="./outputs/vae/benchmark.json")
    args = parser.parse_args()

    cats = list(MVTEC_CATEGORIES) if args.categories.strip().lower() == "all" \
        else [c.strip() for c in args.categories.split(",") if c.strip()]
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    print(f"[*] Batch-1 benchmark on {device} | warmup={args.warmup} repeats={args.repeats}")

    results = [r for r in (benchmark_category(c, args, device, transform) for c in cats) if r]
    if results:
        med = float(np.mean([r["median_ms"] for r in results]))
        summary = {
            "device": str(device),
            "median_of_category_medians_ms": med,
            "p95_max_ms": float(max(r["p95_ms"] for r in results)),
            "peak_gpu_mib_max": float(max(r["peak_gpu_mib"] for r in results)),
            "per_category": results,
        }
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n[*] Mean category median latency: {med:.3f} ms | peak GPU {summary['peak_gpu_mib_max']:.2f} MiB")
        print(f"[*] Saved -> {args.output}")


if __name__ == "__main__":
    main()
