import os
import json
import time
import argparse
import platform
import subprocess
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
except ImportError:
    roc_auc_score = None
    average_precision_score = None

try:
    from .models.vae import ConvVAE
    from .score import compute_anomaly_map, percentile_score, LocationReference
    from .dataset import load_split_ids, MVTecTestDataset, MVTEC_CATEGORIES
except ImportError:
    from models.vae import ConvVAE
    from score import compute_anomaly_map, percentile_score, LocationReference
    from dataset import load_split_ids, MVTecTestDataset, MVTEC_CATEGORIES


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def _eval_transform(image_size: int = 224):
    return transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])


def _load_checkpoint(category, checkpoint_dir, latent_dim, device):
    path = os.path.join(checkpoint_dir, category, f"best_vae_{category}.pth")
    if not os.path.exists(path):
        return None, path
    ckpt = torch.load(path, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = ConvVAE(latent_dim=latent_dim, in_channels=3).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, path


def export_category(category, args, device):
    """Score validation + test samples for one category and return (records, metrics)."""
    model, ckpt_path = _load_checkpoint(category, args.checkpoint_dir, args.latent_dim, device)
    if model is None:
        print(f"  [!] {category}: checkpoint not found at {ckpt_path} — skipping.")
        return [], None

    transform = _eval_transform(224)
    dataset_root = args.data_dir

    split = load_split_ids(os.path.join(args.splits_dir, f"{category}.json"), category)
    if split is None:
        print(f"  [!] {category}: split file missing — using directory scan for validation.")
        train_ids, val_ids = [], []
    else:
        train_ids, val_ids = split

    test_ds = MVTecTestDataset(dataset_root, category, image_size=224)

    # --- Step 1: fit the location-specific nominal reference on healthy fitting images ---
    ref = None
    if args.use_location_adjust and len(train_ids) > 0:
        fit_maps = []
        with torch.inference_mode():
            for sid in train_ids:
                t = transform(Image.open(os.path.join(dataset_root, sid)).convert("RGB")).unsqueeze(0).to(device)
                recon, _, _ = model(t)
                fit_maps.append(compute_anomaly_map(t, recon, sigma=args.sigma))
        ref = LocationReference.fit(np.stack(fit_maps, axis=0), floor=0.01)

    # --- Step 2: score validation (nominal) samples ---
    records, val_scores, val_adj_scores = [], [], []
    with torch.inference_mode():
        for sid in val_ids:
            t = transform(Image.open(os.path.join(dataset_root, sid)).convert("RGB")).unsqueeze(0).to(device)
            recon, _, _ = model(t)
            heat = compute_anomaly_map(t, recon, sigma=args.sigma)
            score = percentile_score(heat, 99.5)
            adj = ref.adjusted_score(heat) if ref is not None else score
            val_scores.append(score)
            val_adj_scores.append(adj)

            rel = os.path.splitext(os.path.relpath(sid, category))[0]
            map_rel = f"maps/{category}/{rel}.npy".replace("\\", "/")
            full = os.path.join(args.run_dir, map_rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            np.save(full, heat)

            records.append({
                "sample_id": sid.replace("\\", "/"),
                "category": category,
                "split": "validation",
                "defect_type": "good",
                "label": 0,
                "anomaly_score": score,
                "adjusted_score": adj,
                "map_path": map_rel,
            })

        # --- Step 3: score test samples with native masks ---
        test_labels, test_scores, test_adj = [], [], []
        test_pix_labels, test_pix_scores = [], []
        for i in range(len(test_ds)):
            image, mask, label, defect_type, sample_id = test_ds[i]
            t = image.unsqueeze(0).to(device)
            recon, _, _ = model(t)
            heat = compute_anomaly_map(t, recon, sigma=args.sigma)
            score = percentile_score(heat, 99.5)
            adj = ref.adjusted_score(heat) if ref is not None else score

            rel = os.path.splitext(os.path.relpath(sample_id, category))[0]
            map_rel = f"maps/{category}/{rel}.npy".replace("\\", "/")
            full = os.path.join(args.run_dir, map_rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            np.save(full, heat)

            records.append({
                "sample_id": sample_id.replace("\\", "/"),
                "category": category,
                "split": "test",
                "defect_type": defect_type,
                "label": int(label),
                "anomaly_score": score,
                "adjusted_score": adj,
                "map_path": map_rel,
            })
            test_labels.append(int(label))
            test_scores.append(score)
            test_adj.append(adj)
            test_pix_labels.extend(mask.squeeze().numpy().ravel().astype(np.uint8))
            test_pix_scores.extend(heat.ravel())

    metrics = {
        "category": category,
        "n_val": len(val_ids),
        "n_test": len(test_ds),
        "n_train": len(train_ids),
        "val_nominal_mean": float(np.mean(val_scores)) if val_scores else 0.0,
        "val_nominal_max": float(np.max(val_scores)) if val_scores else 0.0,
        "val_threshold_95": float(np.percentile(val_scores, 95)) if val_scores else 0.0,
        "val_threshold_99": float(np.percentile(val_scores, 99)) if val_scores else 0.0,
        "image_auroc": None,
        "adjusted_image_auroc": None,
        "pixel_auroc": None,
    }
    if roc_auc_score is not None and len(set(test_labels)) > 1:
        metrics["image_auroc"] = float(roc_auc_score(test_labels, test_scores) * 100.0)
        metrics["adjusted_image_auroc"] = float(roc_auc_score(test_labels, test_adj) * 100.0)
        metrics["pixel_auroc"] = float(roc_auc_score(test_pix_labels, test_pix_scores) * 100.0)

    print(f"  [{category:<11}] val {metrics['n_val']:>3} test {metrics['n_test']:>3} | "
          f"Image AUROC {metrics['image_auroc']} | Adj Image AUROC {metrics['adjusted_image_auroc']} | "
          f"Pixel AUROC {metrics['pixel_auroc']}")
    return records, metrics


def export():
    parser = argparse.ArgumentParser(description="Export ConvVAE anomaly predictions for all MVTec categories")
    parser.add_argument("--data_dir", type=str, default="./data/raw/mvtec-ad")
    parser.add_argument("--splits_dir", type=str, default="./splits")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--categories", type=str, default="all", help="'all' or comma-separated categories")
    parser.add_argument("--run_id", type=str, default="run-01")
    parser.add_argument("--output_root", type=str, default="./outputs/vae")
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--sigma", type=float, default=2.0, help="Gaussian smoothing width of the anomaly map")
    parser.add_argument("--use_location_adjust", action="store_true",
                        help="Also compute the location-adjusted image score")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.categories.strip().lower() == "all":
        cats = list(MVTEC_CATEGORIES)
    else:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    args.run_dir = os.path.join(args.output_root, args.run_id)
    os.makedirs(args.run_dir, exist_ok=True)
    print(f"[*] Exporting ConvVAE predictions for {len(cats)} categories -> {args.run_dir} | device={device}")

    all_records, all_metrics = [], []
    start = time.time()
    for category in cats:
        recs, m = export_category(category, args, device)
        all_records.extend(recs)
        if m is not None:
            all_metrics.append(m)

    df = pd.DataFrame(all_records)
    csv_path = os.path.join(args.run_dir, "predictions.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[*] Saved {len(df)} prediction rows -> {csv_path}")

    def _mean(key):
        vals = [m[key] for m in all_metrics if m.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    run_info = {
        "model_name": "Convolutional Variational Autoencoder (ConvVAE)",
        "author": "Rime Khazraoui",
        "git_commit": get_git_commit(),
        "library_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "device": str(device),
        "run_id": args.run_id,
        "total_rows": int(len(df)),
        "categories_evaluated": [m["category"] for m in all_metrics],
        "mean_image_auroc": _mean("image_auroc"),
        "mean_adjusted_image_auroc": _mean("adjusted_image_auroc"),
        "mean_pixel_auroc": _mean("pixel_auroc"),
        "per_category": all_metrics,
        "training_settings": {
            "image_size": [3, 224, 224],
            "epochs": 150,
            "batch_size": 16,
            "optimizer": "AdamW",
            "learning_rate": 3e-4,
            "scheduler": "CosineAnnealingLR (eta_min=1e-6)",
            "loss": "L1 (1.0) + SSIM (1.0) + Sobel gradient (0.5) + annealed KL (0.0003, warmup 25 epochs)",
            "latent_dim": args.latent_dim,
            "augmentation": "RandomAffine(degrees=2, translate=(0.02, 0.02)) + ColorJitter(brightness=0.04, contrast=0.03)",
        },
        "scoring_rules": {
            "inference_mode": "Deterministic (latent mean mu decoded)",
            "anomaly_map": f"0.4*L1 + 0.4*(1-SSIM) + 0.2*Sobel, Gaussian smoothing sigma={args.sigma}",
            "image_anomaly_score": "99.5th percentile of the smoothed anomaly map",
            "adjusted_image_score": "top-1% mean of the location-adjusted map (computed on healthy fitting images)"
                                     if args.use_location_adjust else "disabled",
        },
    }
    with open(os.path.join(args.run_dir, "run.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    print(f"[*] Saved run metadata -> {os.path.join(args.run_dir, 'run.json')}")
    print(f"[*] Total time: {(time.time() - start) / 60:.2f} min")
    if run_info["mean_image_auroc"] is not None:
        print(f"\n[*] 15-category mean Image AUROC : {run_info['mean_image_auroc']:.2f}%")
        print(f"[*] 15-category mean Adj AUROC   : {run_info['mean_adjusted_image_auroc']:.2f}%")
        print(f"[*] 15-category mean Pixel AUROC : {run_info['mean_pixel_auroc']:.2f}%")


if __name__ == "__main__":
    export()
