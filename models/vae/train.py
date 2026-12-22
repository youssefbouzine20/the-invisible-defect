import os
import time
import argparse
import torch
import torch.optim as optim

try:
    from .models.vae import ConvVAE
    from .losses.ssim_loss import LightingAwareVAELoss, ssim
    from .dataset import get_dataloaders, MVTEC_CATEGORIES
except ImportError:
    from models.vae import ConvVAE
    from losses.ssim_loss import LightingAwareVAELoss, ssim
    from dataset import get_dataloaders, MVTEC_CATEGORIES


def parse_args():
    parser = argparse.ArgumentParser(description="Train ConvVAE for MVTec AD anomaly detection (any/all categories)")
    parser.add_argument("--data_dir", type=str, default="./data/raw/mvtec-ad", help="MVTec AD root containing category folders")
    parser.add_argument("--splits_dir", type=str, default="./splits", help="Directory holding <category>.json benchmark splits")
    parser.add_argument("--categories", type=str, default="all", help="'all' or comma-separated category names")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs per category")
    parser.add_argument("--batch_size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate for AdamW")
    parser.add_argument("--latent_dim", type=int, default=128, help="Latent space dimensionality")
    parser.add_argument("--alpha_l1", type=float, default=1.0)
    parser.add_argument("--beta_ssim", type=float, default=1.0)
    parser.add_argument("--gamma_grad", type=float, default=0.5)
    parser.add_argument("--kl_weight", type=float, default=0.0003, help="Target KL regularisation weight")
    parser.add_argument("--kl_warmup_epochs", type=int, default=25, help="Epochs for monotonic KL annealing")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Root checkpoint directory")
    parser.add_argument("--device", type=str, default="cuda", help="cuda | cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_categories(spec: str):
    if spec.strip().lower() == "all":
        return list(MVTEC_CATEGORIES)
    return [c.strip() for c in spec.split(",") if c.strip()]


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running = {"total": 0.0, "l1": 0.0, "ssim": 0.0, "grad": 0.0, "kl": 0.0}
    for batch_images in loader:
        batch_images = batch_images.to(device)
        optimizer.zero_grad(set_to_none=True)

        recon, mu, logvar = model(batch_images)
        assert recon.shape == batch_images.shape
        loss, metrics = criterion(recon, batch_images, mu, logvar)

        loss.backward()
        optimizer.step()

        bs = batch_images.size(0)
        running["total"] += metrics["loss_total"] * bs
        running["l1"] += metrics["loss_l1"] * bs
        running["ssim"] += metrics["loss_ssim"] * bs
        running["grad"] += metrics["loss_grad"] * bs
        running["kl"] += metrics["kl_div"] * bs

    n = max(len(loader.dataset), 1)
    return {k: v / n for k, v in running.items()}


def validate(model, loader, device):
    model.eval()
    val_loss = 0.0
    with torch.inference_mode():
        for val_images in loader:
            val_images = val_images.to(device)
            recon, _, _ = model(val_images)
            loss = torch.nn.functional.l1_loss(recon, val_images) + (1.0 - ssim(recon, val_images))
            val_loss += loss.item() * val_images.size(0)
    return val_loss / max(len(loader.dataset), 1)


def train_category(category, args, device):
    """Train one ConvVAE on a single MVTec category. Returns a summary dict."""
    torch.manual_seed(args.seed)
    train_loader, val_loader, test_loader = get_dataloaders(
        category=category,
        dataset_root=args.data_dir,
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        image_size=224,
        seed=args.seed,
    )

    model = ConvVAE(latent_dim=args.latent_dim, in_channels=3).to(device)
    criterion = LightingAwareVAELoss(
        alpha_l1=args.alpha_l1,
        beta_ssim=args.beta_ssim,
        gamma_grad=args.gamma_grad,
        kl_weight=args.kl_weight,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    ckpt_dir = os.path.join(args.checkpoint_dir, category)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"best_vae_{category}.pth")

    best_val = float("inf")
    best_epoch = 0
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        criterion.kl_weight = min(args.kl_weight, args.kl_weight * (epoch / max(args.kl_warmup_epochs, 1)))
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        val_loss = validate(model, val_loader, device)
        history.append({"epoch": epoch, "train_total": train_metrics["total"], "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "latent_dim": args.latent_dim,
                "val_loss": best_val,
                "category": category,
            }, ckpt_path)

        if epoch % 15 == 0 or epoch == 1:
            print(f"    [{category}] epoch {epoch:03d}/{args.epochs} | "
                  f"train {train_metrics['total']:.4f} | val {val_loss:.4f} | best {best_val:.4f}")

    minutes = (time.time() - start) / 60.0
    print(f"  [done] {category}: best val {best_val:.4f} @ epoch {best_epoch} | {minutes:.1f} min | {ckpt_path}")
    return {
        "category": category,
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "n_test": len(test_loader.dataset),
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "minutes": minutes,
        "checkpoint": ckpt_path,
        "history": history,
    }


def main():
    args = parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    categories = resolve_categories(args.categories)
    print(f"[*] Device: {device} | Categories ({len(categories)}): {', '.join(categories)}")

    summaries = []
    for category in categories:
        print(f"\n===== Training category: {category} =====")
        summaries.append(train_category(category, args, device))

    print("\n===== TRAINING SUMMARY (all categories) =====")
    for s in summaries:
        print(f"  {s['category']:<12} best_val={s['best_val_loss']:.4f} @ep{s['best_epoch']:<4} "
              f"(train {s['n_train']} / val {s['n_val']} / test {s['n_test']}) {s['minutes']:.1f} min")


if __name__ == "__main__":
    main()
