"""
Train SigmaNet, a noise-level (sigma) predictor for the frozen 4-band DRUNet.

Pipeline overview
-----------------
1. Load the clean Sentinel-2 references and normalize them exactly as for the
   DRUNet training (per-image min-max to [0, 1]). The last --n-val images are
   held out for validation.
2. Training samples: random crops + flips/rot90, sigma drawn log-uniformly in
   [--sigma-min, --sigma-max], y = x + sigma * n with n ~ N(0, 1).
3. Loss: asymmetric squared error on log(sigma) (under-estimation costs more),
   plus an optional reconstruction term through the frozen DRUNet (--lambda-rec).
4. Validation: full-size images, fixed noise, fixed log-spaced sigma grid.
   The checkpoint with the lowest mean |log error| is kept as best.pth.

Example
-------
    python training/train_noise_estimator.py --dataset data/T_Lhasa_L2S_RealDataset_full.pt
    python training/train_noise_estimator.py --n-images 40 --n-val 8 --n-iters 20 --val-every 10   # smoke test
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import load_pairs, normalize_batch   # noqa: E402
from models.drunet import load_drunet                # noqa: E402
from models.noise_estimator import SigmaNet          # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Data
    p.add_argument("--dataset", default=str(ROOT / "data" / "T_Lhasa_L2S_RealDataset_full.pt"),
                   help="saved (observations, references) dataset; only the references are used")
    p.add_argument("--save-dir", default=str(ROOT / "checkpoints" / "sigma_net"),
                   help="checkpoints and TensorBoard logs are written here")
    p.add_argument("--n-images", type=int, default=None, help="debug: only use the first N images")
    p.add_argument("--n-val", type=int, default=64, help="number of images (the last ones) held out for validation")
    p.add_argument("--crop", type=int, default=128, help="training crop size")
    # Noise range
    p.add_argument("--sigma-min", type=float, default=0.01, help="lowest noise std (images are in [0, 1])")
    p.add_argument("--sigma-max", type=float, default=0.5, help="highest noise std")
    p.add_argument("--n-val-sigmas", type=int, default=8, help="size of the log-spaced validation sigma grid")
    # Model
    p.add_argument("--pool", choices=["mean", "median"], default="mean", help="pooling of the log-sigma map")
    p.add_argument("--haar", action="store_true", help="concatenate a fixed Haar HH high-pass to the input")
    # Loss
    p.add_argument("--alpha", type=float, default=0.3,
                   help="weight of over-estimation errors; under-estimation gets 1 - alpha")
    p.add_argument("--lambda-rec", type=float, default=0.0,
                   help="weight of MSE(DRUNet(y, sigma_hat), x); needs --denoiser-checkpoint")
    p.add_argument("--denoiser-checkpoint", default=None, help="fine-tuned DRUNet, used only if --lambda-rec > 0")
    # Optimization
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-iters", type=int, default=50_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision (it is only used on GPU)")
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if not 0 < args.sigma_min < args.sigma_max:
        p.error("need 0 < --sigma-min < --sigma-max")
    if args.lambda_rec > 0 and args.denoiser_checkpoint is None:
        p.error("--lambda-rec > 0 needs --denoiser-checkpoint")
    return args


def sample_batch(images, batch_size, crop):
    """Random crops with random horizontal flip and 90-degree rotation. images: (N, C, H, W)."""
    n, _, h, w = images.shape
    idx = torch.randint(n, (batch_size,)).tolist()
    tops = torch.randint(h - crop + 1, (batch_size,)).tolist()
    lefts = torch.randint(w - crop + 1, (batch_size,)).tolist()
    flips = (torch.rand(batch_size) < 0.5).tolist()
    rots = torch.randint(4, (batch_size,)).tolist()

    patches = []
    for i, top, left, flip, k in zip(idx, tops, lefts, flips, rots):
        patch = images[i, :, top:top + crop, left:left + crop]
        if flip:
            patch = patch.flip(-1)
        patches.append(torch.rot90(patch, k, dims=(-2, -1)))
    return torch.stack(patches)


def asymmetric_log_loss(log_sigma_hat, log_sigma, alpha):
    """w * (log sigma_hat - log sigma)^2 with w = 1 - alpha when under-estimating, alpha otherwise."""
    error = log_sigma_hat - log_sigma
    weight = torch.where(error < 0, 1.0 - alpha, alpha)
    return (weight * error ** 2).mean()


@torch.no_grad()
def validate(model, images, noise, sigmas, batch_size=16):
    """Mean |log sigma_hat - log sigma| over all validation images and all sigmas of the grid."""
    model.eval()
    abs_errors = []
    for sigma in sigmas:
        for start in range(0, len(images), batch_size):
            y = images[start:start + batch_size] + sigma * noise[start:start + batch_size]
            abs_errors.append((model.log_sigma(y) - math.log(sigma)).abs())
    model.train()
    return torch.cat(abs_errors).mean().item()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        import deepinv as dinv
        device = torch.device(dinv.utils.get_freer_gpu())
    else:
        device = torch.device("cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Device: {device} | mixed precision: {use_amp}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(save_dir / "tensorboard"))
    except ImportError:
        writer = None
        print("Warning: tensorboard is not installed, metrics are only printed (pip install tensorboard).")

    # -------------------------------------------------------------------------
    # 1. Data: clean references, same normalization as the DRUNet training
    # -------------------------------------------------------------------------
    _, references = load_pairs(args.dataset)
    references = normalize_batch(references[:args.n_images])
    if not 0 < args.n_val < len(references):
        raise SystemExit(f"--n-val must be between 1 and {len(references) - 1}")
    if args.crop > min(references.shape[-2:]):
        raise SystemExit(f"--crop {args.crop} is larger than the images {tuple(references.shape[-2:])}")

    train_images = references[:-args.n_val].to(device)
    val_images = references[-args.n_val:].to(device)
    # Fixed validation noise (own generator, so it does not depend on the training RNG).
    val_noise = torch.randn(val_images.shape, generator=torch.Generator().manual_seed(args.seed)).to(device)
    val_sigmas = torch.logspace(math.log10(args.sigma_min), math.log10(args.sigma_max), args.n_val_sigmas).tolist()
    print(f"Train images: {tuple(train_images.shape)} | validation images: {tuple(val_images.shape)}")
    print(f"Sigma range: [{args.sigma_min}, {args.sigma_max}] | validation grid: {[round(s, 4) for s in val_sigmas]}")

    # -------------------------------------------------------------------------
    # 2. Models: SigmaNet (trained) and, if needed, the frozen DRUNet
    # -------------------------------------------------------------------------
    model = SigmaNet(c_in=references.shape[1], pool=args.pool, haar=args.haar).to(device)
    denoiser = load_drunet(args.denoiser_checkpoint, device, freeze=True) if args.lambda_rec > 0 else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.n_iters)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # -------------------------------------------------------------------------
    # 3. Training
    # -------------------------------------------------------------------------
    log_min, log_max = math.log(args.sigma_min), math.log(args.sigma_max)
    best_val = float("inf")
    start = time.time()
    model.train()

    for it in range(1, args.n_iters + 1):
        x = sample_batch(train_images, args.batch_size, args.crop)
        log_sigma = torch.empty(args.batch_size, device=device).uniform_(log_min, log_max)   # log-uniform sigma
        y = x + log_sigma.exp().view(-1, 1, 1, 1) * torch.randn_like(x)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            log_sigma_hat = model.log_sigma(y).float()
            loss = loss_sigma = asymmetric_log_loss(log_sigma_hat, log_sigma, args.alpha)
            if denoiser is not None:
                # The DRUNet is frozen: gradients flow through it into SigmaNet only.
                loss_rec = F.mse_loss(denoiser(y, log_sigma_hat.exp()).float(), x)
                loss = loss_sigma + args.lambda_rec * loss_rec

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if it % args.log_every == 0 or it == 1:
            lr = scheduler.get_last_lr()[0]
            message = f"it {it}/{args.n_iters} | loss {loss.item():.4e}"
            if denoiser is not None:
                message += f" (sigma {loss_sigma.item():.4e}, rec {loss_rec.item():.4e})"
            print(f"{message} | lr {lr:.2e} | {time.time() - start:.0f}s", flush=True)
            if writer is not None:
                writer.add_scalar("train/loss", loss.item(), it)
                writer.add_scalar("train/loss_sigma", loss_sigma.item(), it)
                writer.add_scalar("train/lr", lr, it)
                if denoiser is not None:
                    writer.add_scalar("train/loss_rec", loss_rec.item(), it)

        # ---------------------------------------------------------------------
        # 4. Validation + checkpoints
        # ---------------------------------------------------------------------
        if it % args.val_every == 0 or it == args.n_iters:
            val_error = validate(model, val_images, val_noise, val_sigmas)
            is_best = val_error < best_val
            best_val = min(best_val, val_error)
            print(f"it {it}/{args.n_iters} | validation mean |log error| {val_error:.4f}"
                  f"{' (best)' if is_best else ''}", flush=True)
            if writer is not None:
                writer.add_scalar("val/mean_abs_log_error", val_error, it)

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": model.config,
                "iteration": it,
                "val_mean_abs_log_error": val_error,
                "args": vars(args),
            }
            torch.save(checkpoint, save_dir / "last.pth")
            if is_best:
                torch.save(checkpoint, save_dir / "best.pth")

    if writer is not None:
        writer.close()
    print(f"Done. Best validation mean |log error|: {best_val:.4f} -> {save_dir / 'best.pth'}")


if __name__ == "__main__":
    main()
