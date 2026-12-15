"""
Plug-and-Play super-resolution of the validation images, with PSNR / SSIM.

For each (Landsat, Sentinel-2) pair of the dataset, a 300x300 image is
reconstructed from a 100x100 observation y and compared to the Sentinel-2
reference x:
    - default: synthetic observation y = A x (blur + downsampling of the reference),
    - --real : true Landsat observation, normalized to [0, 1] like the reference.

PnP proximal gradient descent, starting from x_0 = A^T y:
    z_k     = x_k - gamma * A^T (A x_k - y)
    x_{k+1} = D(z_k, sigma)          with sigma = gamma * lambda

With --sigma-net, the fixed sigma = gamma * lambda is replaced at every iteration
by a per-image estimate sigma_k = SigmaNet(z_k) of the noise level of z_k.

The images are processed in batches of --batch-size. Two modes, outputs written to --save-dir:
    - default (inspection of a few images, e.g. selected with --indices):
        comparison.png   observation / reconstruction / reference, with PSNR / SSIM per image
        convergence.png  ||x_{k+1} - x_k|| / ||x_0|| per image (log scale)
        metrics.json     run settings, mean and per-image PSNR / SSIM
    - --eval-only (whole dataset):
        convergence.png        mean ||x_{k+1} - x_k|| / ||x_0|| with its 10-90 % percentile band
        metrics.json           run settings, mean / std / min / max of PSNR and SSIM
        per_image_metrics.csv  PSNR / SSIM / last relative change of every image
In both modes, --save-recons also saves the reconstructions (reconstructions.pt).

Example
-------
    python scripts/pnp_reconstruction.py --checkpoint checkpoints/checkpoint_epoch_DRUNetFixNoise01_1495.pth --n-iter 250 \
        --save-dir runs/inspect
    python scripts/pnp_reconstruction.py --checkpoint checkpoints/checkpoint_epoch_DRUNetFixNoise01_1495.pth --n-iter 250 --real \
        --indices 3 17 42 --save-dir runs/inspect_real
    python scripts/pnp_reconstruction.py --checkpoint checkpoints/checkpoint_epoch_DRUNetFixNoise01_1495.pth --n-iter 250 \
        --sigma-net checkpoints/sigma_net/best.pth --eval-only --batch-size 16 --save-dir runs/eval_sigmanet
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

import deepinv as dinv
from deepinv.loss.metric import SSIM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import load_pairs, normalize_batch, operator_norm_sq
from models.drunet import load_drunet
from models.noise_estimator import load_sigma_net

MAX_FIGURE_IMAGES = 16   # above this, the per-image figures are unreadable: use --eval-only or --indices


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="fine-tuned DRUNet checkpoint")
    p.add_argument("--n-iter", type=int, required=True, help="number of PnP iterations")
    p.add_argument("--real", action="store_true",
                   help="reconstruct from the true Landsat observations instead of synthetic ones")
    p.add_argument("--dataset", default=str(ROOT / "data" / "V_Lhasa_L2S_RealDataset.pt"))
    p.add_argument("--indices", type=int, nargs="+", default=None,
                   help="indices of the images to reconstruct (default: the whole dataset)")
    p.add_argument("--eval-only", action="store_true",
                   help="dataset evaluation: aggregated metrics, per-image CSV and mean convergence curve, "
                        "no comparison figure")
    p.add_argument("--batch-size", type=int, default=16, help="number of images reconstructed at once")
    p.add_argument("--gamma", type=float, default=10.0, help="step size of the gradient step")
    p.add_argument("--lam", type=float, default=0.01,
                   help="regularization weight; the denoiser receives sigma = gamma * lam")
    p.add_argument("--sigma-net", default=None,
                   help="SigmaNet checkpoint; if set, sigma is estimated from z_k at every iteration "
                        "(per image) instead of using gamma * lam")
    p.add_argument("--blur-sigma", type=float, default=1.5, help="std of the Gaussian blur kernel (pixels)")
    p.add_argument("--down-factor", type=int, default=3, help="downsampling factor")
    p.add_argument("--save-dir", default=None, help="if set, save the figures and metrics there")
    p.add_argument("--save-recons", action="store_true",
                   help="also save the reconstructions (reconstructions.pt) in --save-dir")
    return p.parse_args()


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_comparison(save_dir, indices, y, x_rec, x_ref, psnr, ssim, title):
    """RGB comparison figure (observation / reconstruction / reference) with the per-image PSNR / SSIM."""
    plt = _pyplot()

    def rgb(img):   # channels [2, 1, 0] = RGB; square root brightens the display only
        return (img[[2, 1, 0]].clamp(0, 1) ** 0.5).permute(1, 2, 0).numpy()

    n = len(indices)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3.4 * n + 0.6), squeeze=False)
    for row, idx in enumerate(indices):
        titles = (f"Observation {idx}",
                  f"Reconstruction {idx}\nPSNR {psnr[row]:.2f} dB | SSIM {ssim[row]:.4f}",
                  f"Sentinel-2 {idx}")
        for ax, img, t in zip(axes[row], (y[row], x_rec[row], x_ref[row]), titles):
            ax.imshow(rgb(img))
            ax.set_title(t, fontsize=9)
            ax.axis("off")
    fig.suptitle(f"{title}\nMean PSNR {psnr.mean():.2f} dB | Mean SSIM {ssim.mean():.4f}")
    fig.tight_layout()
    fig.savefig(save_dir / "comparison.png", dpi=150)
    plt.close(fig)


def save_convergence(save_dir, rel_change, title, indices=None):
    """Plot ||x_{k+1} - x_k|| / ||x_0|| against k (log y-axis) in convergence.png.

    rel_change: (n_iter, N). With indices, one curve per image; without, the mean over
    the images with the 10-90 % percentile band.
    """
    plt = _pyplot()
    k = torch.arange(1, rel_change.shape[0] + 1).numpy()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if indices is not None:
        for col, idx in enumerate(indices):
            ax.plot(k, rel_change[:, col].numpy(), label=f"Image {idx}")
    else:
        low, high = torch.quantile(rel_change, torch.tensor([0.1, 0.9]), dim=1)
        ax.fill_between(k, low.numpy(), high.numpy(), alpha=0.3, label="10-90 % of the images")
        ax.plot(k, rel_change.mean(dim=1).numpy(), label=f"Mean over {rel_change.shape[1]} images")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"$\|x_{k+1} - x_k\| \,/\, \|x_0\|$")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_dir / "convergence.png", dpi=150)
    plt.close(fig)


def summary(values):
    return {"mean": values.mean().item(), "std": values.std().item() if len(values) > 1 else 0.0,
            "min": values.min().item(), "max": values.max().item()}


@torch.no_grad()
def main():
    args = parse_args()
    device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # ----- Data: both sides normalized per image to [0, 1], as in the DRUNet training -----
    observations, references = load_pairs(args.dataset)
    indices = args.indices if args.indices is not None else list(range(len(references)))
    if not args.eval_only and len(indices) > MAX_FIGURE_IMAGES:
        sys.exit(f"{len(indices)} images selected: the per-image figures are only made for at most "
                 f"{MAX_FIGURE_IMAGES} images. Use --eval-only for a dataset evaluation, "
                 "or --indices to pick a few images.")
    x_ref_all = normalize_batch(references[indices])            # (N, 4, 300, 300), on CPU
    y_real_all = normalize_batch(observations[indices]) if args.real else None
    mode = "real Landsat" if args.real else "synthetic"

    # ----- Forward operator A = downsampling o blur -----
    blur = dinv.physics.Blur(
        dinv.physics.blur.gaussian_blur(sigma=args.blur_sigma, angle=0.0),
        device=device, padding="reflect",
    )
    downsampling = dinv.physics.Downsampling(
        img_size=tuple(x_ref_all.shape[1:]), factor=args.down_factor, device=device, padding="reflect",
    )
    physics = downsampling * blur   # blur first, then downsample

    lipschitz = operator_norm_sq(physics, (1, *x_ref_all.shape[1:]), device)
    if args.gamma >= 2 / lipschitz:
        print(f"Warning: gamma = {args.gamma} exceeds 2 / ||A||^2 = {2 / lipschitz:.3f}; "
              "the gradient step may diverge.")

    # ----- PnP -----
    denoiser = load_drunet(args.checkpoint, device, freeze=True)
    data_fidelity = dinv.optim.L2()   # f(x) = 1/2 ||A x - y||^2
    psnr_metric, ssim_metric = dinv.metric.PSNR(), SSIM()
    if args.sigma_net is not None:
        sigma_net, _ = load_sigma_net(args.sigma_net, device)
        sigma_desc = f"sigma estimated by SigmaNet ({args.sigma_net}) at every iteration"
    else:
        sigma_net = None
        sigma_desc = f"lambda {args.lam} -> denoiser sigma {args.gamma * args.lam:g}"
    n_images = len(indices)
    print(f"Device: {device} | {n_images} images, {mode} observations, batches of {args.batch_size} | "
          f"{args.n_iter} iterations | gamma {args.gamma}, {sigma_desc}")

    psnr, ssim, rel_change, sigma_history, y_all, x_rec_all = [], [], [], [], [], []
    start = time.time()
    for b in range(0, n_images, args.batch_size):
        x_ref = x_ref_all[b:b + args.batch_size].to(device)
        y = y_real_all[b:b + args.batch_size].to(device) if args.real else physics(x_ref)   # synthetic: y = A x

        batch_rel_change, batch_sigmas = [], []   # (n_iter, B) each
        sigma = args.gamma * args.lam
        xk = physics.A_adjoint(y)                 # initialization: back-projection A^T y
        x0_norm = xk.flatten(1).norm(dim=1)
        for _ in range(args.n_iter):
            x_prev = xk
            xk = xk - args.gamma * data_fidelity.grad(xk, y, physics)   # data-fidelity step
            if sigma_net is not None:
                sigma = sigma_net(xk)                                   # per-image estimate, shape (B,)
                batch_sigmas.append(sigma.cpu())
            xk = denoiser(xk, sigma)                                    # prior (denoising) step
            batch_rel_change.append(((xk - x_prev).flatten(1).norm(dim=1) / x0_norm).cpu())

        psnr.append(psnr_metric(xk, x_ref).cpu())
        ssim.append(ssim_metric(xk, x_ref).cpu())
        rel_change.append(torch.stack(batch_rel_change))
        if batch_sigmas:
            sigma_history.append(torch.stack(batch_sigmas))
        if not args.eval_only:
            y_all.append(y.cpu())
        if args.save_recons or not args.eval_only:
            x_rec_all.append(xk.cpu())
        done = min(b + args.batch_size, n_images)
        print(f"  {done}/{n_images} images | {time.time() - start:.0f} s | "
              f"batch mean PSNR {psnr[-1].mean():.2f} dB, SSIM {ssim[-1].mean():.4f}", flush=True)
    runtime = time.time() - start

    psnr, ssim = torch.cat(psnr), torch.cat(ssim)
    rel_change = torch.cat(rel_change, dim=1)                           # (n_iter, N)
    sigma_history = torch.cat(sigma_history, dim=1) if sigma_history else None

    # ----- Report -----
    if sigma_history is not None:
        print(f"SigmaNet sigma (mean over images): first iteration {sigma_history[0].mean():.4f} | "
              f"last iteration {sigma_history[-1].mean():.4f} | "
              f"range over all iterations [{sigma_history.min():.4f}, {sigma_history.max():.4f}]")
    if not args.eval_only:
        for idx, p, s in zip(indices, psnr.tolist(), ssim.tolist()):
            print(f"Image {idx}: PSNR {p:.2f} dB | SSIM {s:.4f}")
    print(f"Last relative change ||x_(k+1) - x_k|| / ||x_0|| (mean over images): {rel_change[-1].mean():.3e}")
    print(f"Mean   : PSNR {psnr.mean():.2f} dB (std {summary(psnr)['std']:.2f}) | "
          f"SSIM {ssim.mean():.4f} (std {summary(ssim)['std']:.4f}) | {runtime:.1f} s for {n_images} images")

    if args.save_dir is None:
        return

    # ----- Outputs -----
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    title = f"PnP on {mode} observations, {args.n_iter} iterations"
    if sigma_net is not None:
        title += ", SigmaNet sigma"

    metrics = {
        "mode": mode,
        "eval_only": args.eval_only,
        "dataset": args.dataset,
        "n_images": n_images,
        "checkpoint": args.checkpoint,
        "n_iter": args.n_iter,
        "gamma": args.gamma,
        "lam": None if sigma_net is not None else args.lam,
        "sigma_net": args.sigma_net,
        "blur_sigma": args.blur_sigma,
        "down_factor": args.down_factor,
        "runtime_s": runtime,
        "psnr": summary(psnr),
        "ssim": summary(ssim),
        "final_rel_change": summary(rel_change[-1]),
    }
    per_image = [{"index": idx, "psnr": p, "ssim": s, "final_rel_change": r}
                 for idx, p, s, r in zip(indices, psnr.tolist(), ssim.tolist(), rel_change[-1].tolist())]

    if args.eval_only:
        with open(save_dir / "per_image_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=per_image[0].keys())
            writer.writeheader()
            writer.writerows(per_image)
        save_convergence(save_dir, rel_change, title)
        saved = ["metrics.json", "per_image_metrics.csv", "convergence.png"]
    else:
        metrics["per_image"] = per_image
        save_comparison(save_dir, indices, torch.cat(y_all), torch.cat(x_rec_all), x_ref_all, psnr, ssim, title)
        save_convergence(save_dir, rel_change, title, indices=indices)
        saved = ["metrics.json", "comparison.png", "convergence.png"]

    with open(save_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    if args.save_recons:
        torch.save({"indices": indices, "reconstructions": torch.cat(x_rec_all)}, save_dir / "reconstructions.pt")
        saved.append("reconstructions.pt")
    if sigma_history is not None:
        torch.save(sigma_history, save_dir / "sigma_history.pt")
        saved.append("sigma_history.pt (n_iter, N)")
    print(f"Saved {', '.join(saved)} in {save_dir}")


if __name__ == "__main__":
    main()
