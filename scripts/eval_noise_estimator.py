"""
Evaluate the learned noise-level estimator (SigmaNet) against Donoho's MAD baseline.

For each sigma of a log-spaced grid, clean Sentinel-2 images are corrupted with
Gaussian noise (fixed seed) and the script reports:
    - the mean relative error |sigma_hat - sigma| / sigma of SigmaNet and of Donoho's estimator,
    - the PSNR of the frozen DRUNet when it is given the oracle sigma, the SigmaNet
      sigma and the Donoho sigma.
Outputs: results.csv and calibration.png (sigma_hat vs sigma, log-log) in --out-dir.

By default the images are the last --n-images of the dataset. To evaluate on the
images held out during training, use the training dataset and the same value as
the training --n-val (64 by default).

Example
-------
    python scripts/eval_noise_estimator.py --sigma-net checkpoints/sigma_net/best.pth \
        --denoiser checkpoints/checkpoint_epoch_DRUNetFixVar_1495.pth
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no display on the cluster
import matplotlib.pyplot as plt
import torch

import deepinv as dinv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import load_pairs, normalize_batch     # noqa: E402
from models.drunet import load_drunet                  # noqa: E402
from models.noise_estimator import load_sigma_net      # noqa: E402
from scripts.noise_baseline import donoho_sigma        # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sigma-net", required=True, help="SigmaNet checkpoint (best.pth)")
    p.add_argument("--denoiser", required=True, help="fine-tuned DRUNet checkpoint")
    p.add_argument("--dataset", default=str(ROOT / "data" / "T_Lhasa_L2S_RealDataset_full.pt"))
    p.add_argument("--n-images", type=int, default=64, help="evaluate on the last N images of the dataset")
    p.add_argument("--sigma-min", type=float, default=None, help="default: value used to train SigmaNet")
    p.add_argument("--sigma-max", type=float, default=None, help="default: value used to train SigmaNet")
    p.add_argument("--n-sigmas", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(ROOT / "results" / "noise_estimator_eval"))
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sigma_net, checkpoint = load_sigma_net(args.sigma_net, device)
    denoiser = load_drunet(args.denoiser, device, freeze=True)

    train_args = checkpoint.get("args", {})
    sigma_min = args.sigma_min if args.sigma_min is not None else train_args["sigma_min"]
    sigma_max = args.sigma_max if args.sigma_max is not None else train_args["sigma_max"]
    sigmas = torch.logspace(math.log10(sigma_min), math.log10(sigma_max), args.n_sigmas).tolist()

    _, references = load_pairs(args.dataset)
    images = normalize_batch(references[-args.n_images:])
    print(f"Device: {device} | images: {tuple(images.shape)} | sigma grid: {[round(s, 4) for s in sigmas]}")

    psnr_metric = dinv.metric.PSNR()
    generator = torch.Generator().manual_seed(args.seed)
    rows = []
    points = {"sigma": [], "sigmanet": [], "donoho": []}   # every estimate, for the calibration plot

    for sigma in sigmas:
        est = {"sigmanet": [], "donoho": []}
        psnr = {"oracle": [], "sigmanet": [], "donoho": []}
        for start in range(0, len(images), args.batch_size):
            x = images[start:start + args.batch_size].to(device)
            y = x + sigma * torch.randn(x.shape, generator=generator).to(device)

            sigma_by_method = {
                "oracle": torch.full((len(x),), sigma, device=device),
                "sigmanet": sigma_net(y),
                "donoho": donoho_sigma(y),
            }
            for name, sigma_hat in sigma_by_method.items():
                psnr[name].append(psnr_metric(denoiser(y, sigma_hat), x).cpu())
                if name != "oracle":
                    est[name].append(sigma_hat.cpu())

        est = {k: torch.cat(v) for k, v in est.items()}
        psnr = {k: torch.cat(v).mean().item() for k, v in psnr.items()}
        rows.append({
            "sigma": sigma,
            "rel_err_sigmanet": ((est["sigmanet"] - sigma).abs() / sigma).mean().item(),
            "rel_err_donoho": ((est["donoho"] - sigma).abs() / sigma).mean().item(),
            "psnr_oracle": psnr["oracle"],
            "psnr_sigmanet": psnr["sigmanet"],
            "psnr_donoho": psnr["donoho"],
        })
        points["sigma"] += [sigma] * len(images)
        points["sigmanet"] += est["sigmanet"].tolist()
        points["donoho"] += est["donoho"].tolist()

        r = rows[-1]
        print(f"sigma {sigma:.4f} | rel. err: SigmaNet {r['rel_err_sigmanet']:.1%}, Donoho {r['rel_err_donoho']:.1%} "
              f"| PSNR (dB): oracle {r['psnr_oracle']:.2f}, SigmaNet {r['psnr_sigmanet']:.2f}, "
              f"Donoho {r['psnr_donoho']:.2f}")

    # ----- CSV -----
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ----- Calibration plot -----
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(points["sigma"], points["donoho"], s=14, alpha=0.5, color="#d95f02", label="Donoho (MAD)")
    ax.scatter(points["sigma"], points["sigmanet"], s=14, alpha=0.5, color="#1b9e77", label="SigmaNet")
    ax.plot([sigma_min, sigma_max], [sigma_min, sigma_max], color="black", linewidth=1, linestyle="--",
            label="identity")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("true sigma")
    ax.set_ylabel("estimated sigma")
    ax.set_title(f"Noise-level calibration ({len(images)} images per sigma)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    plot_path = out_dir / "calibration.png"
    fig.savefig(plot_path, dpi=150)

    print(f"Saved {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
