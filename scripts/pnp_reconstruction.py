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

Example
-------
    python scripts/pnp_reconstruction.py --checkpoint checkpoints/checkpoint_epoch_DRUNetFixNoise01_1495.pth --n-iter 250
    python scripts/pnp_reconstruction.py --checkpoint checkpoints/checkpoint_epoch_DRUNetFixNoise01_1495.pth --n-iter 250 --real
"""

import argparse
import sys
import time
from pathlib import Path

import torch

import deepinv as dinv
from deepinv.loss.metric import SSIM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import load_pairs, normalize_batch   
from models.drunet import load_drunet                
from utils import operator_norm_sq                   


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="fine-tuned DRUNet checkpoint")
    p.add_argument("--n-iter", type=int, required=True, help="number of PnP iterations")
    p.add_argument("--real", action="store_true",
                   help="reconstruct from the true Landsat observations instead of synthetic ones")
    p.add_argument("--dataset", default=str(ROOT / "data" / "V_Lhasa_L2S_RealDataset.pt"))
    p.add_argument("--gamma", type=float, default=10.0, help="step size of the gradient step")
    p.add_argument("--lam", type=float, default=0.01,
                   help="regularization weight; the denoiser receives sigma = gamma * lam")
    p.add_argument("--blur-sigma", type=float, default=1.5, help="std of the Gaussian blur kernel (pixels)")
    p.add_argument("--down-factor", type=int, default=3, help="downsampling factor")
    p.add_argument("--save-dir", default=None, help="if set, save reconstructions.pt and comparison.png there")
    return p.parse_args()


def save_outputs(save_dir, y, x_rec, x_ref, title):
    """Save the reconstructions and an RGB comparison figure (observation / reconstruction / reference)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(x_rec.cpu(), save_dir / "reconstructions.pt")

    def rgb(img):   # channels [2, 1, 0] = RGB; square root brightens the display only
        return (img[[2, 1, 0]].clamp(0, 1) ** 0.5).permute(1, 2, 0).cpu().numpy()

    n = len(x_ref)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for i in range(n):
        for ax, img, name in zip(axes[i], (y[i], x_rec[i], x_ref[i]), ("Observation", "Reconstruction", "Sentinel-2")):
            ax.imshow(rgb(img))
            ax.set_title(f"{name} {i}")
            ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_dir / "comparison.png", dpi=150)
    print(f"Saved reconstructions.pt and comparison.png in {save_dir}")


@torch.no_grad()
def main():
    args = parse_args()
    device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # ----- Data: both sides normalized per image to [0, 1], as in the DRUNet training -----
    observations, references = load_pairs(args.dataset)
    x_ref = normalize_batch(references).to(device)            # (N, 4, 300, 300)

    # ----- Forward operator A = downsampling o blur -----
    blur = dinv.physics.Blur(
        dinv.physics.blur.gaussian_blur(sigma=args.blur_sigma, angle=0.0),
        device=device, padding="reflect",
    )
    downsampling = dinv.physics.Downsampling(
        img_size=tuple(x_ref.shape[1:]), factor=args.down_factor, device=device, padding="reflect",
    )
    physics = downsampling * blur   # blur first, then downsample

    lipschitz = operator_norm_sq(physics, (1, *x_ref.shape[1:]), device)
    if args.gamma >= 2 / lipschitz:
        print(f"Warning: gamma = {args.gamma} exceeds 2 / ||A||^2 = {2 / lipschitz:.3f}; "
              "the gradient step may diverge.")

    # ----- Observations -----
    if args.real:
        y = normalize_batch(observations).to(device)          # true Landsat, (N, 4, 100, 100)
    else:
        y = physics(x_ref)                                    # synthetic, y = A x
    mode = "real Landsat" if args.real else "synthetic"

    # ----- PnP -----
    denoiser = load_drunet(args.checkpoint, device, freeze=True)
    data_fidelity = dinv.optim.L2()   # f(x) = 1/2 ||A x - y||^2
    sigma = args.gamma * args.lam
    print(f"Device: {device} | observations: {mode} {tuple(y.shape)} | {args.n_iter} iterations | "
          f"gamma {args.gamma}, lambda {args.lam} -> denoiser sigma {sigma:g}")

    start = time.time()
    xk = physics.A_adjoint(y)         # initialization: back-projection A^T y
    for _ in range(args.n_iter):
        xk = xk - args.gamma * data_fidelity.grad(xk, y, physics)   # data-fidelity step
        xk = denoiser(xk, sigma)                                    # prior (denoising) step
    runtime = time.time() - start

    # ----- Metrics against the Sentinel-2 references -----
    psnr = dinv.metric.PSNR()(xk, x_ref).cpu()
    ssim = SSIM()(xk, x_ref).cpu()
    for i, (p, s) in enumerate(zip(psnr.tolist(), ssim.tolist())):
        print(f"Image {i}: PSNR {p:.2f} dB | SSIM {s:.4f}")
    print(f"Mean   : PSNR {psnr.mean():.2f} dB | SSIM {ssim.mean():.4f} | {runtime:.1f} s for {len(x_ref)} images")

    if args.save_dir is not None:
        save_outputs(args.save_dir, y, xk, x_ref, f"PnP on {mode} observations, {args.n_iter} iterations")


if __name__ == "__main__":
    main()
