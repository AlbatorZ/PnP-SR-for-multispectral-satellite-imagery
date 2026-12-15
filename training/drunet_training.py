"""
Fine-tuning a DRUNet denoiser on 4-channel Sentinel-2 images (server version of denoiser_training.py).

Pipeline overview
-----------------
1. Load a pretrained DRUNet and adapt its first/last layers to 4-channel images.
2. Load the clean reference images (Sentinel-2), clean them and normalize them to [0, 1].
3. Generate synthetic noisy measurements y = x + n, with n ~ N(0, sigma^2),
   using deepinv, and store the (clean, noisy) pairs in an HDF5 file.
4. Train the network to recover the clean image x from the noisy image y
   (MSE loss, plus with --regularization a penalty on the spectral norm of the Jacobian).
5. Save the model every --save-every epochs and at the last epoch.

With --debug, a progress line is printed every --log-every iterations with the
per-phase timings (data / forward / regularization / backward) and the GPU memory.

Example
-------
    python training/drunet_training.py --sigma 0.1 --save-dir checkpoints/drunet_sigma01
    python training/drunet_training.py --sigma 0.1 --regularization --lambda-fne 5e-5 \
        --save-dir checkpoints/drunet_sigma01_fne
    python training/drunet_training.py --n-epochs 1 --debug --save-dir checkpoints/debug_train   # smoke test
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch import optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset

import deepinv as dinv
from deepinv.physics import Denoising, GaussianNoise
from deepinv.loss import FNEJacobianSpectralNorm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import load_pairs, normalize_batch   # noqa: E402
from models.drunet import build_drunet           # noqa: E402
from regularisation.regularization import FNEJacobianSpectralNormAcc 


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Paths
    p.add_argument("--dataset", default=str(ROOT / "data" / "T_Lhasa_L2S_RealDataset_full.pt"),
                   help="saved (observations, references) dataset; only the references are used")
    p.add_argument("--measurement-dir", default=str(ROOT / "measurements"),
                   help="where the HDF5 file of (clean, noisy) pairs is written")
    p.add_argument("--save-dir", default=str(ROOT / "checkpoints" / "drunet"),
                   help="where the model checkpoints are saved")
    # Noise
    p.add_argument("--sigma", type=float, default=0.1,
                   help="standard deviation of the Gaussian noise (images are in [0, 1])")
    # Optimization
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--n-epochs", type=int, default=1500)
    p.add_argument("--lr", type=float, default=1e-4, help="initial learning rate")
    p.add_argument("--lr-step", type=int, default=100,
                   help="the learning rate is multiplied by --lr-gamma every --lr-step epochs")
    p.add_argument("--lr-gamma", type=float, default=0.5)
    p.add_argument("--save-every", type=int, default=50, help="save a checkpoint every N epochs")
    p.add_argument("--seed", type=int, default=0)
    # Jacobian spectral norm regularization
    p.add_argument("--regularization", action="store_true",
                   help="penalize the spectral norm of the Jacobian (firmly non-expansive denoiser)")
    p.add_argument("--lambda-fne", type=float, default=5e-5, help="weight of the spectral norm penalty")
    p.add_argument("--epsilon", type=float, default=5e-2,
                   help="the penalty is active when the spectral norm exceeds 1 - epsilon")
    p.add_argument("--fne-batch", type=int, default=1,
                   help="number of images of the batch used for the Jacobian norm (the MSE uses the whole batch)")
    p.add_argument("--fne-max-iter", type=int, default=5, help="power iterations for the spectral norm")
    p.add_argument("--fne-tol", type=float, default=1e-3, help="tolerance of the power iterations")
    # Logging
    p.add_argument("--debug", action="store_true",
                   help="print per-iteration timings (data / forward / reg / backward) and GPU memory")
    p.add_argument("--log-every", type=int, default=8, help="with --debug: print a line every N iterations")
    p.add_argument("--accelerate-reg", action="store_true", help="Use accelerated spectral norm gradient computation")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:7.1f}s] {msg}", flush=True)

    def debug(msg):
        if args.debug:
            log(msg)

    cuda = torch.cuda.is_available()

    def sync():   # with --debug, wait for the GPU so that each phase gets its own time
        if args.debug and cuda:
            torch.cuda.synchronize()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = dinv.utils.get_freer_gpu() if cuda else "cpu"
    num_workers = 4 if cuda else 0
    log(f"Device: {device}")
    log("Arguments: " + ", ".join(f"{k}={v}" for k, v in vars(args).items()))

    # ----- 1. Model: pretrained DRUNet adapted to 4-channel images -----
    # DRUNet concatenates a noise-level map to the input, so the first layer receives
    # 4 image channels + 1 noise channel; the last layer outputs the 4 denoised channels.
    # These two layers are re-initialized; the rest keeps its pretrained weights.
    debug("Loading DRUNet")
    model = build_drunet(device, pretrained="download")
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)

    # ----- 2. Clean reference images (Sentinel-2) -----
    debug("Loading dataset")
    _, references = load_pairs(args.dataset)
    x_clean = normalize_batch(references)
    clean_dataset = TensorDataset(x_clean)
    debug(f"Clean references: {tuple(x_clean.shape)}, min {x_clean.min():.3f}, max {x_clean.max():.3f}")

    # ----- 3. Synthetic noisy measurements y = x + n, n ~ N(0, sigma^2) -----
    physics = Denoising(GaussianNoise(sigma=args.sigma)).to(device)
    debug("Generating noisy dataset")
    hdf5_path = dinv.datasets.generate_dataset(
        train_dataset=clean_dataset,
        test_dataset=None,
        physics=physics,
        device=device,
        save_dir=args.measurement_dir,
        num_workers=num_workers,
    )
    train_dataset = dinv.datasets.HDF5Dataset(path=hdf5_path, train=True)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  num_workers=num_workers, shuffle=True)
    n_batches = len(train_dataloader)
    log(f"Training set: {len(train_dataset)} pairs, {n_batches} iterations/epoch")

    # ----- 4. Training -----
    mse_loss = dinv.loss.SupLoss(metric=dinv.metric.MSE())      # training loss
    psnr_metric = dinv.loss.SupLoss(metric=dinv.metric.PSNR())  # monitoring only
    if args.accelerate_reg :
        fne_reg= FNEJacobianSpectralNormAcc(max_iter=args.fne_max_iter, tol=args.fne_tol, eval_mode=False)
    else:
        fne_reg = FNEJacobianSpectralNorm(max_iter=args.fne_max_iter, tol=args.fne_tol, eval_mode=False)
        
    sigma = torch.tensor(args.sigma, device=device)             # noise level given to DRUNet as input
    model.train()

    debug("Starting training, waiting for the first batch")
    for epoch in range(args.n_epochs):
        epoch_mse, epoch_reg, epoch_psnr = 0.0, 0.0, 0.0
        t_epoch = t_data = time.time()

        for it, (x_true, noisy) in enumerate(train_dataloader):   # x_true: clean, noisy: x_true + noise
            x_true, noisy = x_true.to(device), noisy.to(device)
            sync()
            t_start = time.time()
            if epoch == 0 and it == 0:
                debug(f"First batch received after {t_start - t_data:.1f}s: "
                      f"x_true {tuple(x_true.shape)}, noisy {tuple(noisy.shape)}")

            x_denoised = model(noisy, sigma)
            mse_term = mse_loss(x_denoised, x_true).mean()
            loss = mse_term
            sync()
            t_fwd = time.time()

            if args.regularization:
                # largest Jacobian spectral norm found on the first --fne-batch images of the batch
                reg = fne_reg(x_denoised[:args.fne_batch], x_true[:args.fne_batch], model, sigma,
                              interpolation=True)
                loss = loss + args.lambda_fne * torch.clamp(reg - (1.0 - args.epsilon), min=0.0) ** 2
                epoch_reg += reg.item()
            sync()
            t_reg = time.time()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sync()
            t_bwd = time.time()

            if args.debug and it % args.log_every == 0:
                msg = (f"epoch {epoch} it {it}/{n_batches} | data {t_start - t_data:.2f}s "
                       f"| fwd {t_fwd - t_start:.2f}s | reg {t_reg - t_fwd:.2f}s | bwd+step {t_bwd - t_reg:.2f}s "
                       f"| loss {loss.item():.3e}")
                if args.regularization:
                    msg += f" | reg {reg.item():.4f}"
                if cuda:
                    msg += f" | GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                log(msg)

            epoch_mse += mse_term.item()
            epoch_psnr += psnr_metric(x_denoised, x_true).mean().item()
            t_data = time.time()

        scheduler.step()

        message = f"Epoch {epoch}/{args.n_epochs} | MSE {epoch_mse / n_batches:.2e} | "
        if args.regularization:
            message += f"Mean Reg {epoch_reg / n_batches:.2e} | "
        message += (f"PSNR {epoch_psnr / n_batches:.2f} dB | lr {scheduler.get_last_lr()[0]:.2e} | "
                    f"{time.time() - t_epoch:.1f} s")
        log(message)

        # ----- 5. Checkpoints -----
        if epoch % args.save_every == 0 or epoch == args.n_epochs - 1:
            path = save_dir / f"drunet_epoch{epoch}.pt"
            torch.save(model, path)
            debug(f"Saved {path}")

    log(f"Training finished, checkpoints in {save_dir}")


if __name__ == "__main__":
    main()
