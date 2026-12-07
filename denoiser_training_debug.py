"""
Fine-tuning a DRUNet denoiser on 4-channel Sentinel-2 images.

Pipeline overview
-----------------
1. Load a pretrained DRUNet and adapt its first/last layers to 4-channel images.
2. Load the clean reference images (Sentinel-2), clean them and normalize them to [0, 1].
3. Generate synthetic noisy measurements y = x + n, with n ~ N(0, sigma^2),
   using deepinv, and store the (clean, noisy) pairs in an HDF5 file.
4. Train the network to recover the clean image x from the noisy image y (MSE loss + Spectrale Norm Regularization (OPTIONNAL)).
5. Periodically save the model and a sample batch (clean / noisy / denoised).
"""

import os
import time

import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset

import deepinv as dinv
from deepinv.physics import Denoising, GaussianNoise
from deepinv.loss import FNEJacobianSpectralNorm


# =============================================================================
# Configuration: edit these values for your setup
# =============================================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH    = os.path.join(ROOT, "data", "T_Lhasa_L2S_RealDataset_full.pt")   # saved TensorDataset (observations, references)
MEASUREMENT_DIR = os.path.join(ROOT, "measurements_debug")           # where the HDF5 file of noisy pairs is written
SAVE_DIR        = os.path.join(ROOT, "checkpoints", "debug_train")   # where models and sample outputs are saved

N_IMAGES = 5             # DEBUG: only use the first N_IMAGES images (None = whole dataset)

SIGMA         = 0.1      # standard deviation of the Gaussian noise (images are in [0, 1])
BATCH_SIZE    = 1
FNE_BATCH = 1            # Jacobian norm on a subset; MSE still uses the full batch
N_EPOCHS      = 1
LEARNING_RATE = 1e-4
LR_STEP       = 100      # the learning rate is multiplied by LR_GAMMA every LR_STEP epochs
LR_GAMMA      = 0.5
LAMBDA_FNE = 1e-5
SAVE_EVERY    = 50       # save a checkpoint every SAVE_EVERY epochs
REGULARIZATION = True   # implement regularization on the spectral norm of the Jacobian
EPSILON = 5e-2

os.makedirs(SAVE_DIR, exist_ok=True)
torch.manual_seed(0)     # reproducibility

device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
num_workers = 4 if torch.cuda.is_available() else 0
print(f"Device: {device}")

T0 = time.time()
LOG_EVERY = 1  # DEBUG: print a progress line every LOG_EVERY iterations

def log(msg):
    """DEBUG: print with wall-clock time and elapsed seconds since start."""
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


# =============================================================================
# Helper
# =============================================================================
def clean_and_normalize(image):
    """Replace NaN/inf values, then rescale the image to [0, 1] (min-max over the whole image)."""
    image = torch.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    return (image - image.min()) / (image.max() - image.min())

def main():

    # =============================================================================
    # 1. Model: pretrained DRUNet adapted to 4-channel images
    # =============================================================================
    log("Loading DRUNet")
    model = dinv.models.DRUNet(pretrained="download", device=device)

    # DRUNet concatenates a noise-level map to the input image, so the first layer
    # receives 4 image channels + 1 noise channel = 5 channels.
    # The last layer outputs the 4 denoised channels.
    # These two layers are re-initialized; the rest keeps its pretrained weights.
    model.m_head = nn.Conv2d(5, 64, kernel_size=3, stride=1, padding=1, bias=False).to(device)
    model.m_tail = nn.Conv2d(64, 4, kernel_size=3, stride=1, padding=1, bias=False).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = StepLR(optimizer, step_size=LR_STEP, gamma=LR_GAMMA)


    # =============================================================================
    # 2. Clean reference images
    # =============================================================================
    # The saved dataset contains (observations, references). Only the references
    # (index 1, Sentinel-2) are used here: the noisy inputs are generated synthetically.
    log("Loading dataset")
    dataset = torch.load(DATASET_PATH, weights_only=False)
    # The file holds either a TensorDataset or a plain (observations, references) tuple.
    tensors = dataset.tensors if isinstance(dataset, TensorDataset) else dataset
    references = tensors[1][:N_IMAGES]   # [:None] == whole dataset

    y_clean = torch.stack([clean_and_normalize(img) for img in references])
    clean_dataset = TensorDataset(y_clean)
    log(f"Clean references: {tuple(y_clean.shape)}, min {y_clean.min():.3f}, max {y_clean.max():.3f}")


    # =============================================================================
    # 3. Synthetic noisy measurements
    # =============================================================================
    # Forward model: y = x + n, with n ~ N(0, SIGMA^2)
    physics = Denoising(GaussianNoise(sigma=SIGMA)).to(device)

    # deepinv applies the physics to every clean image and saves the (x, y) pairs to HDF5.
    log("Generating noisy dataset")
    hdf5_path = dinv.datasets.generate_dataset(
        train_dataset=clean_dataset,
        test_dataset=None,
        physics=physics,
        device=device,
        save_dir=MEASUREMENT_DIR,
        num_workers=num_workers,
    )

    train_dataset = dinv.datasets.HDF5Dataset(path=hdf5_path, train=True)
    train_dataloader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, num_workers=num_workers, shuffle=True
    )
    log(f"HDF5 dataset ready: {len(train_dataset)} pairs, {len(train_dataloader)} iterations/epoch")


    # =============================================================================
    # 4. Training
    # =============================================================================
    mse_loss = dinv.loss.SupLoss(metric=dinv.metric.MSE())    # training loss
    psnr_metric = dinv.loss.SupLoss(metric=dinv.metric.PSNR()) # monitoring only
    fne_reg = FNEJacobianSpectralNorm(max_iter=1, tol=1e-3, eval_mode=False)

    sigma = torch.tensor(SIGMA, device=device)  # noise level given to DRUNet as input
    model.train()

    log("Starting training, waiting for the first batch")
    for epoch in range(N_EPOCHS):
        epoch_mse, epoch_reg, epoch_psnr = 0.0, 0.0, 0.0
        t_data = time.time()

        for it, (x_true, noisy) in enumerate(train_dataloader):      # x_true: clean image, noisy: x_true + noise
            x_true, noisy = x_true.to(device), noisy.to(device)
            # DEBUG: per-phase timings (synchronize so GPU time is attributed to the right phase)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_start = time.time()
            if epoch == 0 and it == 0:
                log(f"First batch received after {t_start - t_data:.1f}s: x_true {tuple(x_true.shape)}, noisy {tuple(noisy.shape)}")

            x_denoised = model(noisy, sigma)
            mse_term = mse_loss(x_denoised, x_true).mean()
            loss = mse_term
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_fwd = time.time()
            if REGULARIZATION :
                # Compute the max jacobian norm found among points in the batch
                reg = fne_reg(x_denoised[:FNE_BATCH], x_true[:FNE_BATCH], model, sigma, interpolation=True)
                penalty =  LAMBDA_FNE * torch.clamp(reg - (1.0 - EPSILON), min=0.0) ** 2
                loss = mse_term + penalty
                epoch_reg += reg.item()
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_reg = time.time()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_bwd = time.time()

            if it % LOG_EVERY == 0:
                msg = (f"epoch {epoch} it {it}/{len(train_dataloader)} | data {t_start - t_data:.2f}s "
                       f"| fwd {t_fwd - t_start:.2f}s | reg {t_reg - t_fwd:.2f}s | bwd+step {t_bwd - t_reg:.2f}s "
                       f"| loss {loss.item():.3e}")
                if REGULARIZATION:
                    msg += f" | reg {reg.item():.4f}"
                if torch.cuda.is_available():
                    msg += f" | GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                log(msg)
            t_data = time.time()

            epoch_mse += mse_term.item()
            epoch_psnr += psnr_metric(x_denoised, x_true).mean().item()

        scheduler.step()

        n_batches = len(train_dataloader)
        message = (f"Epoch {epoch}/{N_EPOCHS} | "f"MSE {epoch_mse / n_batches:.2e} | ")

        if REGULARIZATION:
            message += f"Mean Reg {epoch_reg / n_batches:.2e} | "

        message += (f"PSNR {epoch_psnr / n_batches:.2f} dB | "f"lr {scheduler.get_last_lr()[0]:.2e}")

        print(message)

        # =========================================================================
        # 5. Checkpoints: model + last batch of the epoch (for visual inspection)
        # =========================================================================
        if epoch % SAVE_EVERY == 0:
            torch.save(x_true, os.path.join(SAVE_DIR, f"xtrue_epoch{epoch}.pt"))
            torch.save(noisy, os.path.join(SAVE_DIR, f"noisy_epoch{epoch}.pt"))
            torch.save(x_denoised.detach(), os.path.join(SAVE_DIR, f"denoised_epoch{epoch}.pt"))
            torch.save(model, os.path.join(SAVE_DIR, f"drunet_epoch{epoch}.pt"))



if __name__ == "__main__":
    main()