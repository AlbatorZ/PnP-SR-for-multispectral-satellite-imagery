import torch
import torch.nn.functional as F
from torch import nn


class SigmaNet(nn.Module):
    """Fully convolutional noise-level estimator: one scalar sigma per image.

    pool: "mean" or "median", how the per-pixel log-sigma map is reduced to a scalar.
    haar: if True, a fixed (non-trainable) Haar HH high-pass of the input is
          concatenated to it as c_in extra channels.
    """

    def __init__(self, c_in=4, f=64, depth=6, pool="mean", haar=False):
        super().__init__()
        if pool not in ("mean", "median"):
            raise ValueError(f"pool must be 'mean' or 'median', got {pool!r}")
        self.config = dict(c_in=c_in, f=f, depth=depth, pool=pool, haar=haar)
        self.pool = pool
        self.haar = haar
        if haar:
            # Undecimated HH filter (a - b - c + d) / 2, applied to each band separately.
            kernel = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) / 2.0
            self.register_buffer("haar_kernel", kernel.repeat(c_in, 1, 1, 1))

        layers = [nn.Conv2d(c_in * (2 if haar else 1), f, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(f, f, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(f, 1, 1)]          # per-pixel log-sigma
        self.body = nn.Sequential(*layers)

    def log_sigma(self, y):
        """Predicted log(sigma), shape (B,). The training loss is computed on this."""
        if self.haar:
            hh = F.conv2d(F.pad(y, (0, 1, 0, 1), mode="reflect"), self.haar_kernel, groups=y.shape[1])
            y = torch.cat([y, hh], dim=1)
        log_sigma_map = self.body(y).flatten(start_dim=1)
        if self.pool == "median":
            return log_sigma_map.median(dim=1).values
        return log_sigma_map.mean(dim=1)

    def forward(self, y):
        return self.log_sigma(y).exp()           # sigma_hat, shape (B,)


def load_sigma_net(checkpoint_path, device="cpu"):
    """Rebuild a SigmaNet from a checkpoint written by training/train_noise_estimator.py.

    Returns (model in eval mode, checkpoint dict).
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = SigmaNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
