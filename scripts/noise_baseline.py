"""
Donoho's MAD noise estimator (baseline for the learned sigma predictor).

sigma_hat = median(|HH|) / 0.6745, where HH is the finest-scale diagonal
subband of an orthonormal Haar transform. For i.i.d. Gaussian noise of std
sigma, the orthonormal HH coefficients of the noise also have std sigma, and
the median of |N(0, sigma^2)| is 0.6745 * sigma.

Works on batches of multi-band images (B, C, H, W), e.g. 4-band Sentinel-2.
"""
import torch


def haar_hh(x: torch.Tensor) -> torch.Tensor:
    """Finest-scale diagonal (HH) subband of the orthonormal 2D Haar transform.
    x: (B, C, H, W) -> (B, C, H//2, W//2). Odd sizes are cropped by one pixel."""
    H, W = x.shape[-2] // 2 * 2, x.shape[-1] // 2 * 2
    x = x[..., :H, :W]
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    return (a - b - c + d) / 2.0  # orthonormal: noise std preserved


@torch.no_grad()
def donoho_sigma(y: torch.Tensor, reduce: str = "mean") -> torch.Tensor:
    """Estimate a scalar noise std per image.

    y: (B, C, H, W) noisy images, on the same intensity scale as the DRUNet input.
    reduce: how to combine per-band estimates -> "mean", "median", or "none".
    Returns (B,) if reduce != "none", else (B, C).
    """
    hh = haar_hh(y).flatten(start_dim=2)                      # (B, C, N)
    sigma_per_band = hh.abs().median(dim=-1).values / 0.6745  # (B, C)
    if reduce == "mean":
        return sigma_per_band.mean(dim=1)
    if reduce == "median":
        return sigma_per_band.median(dim=1).values
    return sigma_per_band


if __name__ == "__main__":
    # Sanity check on a smooth synthetic 4-band image with known sigma.
    torch.manual_seed(0)
    B, C, H, W = 8, 4, 300, 300
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    clean = torch.stack([0.5 + 0.3 * torch.sin(6.28 * (k + 1) * xx) * torch.cos(3.14 * yy)
                         for k in range(C)]).expand(B, C, H, W)
    sigma_true = torch.logspace(-2.3, -0.7, B)  # ~0.005 .. 0.2 on a [0,1] scale
    noisy = clean + sigma_true.view(B, 1, 1, 1) * torch.randn_like(clean)
    est = donoho_sigma(noisy)
    for s, e in zip(sigma_true, est):
        print(f"true {s:.4f}   est {e:.4f}   rel.err {(e - s) / s:+.1%}")