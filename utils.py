"""Dataset loading shared by the training and evaluation scripts."""

import torch
from torch.utils.data import TensorDataset

def clean_and_normalize(image):
    """Replace NaN/inf values, then rescale the image to [0, 1] (min-max over the whole image)."""
    image = torch.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    return (image - image.min()) / (image.max() - image.min())

@torch.no_grad()
def operator_norm_sq(physics, x_shape, device, n_iter=100, tol=1e-6):
    """Estimate ||A||^2 (largest eigenvalue of A^T A) by power iteration.

    ||A||^2 is the Lipschitz constant L of the data-fidelity gradient;
    gradient descent requires the step size GAMMA < 2 / L.
    """
    v = torch.randn(x_shape, device=device)
    v = v / v.norm()
    lam_old = 0.0
    for _ in range(n_iter):
        AtAv = physics.A_adjoint(physics.A(v))
        lam = torch.dot(v.flatten(), AtAv.flatten()).item()
        v = AtAv / AtAv.norm()
        if abs(lam - lam_old) <= tol * abs(lam):
            break
        lam_old = lam
    return lam

def load_pairs(path):
    """Load a saved dataset and return (observations, references).

    observations: Landsat, (N, 4, 100, 100); references: Sentinel-2, (N, 4, 300, 300).
    The file holds either a TensorDataset or a plain (observations, references) tuple.
    """
    dataset = torch.load(path, weights_only=False)
    tensors = dataset.tensors if isinstance(dataset, TensorDataset) else dataset
    return tensors[0], tensors[1]


def normalize_batch(images):
    """Same normalization as the DRUNet training: per-image NaN/inf cleanup + min-max to [0, 1]."""
    return torch.stack([clean_and_normalize(img) for img in images])
