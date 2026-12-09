"""DRUNet adapted to 4-band images (architecture + checkpoint loading)."""

import torch
import torch.nn as nn

import deepinv as dinv


def build_drunet(device="cpu", pretrained=None):
    """DRUNet whose first/last layers are replaced for 4-band images.

    The first layer receives 4 image channels + 1 noise-level map, the last one
    outputs the 4 denoised channels (same adaptation as in denoiser_training.py).
    """
    model = dinv.models.DRUNet(pretrained=pretrained, device=device)
    model.m_head = nn.Conv2d(5, 64, kernel_size=3, stride=1, padding=1, bias=False).to(device)
    model.m_tail = nn.Conv2d(64, 4, kernel_size=3, stride=1, padding=1, bias=False).to(device)
    return model


def load_drunet(checkpoint_path, device="cpu", freeze=True):
    """Load a fine-tuned 4-band DRUNet.

    Accepts the three formats found in this project: a dict with a
    "model_state_dict" entry, a bare state dict, or a whole pickled model.
    With freeze=True the model is put in eval mode and its weights are frozen.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, nn.Module):
        model = checkpoint.to(device)
    else:
        model = build_drunet(device)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    if freeze:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model
