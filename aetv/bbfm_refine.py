"""Receiver-side temporal refinement of BBFM's systematic latent coordinates."""

import hashlib
from pathlib import Path

import torch
from torch import nn

from .bbfm import LATENT_DIM, LATENT_FRAMES

WINDOW = 3 * LATENT_FRAMES
CHECKPOINT_FORMAT = "aetv-bbfm-refiner-v1"
DEFAULT_CHECKPOINT = Path(__file__).with_name("bbfm_refiner.pt")


class LatentRefiner(nn.Module):
    def __init__(self, width=128, layers=3, history_groups=1):
        super().__init__()
        if history_groups < 1:
            raise ValueError("A BBFM refiner needs at least one group of history")
        self.history_groups = history_groups
        self.center = slice(history_groups * LATENT_FRAMES, (history_groups + 1) * LATENT_FRAMES)
        window = (history_groups + 2) * LATENT_FRAMES
        self.stem = nn.Conv1d(2 * LATENT_DIM, width, kernel_size=3, padding=1)
        self.position = nn.Parameter(torch.zeros(1, window, width))
        layer = nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=3 * width, dropout=0.,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, LATENT_DIM))
        nn.init.normal_(self.output[-1].weight, std=.001)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, coordinates, noise):
        severity = ((noise - .0015) / .024).clamp(0, 1)
        inputs = torch.cat((coordinates, torch.log1p(40 * noise)), dim=-1)
        stem = self.stem(inputs.transpose(1, 2)).transpose(1, 2)
        features = self.encoder(stem + self.position)
        residual = self.output(features).tanh() * 2.5
        return coordinates + severity * residual


def load_refiner(path: Path, device, *, transform=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported BBFM refiner checkpoint: {path}")
    expected = state.get("transform_sha256")
    if transform is not None and expected and hashlib.sha256(transform.read_bytes()).hexdigest() != expected:
        raise ValueError("The BBFM refiner was trained with a different latent transform")
    refiner = LatentRefiner(**state["architecture"])
    refiner.load_state_dict(state["weights"])
    return refiner.to(device).eval()
