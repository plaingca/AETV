"""Streaming frozen KVAE for the full-latent BBFM transport."""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .bbfm import LATENT_DIM, LATENT_FRAMES, LatentBlock
from .bbfm_stream import GROUP, pcm_blocks
KVAE_REPO = "kandinskylab/KVAE-Audio"


class MonoKVAE(nn.Module):
    def __init__(self, source=KVAE_REPO, device="cpu", dtype=torch.float32):
        super().__init__()
        from diffusers import AutoencoderKLKVAEAudio

        vae = AutoencoderKLKVAEAudio.from_pretrained(source, subfolder="diffusers", dtype=dtype)
        if vae.config.num_channels != 1 or vae.config.codebook_dim != LATENT_DIM:
            raise ValueError("BBFM requires the mono 64-coordinate KVAE-Audio checkpoint")
        self.vae = vae.eval().requires_grad_(False).to(device)

    def encode(self, pcm):
        return self.vae.encode(pcm[:, None].to(self.vae.dtype)).latent_dist.mode().transpose(1, 2).float()

    def decode(self, latents):
        return self.vae.decode(latents.transpose(1, 2).to(self.vae.dtype)).sample[:, 0].float()


PRECISIONS = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


class KVAEStream:
    def __init__(self, device="cuda", model=KVAE_REPO, transform=None, *, precision=None, refiner=None):
        self.device = torch.device(device)
        mixed = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        dtype = PRECISIONS[precision] if precision else (torch.bfloat16 if mixed else torch.float32)
        self.vae = MonoKVAE(model, self.device, dtype)
        self.refiner = None
        self.refined_blocks = 0
        path = Path(transform) if transform else Path(__file__).with_name("bbfm_latents.npz")
        if refiner is not None:
            from .bbfm_refine import load_refiner

            self.refiner = load_refiner(refiner, self.device, transform=path)
        with np.load(path, allow_pickle=False) as data:
            self.mean = torch.tensor(data["mean"].reshape(LATENT_DIM), device=self.device)
            self.basis = torch.tensor(data["basis"].reshape(LATENT_DIM, LATENT_DIM), device=self.device)
            self.scale = torch.tensor(data["scale"].reshape(LATENT_DIM), device=self.device)
        self.zero_pcm = np.zeros(GROUP, np.float32)
        self.zero_latent = np.zeros((LATENT_FRAMES, LATENT_DIM), np.float32)
        self._clean_noise = np.zeros_like(self.zero_latent)
        self._absent = LatentBlock(self.zero_latent, np.full_like(self.zero_latent, .5))
        history = 1 if self.refiner is None else self.refiner.history_groups
        self._rx_history = deque([self._absent] * history, maxlen=history)
        self._rx_pending = None

    @torch.inference_mode()
    def encode_block(self, left, middle, right):
        window = torch.tensor(np.concatenate((left, middle, right)), device=self.device)[None]
        encoded = self.vae.encode(window)[0, LATENT_FRAMES:2 * LATENT_FRAMES]
        return (((encoded - self.mean) @ self.basis) / self.scale).cpu().numpy()

    @torch.inference_mode()
    def _decode_block(self, left, middle, right):
        coords = torch.tensor(np.concatenate((left, middle, right)), device=self.device)
        return self._synthesize(coords, left is self.zero_latent, right is self.zero_latent)

    def _synthesize(self, coords, missing_left, missing_right):
        latents = (coords * self.scale) @ self.basis.T + self.mean
        # A pristine context is zero in the VAE latent domain.
        if missing_left:
            latents[:LATENT_FRAMES].zero_()
        if missing_right:
            latents[-LATENT_FRAMES:].zero_()
        audio = self.vae.decode(latents[None])[0, GROUP:2 * GROUP]
        return audio.clamp(-1, 1).cpu().numpy()

    def encode(self, blocks):
        left = self.zero_pcm
        source = iter(blocks)
        middle = next(source, None)
        while middle is not None:
            right = next(source, None)
            yield self.encode_block(left, middle, self.zero_pcm if right is None else right)
            left, middle = middle, right

    @torch.inference_mode()
    def _render(self, middle, right):
        left = self._rx_history[-1]
        if self.refiner is None or middle.noise.max() <= .0015:
            return self._decode_block(left.coordinates, middle.coordinates, right.coordinates)
        window = (*self._rx_history, middle, right)
        received = torch.tensor(np.concatenate([block.coordinates for block in window]), device=self.device)
        reliability = torch.tensor(np.concatenate([block.noise for block in window]), device=self.device)
        center = self.refiner.center
        refined = self.refiner(received[None], reliability[None])[0, center]
        coords = torch.cat((received[center.start - LATENT_FRAMES:center.start], refined, received[center.stop:]))
        self.refined_blocks += 1
        return self._synthesize(coords, left is self._absent, right is self._absent)

    def push(self, group, noise=None):
        block = LatentBlock(group, self._clean_noise if noise is None else noise)
        pcm = None
        if self._rx_pending is not None:
            pcm = self._render(self._rx_pending, block)
            self._rx_history.append(self._rx_pending)
        self._rx_pending = block
        return pcm

    def finish(self):
        pcm = None
        if self._rx_pending is not None:
            pcm = self._render(self._rx_pending, self._absent)
        self._rx_pending = None
        self._rx_history.extend([self._absent] * self._rx_history.maxlen)
        return pcm
