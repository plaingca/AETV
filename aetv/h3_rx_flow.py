"""Real-time SD-Turbo Rectified-Flow and Temporal-Flow RX refiners for H3-BBFM video."""

from __future__ import annotations

from typing import Any

from diffusers import AutoencoderKL, UNet2DConditionModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from aetv.v9_h3 import LoRALinear

H3_FLOW_ARCHITECTURE = "v9-h3-v2-sdturbo-flow-rx"
H3_TEMPORAL_FLOW_ARCHITECTURE = "v9-h3-v2-sdturbo-temporal-rx"


class TemporalMixBlock(nn.Module):
    """Zero-initialized bottleneck 3D temporal mixing residual block for 2D UNet features."""

    def __init__(self, channels: int, ratio: int = 4):
        super().__init__()
        mid = max(32, channels // ratio)
        groups = min(32, channels)
        while channels % groups != 0 and groups > 1:
            groups //= 2
        self.norm = nn.GroupNorm(groups, channels)
        self.proj_in = nn.Conv3d(channels, mid, kernel_size=1)
        self.conv_t = nn.Conv3d(mid, mid, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.proj_out = nn.Conv3d(mid, channels, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x_btchw: torch.Tensor, b: int, t: int) -> torch.Tensor:
        if t <= 1:
            return x_btchw
        bt, c, h, w = x_btchw.shape
        if bt != b * t:
            raise RuntimeError(f"TemporalMixBlock shape mismatch: bt={bt} vs {b}*{t}")
        x5 = x_btchw.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).float()
        y = self.norm(x5)
        y = F.silu(self.proj_in(y))
        y = F.silu(self.conv_t(y))
        y = self.proj_out(y)
        out5 = x5 + y
        return out5.permute(0, 2, 1, 3, 4).reshape(bt, c, h, w).to(x_btchw.dtype)


class TemporalAttnMixBlock(nn.Module):
    """Zero-initialized 4-head Temporal Self-Attention + Conv3d block across `[prev, f0..f3]`."""

    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.heads = int(heads)
        mid = min(256, max(64, channels // 2))
        mid = (mid // self.heads) * self.heads
        self.mid = mid
        groups = min(32, channels)
        while channels % groups != 0 and groups > 1:
            groups //= 2
        self.norm = nn.GroupNorm(groups, channels)
        self.proj_in = nn.Conv2d(channels, mid, kernel_size=1)
        self.t_pos = nn.Parameter(torch.randn(1, 8, mid) * 0.02)
        self.qkv = nn.Linear(mid, mid * 3, bias=False)
        self.conv_t = nn.Conv3d(mid, mid, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.proj_out = nn.Conv3d(mid, channels, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x_btchw: torch.Tensor, b: int, t: int) -> torch.Tensor:
        if t <= 1:
            return x_btchw
        bt, c, h, w = x_btchw.shape
        if bt != b * t:
            raise RuntimeError(f"TemporalAttnMixBlock shape mismatch: bt={bt} vs {b}*{t}")
        x_in = x_btchw.float()
        feat = self.proj_in(self.norm(x_in))  # (bt, mid, h, w)

        # Temporal multi-head self-attention per spatial position over T
        bhw = b * h * w
        seq = feat.view(b, t, self.mid, h, w).permute(0, 3, 4, 1, 2).reshape(bhw, t, self.mid)
        seq = seq + self.t_pos[:, :t, :].to(seq.dtype)
        hd = self.mid // self.heads
        qkv = self.qkv(seq).view(bhw, t, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        attn_out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        attn_5d = (
            attn_out.transpose(1, 2)
            .reshape(bhw, t, self.mid)
            .view(b, h, w, t, self.mid)
            .permute(0, 4, 3, 1, 2)
        )

        feat_5d = feat.view(b, t, self.mid, h, w).permute(0, 2, 1, 3, 4)
        h5 = attn_5d + self.conv_t(F.silu(feat_5d))
        res_5d = self.proj_out(F.silu(h5))
        res_bt = res_5d.permute(0, 2, 1, 3, 4).reshape(bt, c, h, w)
        return (x_in + res_bt).to(x_btchw.dtype)


class SceneContextEmbedder(nn.Module):
    """Spatial H3 VAE/ViT3D cross-attention tokens turning text attention into image restoration."""

    def __init__(
        self,
        rx_feat_ch: int = 64,
        vit_dim: int = 2048,
        n_tokens: int = 84,
        cross_dim: int = 1024,
        base_tokens: int = 16,
    ):
        super().__init__()
        self.cross_dim = int(cross_dim)
        self.base_tokens = int(base_tokens)
        self.n_tokens = int(n_tokens)
        self.base_prompt = nn.Parameter(torch.randn(1, self.base_tokens, self.cross_dim) * 0.02)
        self.rx_proj = nn.Sequential(nn.LayerNorm(rx_feat_ch), nn.Linear(rx_feat_ch, 512))
        self.vit_proj = nn.Sequential(nn.LayerNorm(vit_dim), nn.Linear(vit_dim, 512))
        self.w_proj = nn.Linear(2, 64)
        self.spatial_pos = nn.Parameter(torch.randn(1, self.n_tokens, self.cross_dim) * 0.02)
        self.out_proj = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Linear(512 + 512 + 64, self.cross_dim),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(
        self,
        rx_lat_feat: torch.Tensor,
        vit_z1_tokens: torch.Tensor,
        w_mean: torch.Tensor,
        w_min: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        b = rx_lat_feat.shape[0]
        rx_tok = rx_lat_feat.float().flatten(2).transpose(1, 2)  # (B, 84, 64)
        w_tok = torch.cat([w_mean, w_min], dim=1).float().flatten(2).transpose(1, 2)  # (B, 84, 2)
        h = torch.cat(
            [
                self.rx_proj(rx_tok),
                self.vit_proj(vit_z1_tokens.float()),
                self.w_proj(w_tok),
            ],
            dim=-1,
        )
        sp_toks = self.out_proj(h) + self.spatial_pos.to(dtype=h.dtype)
        toks = torch.cat([self.base_prompt.expand(b, -1, -1).to(sp_toks.dtype), sp_toks], dim=1)
        return toks.unsqueeze(1).expand(b, t, -1, -1).reshape(b * t, self.base_tokens + self.n_tokens, self.cross_dim)


class H3V2FlowExtractor:
    """Zero-copy pre-hook helper capturing `(w_main, rx_lat_feat, vit_z1_tokens)` from `AETVH3CodecV2`."""

    def __init__(self, codec_v2: nn.Module):
        self.captured: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        def _pre_hook(_mod, args):
            self.captured = (args[1].detach(), args[2].detach(), args[3].detach())

        self._handle = codec_v2.px_enhancer.register_forward_pre_hook(_pre_hook)

    def pop(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.captured is None:
            raise RuntimeError("H3V2FlowExtractor did not capture px_enhancer inputs")
        val = self.captured
        self.captured = None
        return val

    def remove(self) -> None:
        self._handle.remove()


def _inject_unet_lora(unet: UNet2DConditionModel, rank: int) -> int:
    if rank <= 0:
        return 0
    targets = ("to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out")
    count = 0
    for name, module in list(unet.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and full.endswith(targets):
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=float(rank)))
                count += 1
    return count


class _SDTurboRefinerBase(nn.Module):
    """Shared frozen SD-Turbo VAE + LoRA-UNet + spatial cross-attention + hook base."""

    def __init__(
        self,
        model_id: str = "stabilityai/sd-turbo",
        lora_rank: int = 32,
        variant: str = "fp16",
        local_files_only: bool = True,
        cond_in_ch: int = 12,
        temporal_blocks: nn.ModuleDict | None = None,
    ):
        super().__init__()
        self.model_id = str(model_id)
        self.lora_rank = int(lora_rank)

        self.vae = AutoencoderKL.from_pretrained(
            self.model_id,
            subfolder="vae",
            variant=variant,
            local_files_only=local_files_only,
            torch_dtype=torch.bfloat16,
        )
        self.unet = UNet2DConditionModel.from_pretrained(
            self.model_id,
            subfolder="unet",
            variant=variant,
            local_files_only=local_files_only,
            torch_dtype=torch.bfloat16,
        )
        self.scaling_factor = float(self.vae.config.scaling_factor)

        for mod in (self.vae, self.unet):
            for p in mod.parameters():
                p.requires_grad_(False)

        _inject_unet_lora(self.unet, rank=self.lora_rank)

        self.cond_in = nn.Conv2d(cond_in_ch, 320, kernel_size=3, padding=1)
        nn.init.zeros_(self.cond_in.weight)
        nn.init.zeros_(self.cond_in.bias)

        self.ctx_embed = SceneContextEmbedder(
            rx_feat_ch=64, vit_dim=2048, n_tokens=84, cross_dim=1024, base_tokens=16
        )
        assert temporal_blocks is not None
        self.temporal_blocks = temporal_blocks

        self._cur_bt: tuple[int, int] = (1, 4)
        self._cur_cond_res: torch.Tensor | None = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def _conv_in_hook(_mod, _inp, out):
            if self._cur_cond_res is None:
                return out
            return out + self._cur_cond_res.to(dtype=out.dtype)

        self.unet.conv_in.register_forward_hook(_conv_in_hook)

        def _make_temp_hook(key: str):
            def _hook(_mod, _inp, out):
                b, t = self._cur_bt
                if t <= 1:
                    return out
                if isinstance(out, tuple):
                    first = self.temporal_blocks[key](out[0], b, t)
                    return (first, *out[1:])
                return self.temporal_blocks[key](out, b, t)

            return _hook

        self.unet.mid_block.register_forward_hook(_make_temp_hook("mid"))
        self.unet.up_blocks[1].register_forward_hook(_make_temp_hook("up1"))
        self.unet.up_blocks[2].register_forward_hook(_make_temp_hook("up2"))
        self.unet.up_blocks[3].register_forward_hook(_make_temp_hook("up3"))

    def to_device_preserving_bf16_base(self, device: torch.device | str) -> "_SDTurboRefinerBase":
        self.to(device=device)
        for mod in (self.vae, self.unet):
            for p in mod.parameters():
                if not p.requires_grad and p.is_floating_point():
                    p.data = p.data.to(dtype=torch.bfloat16)
        return self

    def adapter_state_dict(self, *, bf16: bool = True) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, p in self.named_parameters():
            if not p.requires_grad:
                continue
            v = p.detach().cpu()
            if bf16 and v.is_floating_point():
                v = v.bfloat16()
            out[k] = v
        return out

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in Flow RX checkpoint: {unexpected[:5]}")
        trainable = {k for k, p in self.named_parameters() if p.requires_grad}
        miss_tr = [k for k in missing if k in trainable]
        if miss_tr:
            raise RuntimeError(f"Missing trainable keys in Flow RX checkpoint: {miss_tr[:5]}")

    @staticmethod
    def to_sd_2x(rgb_01: torch.Tensor) -> torch.Tensor:
        """`(B, 3, T, 108, 192)` in `[0, 1]` -> `(B*T, 3, 224, 384)` in `[-1, 1]`."""
        b, c, t, h, w = rgb_01.shape
        flat = rgb_01.float().permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        up = F.interpolate(flat, size=(216, 384), mode="bicubic", align_corners=False)
        padded = F.pad(up, (0, 0, 4, 4), mode="reflect")
        return padded.clamp(0.0, 1.0) * 2.0 - 1.0

    @staticmethod
    def from_sd_2x(x_2x: torch.Tensor, b: int, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B*T, 3, 224, 384)` in `[-1, 1]` -> `(rgb_108, rgb_2x)` in `[0, 1]` `(B, 3, T, H, W)`."""
        cropped = (x_2x[:, :, 4:220, :].float().clamp(-1.0, 1.0) + 1.0) * 0.5
        rgb_108_flat = F.interpolate(cropped, size=(108, 192), mode="area").clamp(0.0, 1.0)
        rgb_2x = cropped.view(b, t, 3, 216, 384).permute(0, 2, 1, 3, 4).contiguous()
        rgb_108 = rgb_108_flat.view(b, t, 3, 108, 192).permute(0, 2, 1, 3, 4).contiguous()
        return rgb_108, rgb_2x

    @torch.no_grad()
    def encode_latents(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, T, 108, 192)` -> `(B, 4, T, 28, 48)` scaled latents."""
        b, _, t, _, _ = rgb_01.shape
        x_in = self.to_sd_2x(rgb_01)
        vae_dt = self.vae.encoder.conv_in.weight.dtype
        z = self.vae.encode(x_in.to(dtype=vae_dt)).latent_dist.mean.float() * self.scaling_factor
        return z.view(b, t, 4, 28, 48).permute(0, 2, 1, 3, 4).contiguous()

    def decode_latents(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode `(B, 4, T, 28, 48)` -> `(rgb_108, rgb_2x)` preserving autograd on `z`."""
        b, _, t, h, w = z.shape
        vae_dt = self.vae.decoder.conv_in.weight.dtype
        z_flat = (z.permute(0, 2, 1, 3, 4).reshape(b * t, 4, h, w) / self.scaling_factor).to(dtype=vae_dt)

        def _dec_chunk(zc: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=zc.is_cuda):
                return self.vae.decode(zc).sample

        if torch.is_grad_enabled() and z.requires_grad:
            chunks = [
                torch_checkpoint(_dec_chunk, z_flat[i : i + 2], use_reentrant=False)
                for i in range(0, b * t, 2)
            ]
            dec = torch.cat(chunks, dim=0)
        else:
            dec = _dec_chunk(z_flat)
        return self.from_sd_2x(dec, b, t)


class H3SDTurboFlowRefiner(_SDTurboRefinerBase):
    """Real-time 4-step stochastic-bridge Rectified-Flow RX refiner built on `stabilityai/sd-turbo`."""

    architecture = H3_FLOW_ARCHITECTURE

    def __init__(
        self,
        model_id: str = "stabilityai/sd-turbo",
        lora_rank: int = 32,
        sigma_0: float = 0.40,
        variant: str = "fp16",
        local_files_only: bool = True,
    ):
        self.sigma_0 = float(sigma_0)
        temporal_blocks = nn.ModuleDict(
            {
                "mid": TemporalMixBlock(1280, ratio=4),
                "up1": TemporalMixBlock(1280, ratio=4),
                "up2": TemporalMixBlock(640, ratio=4),
                "up3": TemporalMixBlock(320, ratio=4),
            }
        )
        super().__init__(
            model_id=model_id,
            lora_rank=lora_rank,
            variant=variant,
            local_files_only=local_files_only,
            cond_in_ch=12,
            temporal_blocks=temporal_blocks,
        )
        self.config: dict[str, Any] = {
            "model_id": self.model_id,
            "lora_rank": self.lora_rank,
            "sigma_0": self.sigma_0,
            "variant": str(variant),
        }

    def predict_velocity(
        self,
        z_t: torch.Tensor,
        t_01: torch.Tensor,
        z_cond: torch.Tensor,
        z_prev: torch.Tensor | None,
        w_main: torch.Tensor,
        has_prev: torch.Tensor,
        rx_lat_feat: torch.Tensor,
        vit_z1_tokens: torch.Tensor,
    ) -> torch.Tensor:
        b, _, t, lh, lw = z_t.shape
        if z_prev is None:
            z_prev_full = z_cond[:, :, 0:1].expand(b, 4, t, lh, lw)
            hp_map = z_t.new_zeros((b, 1, t, lh, lw))
        else:
            hp = has_prev.view(b, 1, 1, 1, 1).to(dtype=z_t.dtype)
            z_prev_exp = z_prev.expand(b, 4, t, lh, lw)
            z_prev_full = hp * z_prev_exp + (1.0 - hp) * z_cond[:, :, 0:1].expand(b, 4, t, lh, lw)
            hp_map = hp.expand(b, 1, t, lh, lw)

        w_mean = w_main.float().mean(dim=1, keepdim=True)
        w_min = w_main.float().amin(dim=1, keepdim=True)
        w_up = F.interpolate(torch.cat([w_mean, w_min], dim=1), size=(lh, lw), mode="bilinear", align_corners=False)
        w_up5 = w_up.unsqueeze(2).expand(b, 2, t, lh, lw).to(dtype=z_t.dtype)

        fpos = torch.linspace(-1.0, 1.0, t, device=z_t.device, dtype=z_t.dtype).view(1, 1, t, 1, 1).expand(
            b, 1, t, lh, lw
        )

        cond_5d = torch.cat([z_cond, z_prev_full, w_up5, hp_map, fpos], dim=1)
        cond_flat = cond_5d.permute(0, 2, 1, 3, 4).reshape(b * t, 12, lh, lw).float()
        self._cur_cond_res = self.cond_in(cond_flat)
        self._cur_bt = (b, t)

        ctx = self.ctx_embed(rx_lat_feat, vit_z1_tokens, w_mean, w_min, t)
        unet_dt = self.unet.conv_in.weight.dtype
        z_in = z_t.permute(0, 2, 1, 3, 4).reshape(b * t, 4, lh, lw).to(dtype=unet_dt)
        ts = ((1.0 - t_01.view(b, 1).expand(b, t).reshape(b * t).float()) * 500.0).clamp(0.0, 999.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z_t.is_cuda):
            out_unet = self.unet(z_in, ts, encoder_hidden_states=ctx.to(dtype=unet_dt)).sample
        v_pred = (-self.sigma_0 * out_unet.float()).view(b, t, 4, lh, lw).permute(0, 2, 1, 3, 4).contiguous()
        return v_pred

    @torch.inference_mode()
    def sample_gop(
        self,
        rgb_base: torch.Tensor,
        w_main: torch.Tensor,
        rx_lat_feat: torch.Tensor,
        vit_z1_tokens: torch.Tensor,
        prev_z_ref: torch.Tensor | None = None,
        *,
        n_steps: int = 4,
        sigma_0: float | None = None,
        seed: int | None = 1234,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sig = self.sigma_0 if sigma_0 is None else float(sigma_0)
        b, _, t, _, _ = rgb_base.shape
        z_cond = self.encode_latents(rgb_base)
        if prev_z_ref is None:
            z_prev = None
            has_prev = rgb_base.new_zeros((b, 1))
        else:
            z_prev = prev_z_ref.to(device=rgb_base.device, dtype=torch.float32)
            has_prev = rgb_base.new_ones((b, 1))

        if seed is not None:
            gen = torch.Generator(device=z_cond.device).manual_seed(int(seed))
            eps = torch.randn(z_cond.shape, generator=gen, device=z_cond.device, dtype=torch.float32)
        else:
            eps = torch.randn_like(z_cond, dtype=torch.float32)

        z = z_cond + sig * eps
        dt = 1.0 / float(max(1, n_steps))
        for step_idx in range(n_steps):
            t_cur = torch.full((b,), float(step_idx) * dt, device=z.device, dtype=torch.float32)
            v = self.predict_velocity(
                z, t_cur, z_cond, z_prev, w_main, has_prev, rx_lat_feat, vit_z1_tokens
            )
            z = z + dt * v

        rgb_108, rgb_2x = self.decode_latents(z)
        return rgb_108, rgb_2x, z[:, :, -1:].detach()


class H3SDTurboTemporalRefiner(_SDTurboRefinerBase):
    """Deterministic 2-step SD-Turbo RX refiner with Temporal Self-Attention over `[prev, f0..f3]`."""

    architecture = H3_TEMPORAL_FLOW_ARCHITECTURE

    def __init__(
        self,
        model_id: str = "stabilityai/sd-turbo",
        lora_rank: int = 32,
        step_scale: float = 0.35,
        variant: str = "fp16",
        local_files_only: bool = True,
    ):
        self.step_scale = float(step_scale)
        temporal_blocks = nn.ModuleDict(
            {
                "mid": TemporalAttnMixBlock(1280, heads=4),
                "up1": TemporalAttnMixBlock(1280, heads=4),
                "up2": TemporalAttnMixBlock(640, heads=4),
                "up3": TemporalAttnMixBlock(320, heads=4),
            }
        )
        super().__init__(
            model_id=model_id,
            lora_rank=lora_rank,
            variant=variant,
            local_files_only=local_files_only,
            cond_in_ch=10,
            temporal_blocks=temporal_blocks,
        )
        self.config: dict[str, Any] = {
            "model_id": self.model_id,
            "lora_rank": self.lora_rank,
            "step_scale": self.step_scale,
            "variant": str(variant),
        }

    def _run_unet_step(
        self,
        z_5f: torch.Tensor,
        z_cond_5f: torch.Tensor,
        w_up5: torch.Tensor,
        hp_map: torch.Tensor,
        ctx_5f: torch.Tensor,
        ts_val: float,
        step_id_val: float,
    ) -> torch.Tensor:
        b, _, t5, lh, lw = z_5f.shape
        is_anchor = z_5f.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0]).view(1, 1, t5, 1, 1).expand(b, 1, t5, lh, lw)
        fpos = torch.linspace(-1.0, 1.0, t5, device=z_5f.device, dtype=z_5f.dtype).view(1, 1, t5, 1, 1).expand(
            b, 1, t5, lh, lw
        )
        step_map = torch.full((b, 1, t5, lh, lw), float(step_id_val), device=z_5f.device, dtype=z_5f.dtype)

        cond_5d = torch.cat([z_cond_5f, w_up5, is_anchor, hp_map, fpos, step_map], dim=1)
        cond_flat = cond_5d.permute(0, 2, 1, 3, 4).reshape(b * t5, 10, lh, lw).float()
        self._cur_cond_res = self.cond_in(cond_flat)
        self._cur_bt = (b, t5)

        unet_dt = self.unet.conv_in.weight.dtype
        z_in = z_5f.permute(0, 2, 1, 3, 4).reshape(b * t5, 4, lh, lw).to(dtype=unet_dt)
        ts = torch.full((b * t5,), float(ts_val), device=z_5f.device, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z_5f.is_cuda):
            out_unet = self.unet(z_in, ts, encoder_hidden_states=ctx_5f.to(dtype=unet_dt)).sample
        return (-self.step_scale * out_unet.float()).view(b, t5, 4, lh, lw).permute(0, 2, 1, 3, 4).contiguous()

    def refine_gop(
        self,
        rgb_base: torch.Tensor,
        w_main: torch.Tensor,
        rx_lat_feat: torch.Tensor,
        vit_z1_tokens: torch.Tensor,
        prev_z_ref: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        *,
        z_cond_cached: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact deterministic 2-step rollout shared identically by training and inference."""
        z_cond = self.encode_latents(rgb_base) if z_cond_cached is None else z_cond_cached.float()
        b, _, t4, lh, lw = z_cond.shape
        t5 = t4 + 1

        if prev_z_ref is None:
            hp = z_cond.new_zeros((b, 1))
            z_anchor = z_cond[:, :, 0:1]
        else:
            hp = z_cond.new_ones((b, 1)) if has_prev is None else has_prev.view(b, 1).to(dtype=z_cond.dtype)
            hp5 = hp.view(b, 1, 1, 1, 1)
            z_anchor = hp5 * prev_z_ref.to(device=z_cond.device, dtype=z_cond.dtype) + (1.0 - hp5) * z_cond[:, :, 0:1]

        z_cond_5f = torch.cat([z_anchor, z_cond], dim=2)
        hp_map = hp.view(b, 1, 1, 1, 1).expand(b, 1, t5, lh, lw)
        w_mean = w_main.float().mean(dim=1, keepdim=True)
        w_min = w_main.float().amin(dim=1, keepdim=True)
        w_up = F.interpolate(torch.cat([w_mean, w_min], dim=1), size=(lh, lw), mode="bilinear", align_corners=False)
        w_up5 = w_up.unsqueeze(2).expand(b, 2, t5, lh, lw).to(dtype=z_cond.dtype)
        ctx_5f = self.ctx_embed(rx_lat_feat, vit_z1_tokens, w_mean, w_min, t=t5)

        delta_1 = self._run_unet_step(z_cond_5f, z_cond_5f, w_up5, hp_map, ctx_5f, ts_val=500.0, step_id_val=0.0)
        z_mid = torch.cat([z_anchor, z_cond + 0.5 * delta_1[:, :, 1:]], dim=2)

        delta_2 = self._run_unet_step(z_mid, z_cond_5f, w_up5, hp_map, ctx_5f, ts_val=250.0, step_id_val=1.0)
        z_out_4f = z_mid[:, :, 1:] + 0.5 * delta_2[:, :, 1:]

        rgb_108, rgb_2x = self.decode_latents(z_out_4f)
        return rgb_108, rgb_2x, z_out_4f[:, :, -1:].detach()


class PatchGANDiscriminator(nn.Module):
    """Compact 4-layer spectral-normalized PatchGAN discriminator at 384x216 resolution."""

    def __init__(self, in_ch: int = 3, base_ch: int = 64):
        super().__init__()
        sn = torch.nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, base_ch, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)),
            nn.GroupNorm(16, base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)),
            nn.GroupNorm(32, base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 4, 1, 4, stride=1, padding=1)),
        )

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        if x01.ndim == 5:
            b, c, t, h, w = x01.shape
            x01 = x01.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        return self.net(x01.float() * 2.0 - 1.0)

    @staticmethod
    def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())

    @staticmethod
    def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
        return -fake_logits.mean()


class PatchGAN3DDiscriminator(nn.Module):
    """4-layer spectral-normalized 3D Spatio-Temporal PatchGAN judging 5-frame 384x216 clips."""

    def __init__(self, in_ch: int = 3, base_ch: int = 64):
        super().__init__()
        sn = torch.nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv3d(in_ch, base_ch, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1))),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv3d(base_ch, base_ch * 2, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1))),
            nn.GroupNorm(16, base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv3d(base_ch * 2, base_ch * 4, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1))),
            nn.GroupNorm(32, base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv3d(base_ch * 4, 1, (3, 4, 4), stride=(1, 1, 1), padding=(1, 1, 1))),
        )

    def forward(self, x01_5d: torch.Tensor) -> torch.Tensor:
        return self.net(x01_5d.float() * 2.0 - 1.0)

    @staticmethod
    def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())

    @staticmethod
    def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
        return -fake_logits.mean()
