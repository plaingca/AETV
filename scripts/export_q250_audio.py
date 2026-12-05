#!/usr/bin/env python3
"""Export the trained split-edge Q250 audio stack for ONNX inference."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch


def load_architecture(path):
    name = "aetv._q250_audio_export_models"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class VAEEncoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, pcm):
        return self.vae.encode_waveform(pcm)


class VAEDecoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latents):
        return self.vae.decode_latents(latents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--architecture", type=Path, required=True,
                        help="audio_jscc.py from the training checkout")
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--vae", default="kandinskylab/KVAE-Audio-Stereo")
    parser.add_argument("--vae-subfolder", default="diffusers")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    arch = load_architecture(args.architecture)
    source = torch.load(args.encoder, map_location="cpu", weights_only=True)
    tuned = torch.load(args.decoder, map_location="cpu", weights_only=True)
    cfg = arch.AudioJSCCConfig(**source["config"])
    if (cfg.num_samples, cfg.audio_channels, cfg.vae_latent_frames,
            cfg.vae_latent_channels, cfg.latent_budget) != (48000, 2, 50, 128, 19200):
        raise ValueError("The checkpoint does not match the Q250 split-edge audio geometry")
    encoder = arch.AudioJSCCEncoder(cfg)
    encoder.load_state_dict(source["encoder"])
    decoder = arch.AudioJSCCDecoder(cfg)
    decoder.load_state_dict(tuned["decoder"])
    del source
    vae = arch.KVAEAudioWrapper.from_pretrained(args.vae, subfolder=args.vae_subfolder)
    # Freeze the effective weights instead of exporting weight normalization.
    for layer in vae.modules():
        if torch.nn.utils.parametrize.is_parametrized(layer, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
    specs = (
        ("vae-encode", VAEEncoder(vae), ("pcm",), ((1, 2, 67200),)),
        ("vae-decode", VAEDecoder(vae), ("latents",), ((1, 128, 70),)),
        ("jscc-encode", encoder, ("latents",), ((1, 128, 50),)),
        ("jscc-decode", decoder, ("symbols", "weights"), ((1, 19200), (1, 19200))),
    )
    with torch.no_grad():
        for name, model, inputs, shapes in specs:
            print(f"Exporting {name}", flush=True)
            # Temporarily disable fused MHA so the trace stays provider-neutral.
            torch.backends.mha.set_fastpath_enabled(False)
            model.eval().to(args.device)
            samples = tuple(torch.full(shape, .1, device=args.device) for shape in shapes)
            expected = model(*samples)
            torch.onnx.export(
                model, samples, args.output / f"{name}.onnx",
                input_names=list(inputs), output_names=["output"], opset_version=18, dynamo=False,
            )
            if name == "vae-decode":
                from aetv.q250_directml import audio_decoder_for_directml

                path = args.output / f"{name}.onnx"
                graph = audio_decoder_for_directml(path)
                if isinstance(graph, bytes):
                    path.write_bytes(graph)
            import numpy as np

            np.savez(args.output / f"{name}.check.npz", output=expected.detach().cpu().numpy(),
                     **{key: x.cpu().numpy() for key, x in zip(inputs, samples, strict=True)})
            model.cpu()
    (args.output / "q250-audio.json").write_text(json.dumps({
        "format": "aetv-q250-split50-v1",
        "decoder_step": int(tuned["step"]),
        "models": {name: f"{name}.onnx" for name, _, _, _ in specs},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
