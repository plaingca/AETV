"""Export fixed-context BBFM inference graphs for ONNX Runtime."""
import argparse
import json
from pathlib import Path

import onnx
import torch
from torch import nn
from torch.nn.utils import parametrize

from aetv.bbfm import LATENT_DIM, LATENT_FRAMES
from aetv.bbfm_inference import _digest, normalize_decoder_padding
from aetv.bbfm_stream import GROUP
from aetv.bbfm_refine import load_refiner
from aetv.bbfm_audio import KVAE_REPO, MonoKVAE


class Encoder(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.codec = codec

    def forward(self, audio):
        return self.codec.encode(audio)[:, LATENT_FRAMES:2 * LATENT_FRAMES]


class Decoder(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.codec = codec

    def forward(self, latents):
        return self.codec.decode(latents)[:, GROUP:2 * GROUP].clamp(-1, 1)


class Refiner(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, latents, noise):
        return self.module(latents, noise)[:, self.module.center]


def export(folder, name, model, inputs, names, output):
    path = folder / f"{name}.onnx"
    with torch.no_grad():
        torch.onnx.export(model.eval(), inputs, str(path), input_names=names, output_names=[output],
                          opset_version=17, dynamo=False)
    if name == "decoder":
        graph = onnx.load(path)
        if normalize_decoder_padding(graph):
            onnx.save(graph, path)
    onnx.checker.check_model(str(path))
    return {path.name: _digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vae", default=KVAE_REPO)
    resources = Path(__file__).resolve().parents[1] / "aetv"
    parser.add_argument("--refiner", type=Path, default=resources / "bbfm_refiner.pt")
    parser.add_argument("--transform", type=Path, default=resources / "bbfm_latents.npz")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    vae = MonoKVAE(args.vae)
    # Bake weight normalization into the convolution kernels once.
    for module in vae.modules():
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
    shape = (1, 3 * LATENT_FRAMES, LATENT_DIM)
    files = export(args.output, "encoder", Encoder(vae), (torch.zeros(1, 3 * GROUP),), ["speech"], "latents")
    files.update(export(args.output, "decoder", Decoder(vae), (torch.zeros(shape),), ["latents"], "speech"))
    refiner = load_refiner(args.refiner, "cpu", transform=args.transform)
    if refiner.history_groups != 1:
        raise ValueError("the station bundle requires the one-group-history refiner")
    files.update(export(args.output, "refiner", Refiner(refiner), (torch.zeros(shape), torch.ones(shape)),
                        ["latents", "noise"], "refined"))
    (args.output / "manifest.json").write_text(json.dumps({
        "format": "aetv-bbfm-onnx-v1", "profile": "spectral-tight",
        "transform_sha256": _digest(args.transform),
        "files": files,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
