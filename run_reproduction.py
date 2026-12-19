"""SC2F-DIC. Compute displacement from 8-bit images on an NVIDIA GPU.

python run_reproduction.py ref.bmp def.bmp --out fields
python run_reproduction.py ref.bmp frame1.bmp frame2.bmp --sequence --mask roi.png
python run_reproduction.py --case all

The last command reads the original benchmark BMPs from a full git clone.
For an offline folder of BMPs use --case all --input-dir PATH.
Each NPZ contains raw_u, raw_v, refined u, v and a Boolean mask. Arrays
are indexed [row, column], in pixels, positive right and down. Use only
masked pixels. The minimum candidate displacement jump is 1 px.

Tested with Python 3.8, NumPy 1.24.4, opencv-python 4.12.0.88,
torch 2.2.1+cu121, torchvision 0.17.1+cu121 and the PyTorch bindings of
NVlabs/tiny-cuda-nn at 2e757bbe781db59c4980d389d7dccbf5edc09669.
GPU floating-point results can vary between runs.
"""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import gaussian_blur
import tinycudann as tcnn

from refinement import refine


LEVELS = 20
BATCH = 65536
INPUT_COMMIT = "53f9dc5cbcfb86cbf815a3ffa95567cbb0370012"


class Displacement(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = tcnn.Encoding(2, {
            "otype": "DenseGrid", "n_levels": LEVELS, "n_features_per_level": 2,
            "base_resolution": 8, "per_level_scale": float(np.float32((300 / 8) ** (1 / 19))),
            "interpolation": "Linear",
        }, seed=1337)
        self.mlp = tcnn.Network(2 * LEVELS, 2, {
            "otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None",
            "n_neurons": 64, "n_hidden_layers": 2,
        }, seed=1337)
        if sum(p.numel() for p in self.encoder.parameters()) != 569232:
            raise RuntimeError("Unexpected DenseGrid layout. Check tiny-cuda-nn version.")
        self.register_buffer("level", torch.arange(LEVELS, dtype=torch.float32).repeat_interleave(2))

    def forward(self, coords, cursor):
        weights = (cursor - self.level + 1.0).clamp(0, 1)
        return self.mlp(self.encoder(coords) * weights[None, :])


def pyramid(image):
    levels = []
    for j in range(LEVELS - 1):
        sigma = 50.0 * 100.0 ** (-j / 18)
        width = int(4 * sigma) // 2 * 2 + 1
        levels.append(gaussian_blur(image, [width, width], [sigma, sigma]))
    return levels + [image]


def image_tensor(a):
    return torch.from_numpy(a.astype(np.float32) / 255.0).cuda()[None, None]


def fit(net, ref, target, coords, xy, valid, sequence, hot):
    h, w = target.shape[-2:]
    deformed = [target] * LEVELS if hot else pyramid(target)
    steps = 600 if hot else 1200
    warmup = 600 if sequence else 800
    milestones = [int(steps * s) for s in (0.65, 0.85)] if sequence else [1000]
    opt = torch.optim.Adam([{"params": net.encoder.parameters()},
                            {"params": net.mlp.parameters()}], lr=0.001)
    schedule = torch.optim.lr_scheduler.MultiStepLR(opt, milestones, gamma=0.5)

    for iteration in range(steps):
        cursor = (LEVELS - 1) * (1.0 if hot else min(iteration / warmup, 1.0))
        low = int(cursor)
        high = min(low + 1, LEVELS - 1)
        alpha = cursor - low
        opt.zero_grad(set_to_none=True)
        ids = valid
        if valid.numel() > BATCH:
            ids = valid[torch.randint(valid.numel(), (BATCH,), device="cuda")]
        warp = xy[ids] + net(coords[ids], cursor)
        grid = warp.view(1, 1, -1, 2).clone()
        grid[..., 0] = 2.0 * grid[..., 0] / (w - 1) - 1.0
        grid[..., 1] = 2.0 * grid[..., 1] / (h - 1) - 1.0

        def sample(level):
            return F.grid_sample(deformed[level], grid, mode="bicubic",
                                 padding_mode="border", align_corners=True).flatten()

        expected = (1 - alpha) * ref[low].flatten()[ids] + alpha * ref[high].flatten()[ids]
        observed = sample(low) if hot else (1 - alpha) * sample(low) + alpha * sample(high)
        loss = (observed - expected).square().mean()
        loss.backward()
        opt.step()
        schedule.step()

    with torch.no_grad():
        raw = torch.cat([net(c, LEVELS - 1).float() for c in coords.split(262144)])
    if not torch.isfinite(raw).all():
        raise FloatingPointError("Non-finite displacement after image matching")
    return raw


def solve(reference, targets, mask=None, sequence=False, seed=20260902):
    """Yield independent or fixed-reference sequential displacement fields."""
    if reference.ndim != 2 or reference.dtype != np.uint8 or min(reference.shape) <= 100:
        raise ValueError("Expected a uint8 grayscale reference larger than 100 px on both axes")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    h, w = reference.shape
    mask = np.ones((h, w), bool) if mask is None else np.asarray(mask, bool)
    if mask.shape != (h, w) or mask.sum() < 3:
        raise ValueError("Mask must match the reference and contain at least 3 pixels")
    flat = torch.from_numpy(mask).cuda().flatten()
    valid = torch.nonzero(flat).flatten()
    y, x = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"),
                          indexing="ij")
    xy = torch.stack([x, y], dim=-1).reshape(-1, 2).float()
    coords = xy / xy.new_tensor([w - 1, h - 1])
    ref = pyramid(image_tensor(reference))
    for index, target in enumerate(targets):
        if target.shape != reference.shape or target.dtype != np.uint8:
            raise ValueError("Every deformed image must match the reference")
        hot = sequence and index > 0
        if not hot:
            torch.manual_seed(seed)
            net = Displacement().cuda()
        raw = fit(net, ref, image_tensor(target), coords, xy, valid, sequence, hot)
        # Keep the sequence's sampling stream independent of postprocessing.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            u, v = refine(raw, mask, valid, flat, sequence=sequence)
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise FloatingPointError("Non-finite displacement after refinement")
        uv = raw.cpu().numpy().reshape(h, w, 2)
        yield dict(raw_u=uv[..., 0], raw_v=uv[..., 1], u=u, v=v, mask=mask)


def read_image(path, historical=False):
    if historical:
        try:
            data = subprocess.check_output(
                ["git", "show", f"{INPUT_COMMIT}:{path}"], cwd=Path(__file__).resolve().parent
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError("Use a full clone or provide the BMPs with --input-dir") from exc
    else:
        data = Path(path).read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def save(directory, name, fields):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / (name + ".npz")
    with path.open("xb") as f:
        np.savez_compressed(f, **fields)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="*", type=Path, help="reference followed by ordered targets")
    parser.add_argument("--case", choices=["star", "fracture", "all"])
    parser.add_argument("--input-dir", type=Path, help="folder with original benchmark BMPs")
    parser.add_argument("--mask", type=Path, help="nonzero pixels define the ROI (.npy or image)")
    parser.add_argument("--sequence", action="store_true", help="carry network weights across targets")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output directory (no overwrite)")
    parser.add_argument("--seed", type=int, default=20260902)
    args = parser.parse_args()
    if args.case:
        if args.images or args.sequence or args.mask:
            parser.error("--case uses unmasked independent benchmark pairs")
        for case in (["star", "fracture"] if args.case == "all" else [args.case]):
            ref, deformed = [
                read_image((args.input_dir or Path()) / f"{case}_{role}.bmp",
                           historical=args.input_dir is None)
                for role in ("reference", "deformed")
            ]
            save(args.out, case, next(solve(ref, [deformed], seed=args.seed)))
        return
    if len(args.images) < 2 or args.input_dir:
        parser.error("provide a reference and at least one target, or use --case")
    mask = None
    if args.mask:
        mask = np.load(args.mask, allow_pickle=False) if args.mask.suffix == ".npy" else read_image(args.mask)
    targets = (read_image(p) for p in args.images[1:])
    for index, fields in enumerate(solve(read_image(args.images[0]), targets, mask,
                                         args.sequence, args.seed), 1):
        save(args.out, f"{index:04d}_{args.images[index].stem}", fields)


if __name__ == "__main__":
    main()


# MIT License
#
# Copyright (c) 2026 mercy
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
