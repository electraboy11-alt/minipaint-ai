"""Makes pictures bigger and sharper with a small neural network, which draws the missing
detail instead of stretching the pixels (super-resolution).

Model: Real-ESRGAN "realesr-general-x4v3" by Xintao Wang et al. (backend/models/
realesr-general-x4v3.pth, about 5 MB, BSD 3-Clause; see realesr-general-x4v3.LICENSE),
made for real photos, enlarges 4x. The network is small (convolutions, then the pixels are
rearranged 4x bigger), so it is built here with torch alone: no package to add, which could
pull in a torch build without graphics-card support. Runs in the worker process, on the
graphics card when there is one, in tiles so a 4 GB card is enough.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any

from PIL import Image

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "realesr-general-x4v3.pth")
TILE = 256  # input pixels per tile side
PAD = 16  # overlap around each tile, cut off after, so tiles meet without seams
# Below this the model's own drawing is no better than plain resizing.
WORTH = 1.3
# LOCAL_UPSCALE_PLAIN_UP_TO: enlargements up to this many times (both sides) are resized plainly
# instead of drawn by the network, which is faster and draws nothing new. Empty: off (only
# below WORTH). Held to 1..4.
PLAIN_UP_TO = "LOCAL_UPSCALE_PLAIN_UP_TO"

_model: Any = None


SCALE = 4


def available() -> bool:
    return os.path.isfile(MODEL) and importlib.util.find_spec("torch") is not None


def _network(weights: dict[str, Any]) -> Any:
    """The network the weights belong to: a 3x3 convolution with a PReLU after it, repeated,
    and a last convolution to SCALE*SCALE*3 channels that are rearranged into pixels; the
    input, enlarged plainly, is added (the network draws only the difference)."""
    import torch
    from torch import nn

    convs = sorted({int(k.split(".")[1]) for k in weights if k.endswith(".bias")})
    layers: list[nn.Module] = []
    for i in range(convs[-1] + 1):
        if i in convs:
            out_ch, in_ch = weights[f"body.{i}.weight"].shape[:2]
            layers.append(nn.Conv2d(in_ch, out_ch, 3, 1, 1))
        else:
            layers.append(nn.PReLU(num_parameters=weights[f"body.{i}.weight"].shape[0]))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = nn.functional.pixel_shuffle(self.body(x), SCALE)
            return out + nn.functional.interpolate(x, scale_factor=SCALE, mode="nearest")

    net = Net()
    net.load_state_dict(weights)
    return net.eval()


def _load(device: str) -> Any:
    global _model
    if _model is None:
        import torch

        weights = torch.load(MODEL, map_location="cpu", weights_only=True)  # tensors only, no code
        _model = _network(weights.get("params", weights))
    return _model.to(device)


def enlarge4(img: Image.Image, device: str) -> Image.Image:
    """img, 4 times as wide and high, with detail drawn in."""
    import numpy as np
    import torch

    model = _load(device)
    half = device == "cuda"
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]
    s = SCALE
    out = np.zeros((h * s, w * s, 3), dtype=np.uint8)  # bytes: a 4x picture is big
    with torch.no_grad():
        for y in range(0, h, TILE):
            for x in range(0, w, TILE):
                y0, x0 = max(0, y - PAD), max(0, x - PAD)
                y1, x1 = min(h, y + TILE + PAD), min(w, x + TILE + PAD)
                t = torch.from_numpy(rgb[y0:y1, x0:x1]).permute(2, 0, 1)[None].to(device)
                if half:
                    model.half()
                    t = t.half()
                r = (model(t)[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
                ty, tx = (y - y0) * s, (x - x0) * s
                th, tw = (min(h, y + TILE) - y) * s, (min(w, x + TILE) - x) * s
                out[y * s:y * s + th, x * s:x * s + tw] = r[ty:ty + th, tx:tx + tw]
    return Image.fromarray(out)


def unload() -> None:
    """Release the network and any GPU reference between local AI requests."""
    global _model
    _model = None


def plain_up_to() -> float | None:
    """The LOCAL_UPSCALE_PLAIN_UP_TO setting held to 1..4, or None when it is off or not a number."""
    import math

    raw = os.environ.get(PLAIN_UP_TO, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return None
    return min(4.0, max(1.0, value)) if math.isfinite(value) else None


def resize(img: Image.Image, size: tuple[int, int], device: str) -> Image.Image:
    """img at `size`: drawn by the network when that is a real enlargement, else resized."""
    if size[0] < img.width * WORTH and size[1] < img.height * WORTH:
        return img.resize(size, Image.LANCZOS)
    most = plain_up_to()
    if most is not None and size[0] <= img.width * most and size[1] <= img.height * most:
        return img.resize(size, Image.LANCZOS)
    big = enlarge4(img, device)
    return big if big.size == size else big.resize(size, Image.LANCZOS)
