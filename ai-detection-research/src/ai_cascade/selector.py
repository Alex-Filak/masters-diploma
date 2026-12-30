"""Native PROBE tile selection shared by live CPU inference and training."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).with_name("resources") / "selector.npz"
CORNERS = ("tl", "br", "tr", "bl")


def eligible_native_pair(size):
    """Use only after face gating. At 672 the first view becomes the full frame."""
    return min(size) >= 336 and 336 < max(size) < 672


def boxes(w, h):
    assert min(w, h) >= 336 and max(w, h) > 336
    return [
        (x, y, x + 336, y + 336)
        for x, y in [(0, 0), (w - 336, h - 336), (w - 336, 0), (0, h - 336)]
    ]


def maps(im):
    x = np.asarray(im)
    rgb = x.astype(np.float32)
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    u = rgb[:, :, 0] - rgb[:, :, 1]
    v = rgb[:, :, 2] - rgb[:, :, 1]
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(gx, gy)
    lap = np.abs(cv2.Laplacian(y, cv2.CV_32F))
    lum = np.abs(y - cv2.GaussianBlur(y, (5, 5), 1))
    xx = np.abs(cv2.Sobel(y, cv2.CV_32F, 2, 0))
    yy = np.abs(cv2.Sobel(y, cv2.CV_32F, 0, 2))
    uu = np.abs(cv2.Laplacian(u, cv2.CV_32F))
    vv = np.abs(cv2.Laplacian(v, cv2.CV_32F))
    coarse = np.abs(y - cv2.GaussianBlur(y, (13, 13), 3))

    # Pool into 12x12 aligned spatial cells. Each cell covers 28 native pixels per side.
    def pool(a):
        return cv2.resize(a, (12, 12), interpolation=cv2.INTER_AREA)

    def rate(a):
        return pool(a.astype(np.float32))

    def sd(a):
        return np.sqrt(np.maximum(pool(a * a) - pool(a) ** 2, 0.0))

    return np.stack(
        [
            pool(y),
            sd(y),
            pool(np.abs(u)),
            pool(np.abs(v)),
            sd(u),
            sd(v),
            pool(edge),
            sd(edge),
            pool(lap),
            sd(lap),
            pool(lum),
            pool(coarse),
            pool(uu + vv),
            pool(xx + yy),
            pool(np.abs(xx - yy)),
            pool(lap / (5 + edge)),
            pool(np.minimum(5.0, lum)),
            rate(lap < 1),
            rate(lap < 3),
            rate(lap > 15),
            rate(edge < 12),
            rate(edge > 80),
        ],
        axis=-1,
    )


def extract(im):
    return np.stack([maps(im.crop(box)) for box in boxes(*im.size)])


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(22))
        self.register_buffer("sd", torch.ones(22))
        self.model = nn.Sequential(
            nn.Conv2d(22, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 12, 1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        a = (torch.log1p(x) - self.mean) / self.sd
        z = self.model(a.flatten(0, 1).permute(0, 3, 1, 2))
        h = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
        return self.head(h).reshape(-1, 4)


class MaskOppositeSelector:
    """Rank four corner crops for a native diagonal or a full-frame detail."""

    def __init__(self, checkpoint=WEIGHTS):
        self.model = Ranker()
        with np.load(checkpoint, allow_pickle=False) as state:
            self.model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
        self.model.eval()

    @torch.inference_mode()
    def best_corner(self, image):
        if min(image.size) < 336 or max(image.size) <= 336:
            raise ValueError("A detail view requires at least one full native crop")
        features = torch.from_numpy(extract(image)).unsqueeze(0)
        # argmax takes the first maximum, matching stable sorting at evaluation.
        return int(self.model(features)[0].argmax().item())

    def detail(self, image):
        """One native detail for use alongside a resized full image."""
        return image.crop(boxes(*image.size)[self.best_corner(image)])

    def choose(self, image):
        if not eligible_native_pair(image.size):
            raise ValueError("A native diagonal requires a long edge of 337–671 pixels")
        first = self.best_corner(image)
        return first, first ^ 1

    def tiles(self, image, normalize):
        rects = boxes(*image.size)
        return torch.stack([normalize(image.crop(rects[i])) for i in self.choose(image)])
