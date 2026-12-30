"""Image interface. Only the image content and configured model parameters reach the policy."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .experts import ExpertBank
from .fusion import RESOURCES, Fusion


class FaceCrops:
    def __init__(self, model):
        self.model = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.70, 0.30, 100)

    def boxes(self, image):
        if min(image.size) < 32 or min(image.size) * 640 < 32 * max(image.size):
            return []
        ratio = min(1, 640 / max(image.size))
        width, height = (max(1, round(x * ratio)) for x in image.size)
        small = image.resize((width, height), Image.Resampling.BILINEAR)
        pixels = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR)
        self.model.setInputSize((width, height))
        _, found = self.model.detect(pixels)
        if found is None:
            return []
        sizes = found[:, 2] * found[:, 3]
        return [
            self.expand(box[:4], width, height, image.size)
            for box in found[sizes.argsort()[::-1][:2]]
        ]

    @staticmethod
    def expand(box, small_w, small_h, original_size):
        w, h = original_size
        x, y, dx, dy = box * (w / small_w, h / small_h, w / small_w, h / small_h)
        radius = max(dx, dy) * 0.675
        cx, cy = x + dx / 2, y + dy / 2
        return (
            max(0, round(cx - radius)),
            max(0, round(cy - radius)),
            min(w, round(cx + radius)),
            min(h, round(cy + radius)),
        )


def visual(im):
    x = np.asarray(im.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    return (
        gray.std(),
        (x.max(2) - x.min(2)).mean(),
        (dx.mean() + dy.mean()) / 2,
        ((dx > 0.08).mean() + (dy > 0.08).mean()) / 2,
        np.abs(gray - cv2.GaussianBlur(gray, (3, 3), 0)).mean(),
        dx[:, 7::8].mean() + dy[7::8].mean() - dx.mean() - dy.mean(),
    )


class Detector:
    """A stateful CPU detector. Use one instance per worker and call it sequentially."""

    def __init__(self, weights, profile="research"):
        self.profile = profile
        root = Path(weights)
        manifest = json.loads((RESOURCES / "weights.json").read_text())
        for key, info in manifest.items():
            p = root / key
            if not p.is_file() or p.stat().st_size != info["bytes"]:
                raise FileNotFoundError(f"Missing or incomplete {p}. See tools/weights.py")
        self.finder = FaceCrops(root / "omniaid-face-yunet.onnx")
        self.bank = ExpertBank(root)
        self.policy = Fusion(profile)

    def predict(self, source, *, exhaustive=False):
        if isinstance(source, Image.Image):
            image = ImageOps.exif_transpose(source).convert("RGB")
        else:
            with Image.open(source) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
        faces = self.finder.boxes(image)

        def score(key):
            return self.bank.score(key, image, faces)

        values = self.policy.decide([len(faces), *visual(image)], score, exhaustive=exhaustive)
        views = 1 + int(not faces and min(image.size) >= 336 and max(image.size) > 336)
        return dict(profile=self.profile, faces=len(faces), probe_views=views, **values)

    def close(self):
        self.bank.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
