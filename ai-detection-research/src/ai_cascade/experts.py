"""CPU expert adapters. The bank retains at most one large expert between calls."""

import gc
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as TF
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageClassification,
    CLIPVisionConfig,
    CLIPVisionModel,
    Dinov2WithRegistersConfig,
)

from .selector import MaskOppositeSelector, eligible_native_pair


class Probe(nn.Module):
    """Released DINOv2 classifier with registers and the CLS pooling option."""

    def __init__(self, config):
        super().__init__()
        self.backbone = AutoModel.from_config(config)
        self.fc = nn.Linear(config.hidden_size, 1)

    def forward(self, batch):
        return self.fc(self.backbone(batch)[0][:, 0]).flatten().sigmoid()


def probe_model(folder):
    config = Dinov2WithRegistersConfig.from_json_file(folder / "dinov2-registers-large-config.json")
    with torch.device("meta"):
        model = Probe(config)
    checkpoint = torch.load(
        folder / "DINOv2_best_model_step_34999.pth",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, assign=True)
    return model.eval()


def effort_model(path):
    config = CLIPVisionConfig(
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=24,
        num_attention_heads=16,
        image_size=224,
        patch_size=14,
    )
    with torch.device("meta"):
        vision = CLIPVisionModel(config)
        head = nn.Linear(1024, 2)
    emb = vision.vision_model.embeddings
    emb.position_ids = torch.arange(emb.num_positions).expand(1, -1)
    model = nn.ModuleList([vision, head])
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def normalize(image):
    return TF.normalize(TF.to_tensor(image), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def probe_batch(image, has_face, selector):
    """One view unless both sides fit a native window and no face was found."""
    w, h = image.size
    paired = not has_face and min(w, h) >= 336 and max(w, h) > 336
    if paired and eligible_native_pair(image.size):
        return selector.tiles(image, normalize)
    if max(w, h) >= 672:
        base = normalize(image.resize((336, 336), Image.Resampling.BICUBIC))
    elif min(w, h) < 336:
        # Match the released tiling implementation on small frames.
        pixels = np.tile(np.asarray(image), ((335 + h) // h, (335 + w) // w, 1))
        base = normalize(pixels[:336, :336])
    else:
        base = normalize(image.crop((0, 0, 336, 336)))
    if not paired:
        return base[None]
    return torch.stack([base, normalize(selector.detail(image))])


def face_tensor(face):
    pixels = cv2.resize(np.asarray(face), (224, 224), interpolation=cv2.INTER_LINEAR)
    return TF.normalize(
        TF.to_tensor(pixels),
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )


class ExpertBank:
    def __init__(self, root):
        self.root = Path(root)
        self.selector = MaskOppositeSelector()
        self.current = self.model = self.processor = None

    def close(self):
        self.current = self.model = self.processor = None
        gc.collect()

    def load(self, name):
        if self.current == name:
            return
        self.close()
        if name == "probe":
            self.model = probe_model(self.root / "social-local-edit/published-detectors")
        elif name == "effort":
            self.model = effort_model(self.root / "adaptive-image-router/effort-inference-fp32.pt")
        elif name == "swinv2":
            folder = self.root / "omniaid-swin"
            self.processor = AutoImageProcessor.from_pretrained(
                folder, local_files_only=True, use_fast=False
            )
            self.model = AutoModelForImageClassification.from_pretrained(
                folder, local_files_only=True, use_safetensors=True
            ).eval()
            if self.model.config.label2id != {"artificial": 0, "real": 1}:
                raise ValueError("Unexpected SwinV2 class order")
        else:
            raise KeyError(name)
        self.current = name

    @torch.inference_mode()
    def score(self, name, image, faces):
        self.load(name)
        if name == "swinv2":
            pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"]
            return self.model(pixel_values=pixel_values).logits.softmax(1)[0, 0].item()
        if name == "effort":
            if not faces:
                raise ValueError("Effort needs a face")
            batch = torch.stack([face_tensor(image.crop(b)) for b in faces])
            vision, head = self.model
            logits = head(vision(pixel_values=batch).pooler_output)
            return logits.float().softmax(1)[:, 1].max().item()
        batch = probe_batch(image, bool(faces), self.selector)
        return self.model(batch).max().item()
