"""Frozen MedSAM ViT-B adapter with explicitly cached image embeddings."""

import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from segment_anything import sam_model_registry

from src.preprocessing import prepare_image, scale_box, restore_probabilities


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def select_device(requested="auto"):
    available = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "cpu": True}
    if requested != "auto" and requested not in available:
        raise ValueError("Device must be auto, mps, cuda, or cpu")
    for name in (("mps", "cuda", "cpu") if requested == "auto" else (requested,)):
        if available[name]:
            return torch.device(name)
    raise RuntimeError(f"Requested device is unavailable: {requested}")


class MedSAMModel:
    def __init__(self, checkpoint_path, expected_sha256, device="auto"):
        checkpoint = Path(checkpoint_path)
        with checkpoint.open("rb") as stream:
            self.checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if not expected_sha256 or self.checkpoint_sha256 != expected_sha256:
            raise ValueError("Checkpoint SHA-256 mismatch or missing expected digest")
        self.device = select_device(device)
        # Safe tensor-only load, strict architecture compatibility; no download.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.network = sam_model_registry["vit_b"](checkpoint=None)
        self.network.load_state_dict(state, strict=True)
        del state
        self.network.requires_grad_(False)
        self.network.eval()
        self.network.to(self.device)
        self.embedding = None
        self.image_shape = None
        self.encoder_calls = 0
        self.decoder_calls = 0

    @torch.inference_mode()
    def set_image(self, image):
        self.embedding = None
        self.image_shape = None
        synchronize(self.device)
        start = time.perf_counter()
        tensor = prepare_image(image).to(self.device)
        embedding = self.network.image_encoder(tensor)
        synchronize(self.device)
        self.embedding = embedding
        self.image_shape = tuple(image.shape[:2])
        self.encoder_calls += 1
        return time.perf_counter() - start

    @torch.inference_mode()
    def predict(self, box):
        if self.embedding is None:
            raise RuntimeError("Call set_image before predicting")
        synchronize(self.device)
        start = time.perf_counter()
        scaled = scale_box(box, self.image_shape)
        boxes = torch.as_tensor(scaled, device=self.device).reshape(1, 1, 4)
        sparse, dense = self.network.prompt_encoder(points=None, boxes=boxes, masks=None)
        logits, quality = self.network.mask_decoder(
            image_embeddings=self.embedding,
            image_pe=self.network.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        probabilities = restore_probabilities(logits, self.image_shape).cpu().numpy()
        synchronize(self.device)
        self.decoder_calls += 1
        return {"mask": (probabilities > 0.5).astype(np.uint8),
                "probabilities": probabilities, "box_1024": scaled.tolist(),
                "model_quality": float(quality.item()),
                "runtime_seconds": time.perf_counter() - start}
