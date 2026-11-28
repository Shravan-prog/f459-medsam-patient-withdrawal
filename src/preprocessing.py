"""MedSAM author's RGB preprocessing, not SAM predictor normalization/padding."""

import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import resize
from src.prompts import validate_box


def prepare_image(image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Expected nonempty HWC uint8 RGB image")
    # Matches MedSAM_Inference.py: cubic square resize, uint8 cast, min-max.
    square = resize(image, (1024, 1024), order=3, preserve_range=True,
                    anti_aliasing=True).astype(np.uint8)
    normalized = (square - square.min()) / max(float(square.max() - square.min()), 1e-8)
    return torch.from_numpy(normalized.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)


def scale_box(box, image_shape):
    box = validate_box(box, image_shape)
    height, width = image_shape
    return np.asarray(box, dtype=np.float32) / np.array([width, height, width, height], dtype=np.float32) * 1024


def restore_probabilities(logits, image_shape):
    # Author's order: sigmoid at low resolution, interpolate probabilities,
    # then threshold at native resolution. Never resize an already binary mask.
    height, width = image_shape
    return F.interpolate(torch.sigmoid(logits), size=(height, width),
                         mode="bilinear", align_corners=False)[0, 0]
