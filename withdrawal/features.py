"""Extract fixed prompt-conditioned MedSAM features for a local mask head."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from src.preprocessing import scale_box
from src.prompts import generate_prompts

GRID = 64
QUERY_COUNT = 4  # base + three interventions in each multi-query arm
BOX_SETTINGS = dict(count=QUERY_COUNT-1, base_margin_fraction=.05,
                    translation_fraction=.05, scale_min=.95, scale_max=1.05)


def photo_variants(image):
    # Pixel-coordinate preserving. Gamma and blur survive MedSAM min-max scaling.
    for gamma in (.75, 1.35):
        yield np.rint(255 * (image.astype(np.float32) / 255) ** gamma).astype(np.uint8)
    yield np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(1.5)))


def read_pair(image_path, mask_path):
    with Image.open(image_path) as handle:
        image = np.array(handle.convert('RGB'))
    with Image.open(mask_path) as handle:
        mask = (np.array(handle.convert('L')) >= 128).astype(np.uint8)
    if image.shape[:2] != mask.shape or not mask.any():
        raise ValueError(f'Invalid positive image/mask pair: {image_path}')
    return image, mask


class FeatureExtractor:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def decode(self, boxes):
        model = self.model
        network = model.network
        scaled = np.stack([scale_box(box, model.image_shape) for box in boxes])
        boxes_tensor = torch.as_tensor(scaled, device=model.device).reshape(-1, 1, 4)
        sparse, dense = network.prompt_encoder(points=None, boxes=boxes_tensor, masks=None)
        decoder = network.mask_decoder
        features = []
        hook = decoder.output_upscaling.register_forward_hook(
            lambda module, args, output: features.append(F.avg_pool2d(output, 256 // GRID)))
        try:
            logits, _ = decoder(image_embeddings=model.embedding,
                                image_pe=network.prompt_encoder.get_dense_pe(),
                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                multimask_output=False)
        finally:
            hook.remove()
        base = F.avg_pool2d(logits, 256 // GRID)
        # Fixed feature transform, independent of all local training patients.
        hidden = torch.tanh(features[0] * 2)
        return torch.cat((base, hidden), dim=1).cpu().numpy().astype(np.float16)

    def extract(self, image, mask, image_id, seed, audit):
        prompt = generate_prompts(mask, image_id, seed, BOX_SETTINGS)
        box = prompt['base']['box']
        self.model.set_image(image)
        boxes = [box]
        if audit:
            boxes.extend(row['box'] for row in prompt['variations'])
        original = self.decode(boxes)
        if audit:
            photos = []
            for variant in photo_variants(image):
                self.model.set_image(variant)
                photos.append(self.decode([box]))
            original = np.concatenate([original, *photos])
        small_mask = np.array(Image.fromarray(mask).resize((GRID, GRID), Image.Resampling.NEAREST))
        if not small_mask.any():
            raise ValueError(f'Polyp disappears at grid resolution: {image_id}')
        return original, small_mask, np.asarray(boxes, dtype=np.float32)
