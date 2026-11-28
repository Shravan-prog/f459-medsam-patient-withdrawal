"""Reproducible original/perturbed boxes in original-image coordinates.

Boxes are float XYXY, with exclusive upper edges: 0 <= x0 < x1 <= width
and 0 <= y0 < y1 <= height. A pixel at (x, y) occupies [x,x+1) x [y,y+1).
No rounding occurs here. Model-specific coordinate transforms belong to Phase 4.
"""

import hashlib
import math
import random

import numpy as np


def validate_box(box, image_shape):
    """Reject invalid, collapsed, nonfinite, or out-of-bounds XYXY boxes."""
    if len(image_shape) != 2 or any(int(v) != v or v <= 0 for v in image_shape):
        raise ValueError("image_shape must be positive (height, width)")
    height, width = image_shape
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Box must have four finite coordinates")
    x0, y0, x1, y1 = values
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Box collapsed, inverted, or outside image bounds")
    return values.tolist()


def clip_box(box, image_shape):
    """Clip edges independently, then reject boxes collapsed by clipping."""
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Box must have four finite coordinates")
    if values[0] >= values[2] or values[1] >= values[3]:
        raise ValueError("Box collapsed or inverted before clipping")
    height, width = image_shape
    result = np.clip(values, [0, 0, 0, 0], [width, height, width, height])
    return validate_box(result, image_shape)


def base_box_from_mask(mask, margin_fraction=0.05):
    """Enclose all foreground components; margin is per side of tight box."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a nonempty 2D binary mask array")
    if not math.isfinite(margin_fraction) or not 0 <= margin_fraction < 1:
        raise ValueError("margin_fraction must be finite and in [0, 1)")
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("Empty foreground cannot define a box prompt")
    tight = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    mx = (tight[2] - tight[0]) * margin_fraction
    my = (tight[3] - tight[1]) * margin_fraction
    expanded = [tight[0] - mx, tight[1] - my, tight[2] + mx, tight[3] + my]
    final = clip_box(expanded, mask.shape)
    return {"prompt_id": "base", "tight_box": tight, "unclipped_box": expanded,
            "box": final, "clipped": final != expanded}


def perturb_boxes(base_box, image_shape, *, seed, count=10,
                  translation_fraction=0.05, scale_min=0.95, scale_max=1.05,
                  max_attempts=1000):
    """Perturb only the fixed base box; never consult the reference mask.

    Each draw translates by fractions of the clipped base width/height, and
    scales those dimensions independently. Duplicate valid boxes are retained
    and logged; rejecting them would bias the sampling distribution.
    """
    base = validate_box(base_box, image_shape)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if type(max_attempts) is not int or max_attempts < count:
        raise ValueError("max_attempts must be >= count")
    if not math.isfinite(translation_fraction) or not 0 <= translation_fraction < 1:
        raise ValueError("translation_fraction must be finite and in [0, 1)")
    if not all(math.isfinite(v) for v in (scale_min, scale_max)) or not 0 < scale_min <= 1 <= scale_max:
        raise ValueError("Scales must satisfy 0 < scale_min <= 1 <= scale_max")
    rng = random.Random(seed)
    bw, bh = base[2] - base[0], base[3] - base[1]
    cx, cy = (base[0] + base[2]) / 2, (base[1] + base[3]) / 2
    variations, rejected = [], []
    seen = {tuple(base): "base"}
    for attempt in range(1, max_attempts + 1):
        dx = rng.uniform(-translation_fraction, translation_fraction) * bw
        dy = rng.uniform(-translation_fraction, translation_fraction) * bh
        sx, sy = rng.uniform(scale_min, scale_max), rng.uniform(scale_min, scale_max)
        # Preserve exact bitwise identity when perturbations are disabled.
        if dx == dy == 0 and sx == sy == 1:
            raw = base.copy()
        else:
            raw = [cx + dx - bw * sx / 2, cy + dy - bh * sy / 2,
                   cx + dx + bw * sx / 2, cy + dy + bh * sy / 2]
        try:
            final = clip_box(raw, image_shape)
        except ValueError as error:
            rejected.append({"attempt": attempt, "unclipped_box": raw, "reason": str(error)})
            continue
        prompt_id = f"variation_{len(variations) + 1:02d}"
        effective_dx = (final[0] + final[2]) / 2 - cx
        effective_dy = (final[1] + final[3]) / 2 - cy
        variations.append({
            "prompt_id": prompt_id, "attempt": attempt,
            "requested_translation_pixels": [dx, dy], "requested_scale": [sx, sy],
            "unclipped_box": raw, "box": final, "clipped": final != raw,
            "effective_translation_pixels": [effective_dx, effective_dy],
            "effective_scale": [(final[2] - final[0]) / bw, (final[3] - final[1]) / bh],
            "duplicate_of": seen.get(tuple(final)),
        })
        seen.setdefault(tuple(final), prompt_id)
        if len(variations) == count:
            return {"variations": variations, "rejected_attempts": rejected}
    raise ValueError(f"Could not generate {count} valid boxes after {max_attempts} attempts; rejected={len(rejected)}")


def generate_prompts(mask, image_id, seed, settings):
    """Generate a base and variations, independently of dataset iteration order."""
    if not isinstance(image_id, str) or not image_id:
        raise ValueError("image_id must be a nonempty string")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Configured seed must be an integer in [0, 2**32)")
    if settings.get("prompt_type", "box") != "box":
        raise ValueError("Phase 3 supports bounding-box prompts only")
    base = base_box_from_mask(mask, settings["base_margin_fraction"])
    # Stable SHA-256 derivation, not Python's process-randomized hash().
    derived_seed = int.from_bytes(hashlib.sha256(f"{seed}:{image_id}".encode()).digest()[:8], "big")
    generated = perturb_boxes(base["box"], np.asarray(mask).shape, seed=derived_seed,
                              count=settings["count"], translation_fraction=settings["translation_fraction"],
                              scale_min=settings["scale_min"], scale_max=settings["scale_max"])
    return {"image_id": image_id, "seed": seed, "derived_seed": derived_seed,
            "image_shape": list(np.asarray(mask).shape),
            "coordinate_convention": "float XYXY, exclusive upper edges, original image space",
            "base": base, **generated}
