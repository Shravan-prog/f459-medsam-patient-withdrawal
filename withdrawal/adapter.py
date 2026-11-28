"""Fit a local residual mask head and simulate patient-level removal."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

RIDGE = 0.015
TARGET_LOGIT = 4.0


@dataclass(frozen=True)
class Stats:
    gram: np.ndarray
    rhs: np.ndarray


def design(features):
    values = np.moveaxis(features.astype(np.float32), -3, -1)
    base = np.clip(values[..., 0], -8, 8)
    x = np.concatenate((values[..., 1:], np.ones_like(values[..., :1])), axis=-1)
    return x, base


def frame_stats(features, mask):
    x, base = design(features)
    x, y = x.reshape(-1, x.shape[-1]).astype(np.float64), mask.ravel()
    fraction = y.mean()
    # Equal foreground/background weight when both exist, normalized per frame.
    weights = np.where(y, .5/fraction, .5/(1-fraction)) if 0 < fraction < 1 else np.ones(y.size)
    weights /= y.size
    residual = TARGET_LOGIT * (2*y.astype(np.float64) - 1) - base.ravel()
    return Stats(x.T @ (weights[:, None] * x), x.T @ (weights * residual))


def average_stats(stats):
    stats = list(stats)
    if not stats:
        raise ValueError('Cannot train without retained patients')
    return Stats(np.mean([s.gram for s in stats], axis=0),
                 np.mean([s.rhs for s in stats], axis=0))


def training_system(stats):
    return stats.gram + RIDGE * np.eye(len(stats.rhs)), stats.rhs


def retrain(stats):
    return np.linalg.solve(*training_system(stats))


def retain_update(original, stats, steps):
    """Limited gradient descent on the retained objective from the existing head."""
    gram, rhs = training_system(stats)
    rate = 1 / np.linalg.eigvalsh(gram)[-1]
    head = original.copy()
    for _ in range(steps):
        head -= rate * (gram @ head - rhs)
    return head


def probability(features, head):
    x, base = design(features)
    return expit(base + x @ np.asarray(head, dtype=np.float32))


def log_loss(probabilities, mask):
    p = np.clip(probabilities, 1e-6, 1-1e-6)
    return -np.mean(np.where(mask, np.log(p), np.log1p(-p)), axis=(-2, -1), dtype=np.float64)


def dice_iou(prediction, mask):
    prediction = prediction > .5
    mask = mask.astype(bool)
    intersection = np.sum(prediction & mask, axis=(-2, -1))
    union = np.sum(prediction | mask, axis=(-2, -1))
    size = np.sum(prediction, axis=(-2, -1)) + np.sum(mask, axis=(-2, -1))
    return (np.divide(2*intersection, size, out=np.ones_like(size, dtype=float), where=size != 0),
            np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union != 0))
