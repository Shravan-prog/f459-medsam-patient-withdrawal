"""Run the frozen backbone and trained local head on a user-supplied image and box."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.model import MedSAMModel
from withdrawal.adapter import probability
from withdrawal.cache import CHECKPOINT_SHA
from withdrawal.features import FeatureExtractor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--box', nargs=4, type=float, required=True, metavar='XYXY')
    parser.add_argument('--head', type=Path, default=Path('weights/original_adapter.npz'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    with np.load(args.head, allow_pickle=False) as weight:
        head = weight['original']
    model = MedSAMModel(args.checkpoint, CHECKPOINT_SHA, args.device)
    model.set_image(np.asarray(image))
    features = FeatureExtractor(model).decode([args.box])
    field = Image.fromarray(probability(features, head)[0]).resize(image.size, Image.Resampling.BILINEAR)
    mask = np.asarray(field) > .5
    pixels = np.array(image)
    pixels[mask] = np.rint(.52*pixels[mask] + .48*np.array([36,220,145])).astype(np.uint8)
    result = Image.fromarray(pixels)
    ImageDraw.Draw(result).rectangle(args.box, outline=(255,216,70), width=3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        result.save(stream, format='PNG')
    print(f'Saved {args.output} using {model.device}; foreground pixels: {mask.sum()}')


if __name__ == '__main__':
    main()
