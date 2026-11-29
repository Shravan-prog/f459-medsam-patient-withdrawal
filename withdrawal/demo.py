"""Run the frozen backbone and trained local head on a user-supplied image and box."""
import argparse
import shlex
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.model import MedSAMModel
from src.prompts import validate_box
from withdrawal.adapter import probability
from withdrawal.cache import CHECKPOINT_SHA
from withdrawal.features import FeatureExtractor


def segment(extractor, head, source_path, box, output):
    with Image.open(source_path) as source:
        image = source.convert('RGB')
    box = validate_box(box, (image.height, image.width))
    extractor.model.set_image(np.asarray(image))
    features = extractor.decode([box])
    field = Image.fromarray(probability(features, head)[0]).resize(image.size, Image.Resampling.BILINEAR)
    mask = np.asarray(field) > .5
    pixels = np.array(image)
    pixels[mask] = np.rint(.52*pixels[mask] + .48*np.array([36,220,145])).astype(np.uint8)
    result = Image.fromarray(pixels)
    ImageDraw.Draw(result).rectangle(box, outline=(255,216,70), width=3)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        result.save(stream, format='PNG')
    print(f'Saved {output} using {extractor.model.device}; foreground pixels: {mask.sum()}')


def interactive(extractor, head):
    print(f'MedSAM and the adapter are loaded on {extractor.model.device}.', flush=True)
    print('Enter IMAGE X_MIN Y_MIN X_MAX Y_MAX OUTPUT_PNG, or quit. Quote paths containing spaces.')
    while True:
        try:
            line = input('medsam> ').strip()
        except (EOFError, KeyboardInterrupt):
            return
        if line == 'quit':
            return
        if not line:
            continue
        try:
            image, x0, y0, x1, y1, output = shlex.split(line)
            box = [float(value) for value in (x0, y0, x1, y1)]
            segment(extractor, head, image, box, Path(output))
        except (ValueError, OSError) as error:
            print(f'Cannot segment: {error}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--image')
    parser.add_argument('--box', nargs=4, type=float, metavar='XYXY')
    parser.add_argument('--head', type=Path, default=Path('weights/original_adapter.npz'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--interactive', action='store_true', help='Load once and accept repeated image queries')
    args = parser.parse_args()
    query = (args.image, args.box, args.output)
    if args.interactive and any(value is not None for value in query):
        parser.error('--interactive takes image queries at the prompt')
    if not args.interactive and any(value is None for value in query):
        parser.error('Supply --image, --box and --output, or use --interactive')

    with np.load(args.head, allow_pickle=False) as weight:
        head = weight['original']
    extractor = FeatureExtractor(MedSAMModel(args.checkpoint, CHECKPOINT_SHA, args.device))
    if args.interactive:
        interactive(extractor, head)
    else:
        segment(extractor, head, args.image, args.box, args.output)


if __name__ == '__main__':
    main()
