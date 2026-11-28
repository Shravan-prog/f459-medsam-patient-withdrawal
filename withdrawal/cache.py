"""Create a resumable, content-keyed cache of frozen model features."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.model import MedSAMModel
from withdrawal.data import build_cases
from withdrawal.features import BOX_SETTINGS, GRID, QUERY_COUNT, FeatureExtractor, read_pair
from withdrawal.pilot import pilot_rows

CHECKPOINT_SHA = '34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74'


def build_cache(args):
    cases = build_cases(args.far, args.external_manifest, args.seed, args.requests, args.external_count,
                        args.kvasir_root)
    settings = dict(seed=args.seed, grid=GRID, box=BOX_SETTINGS, queries=QUERY_COUNT,
                    checkpoint_sha256=CHECKPOINT_SHA, extractor_revision=1, device_request=args.device,
                    torch_version=str(torch.__version__))
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        code = hashlib.sha256(json.dumps([settings, case.key, case.audit], sort_keys=True).encode())
        for path in (case.image, case.mask):
            code.update(hashlib.sha256(Path(path).read_bytes()).digest())
        rows.append(dict(asdict(case), feature=code.hexdigest()+'.npz'))
    (cache / 'manifest.json').write_text(json.dumps(dict(settings=settings, cases=rows), indent=2))
    pending = [row for row in rows if not (cache / row['feature']).is_file()]
    if not pending:
        print(f'All {len(rows)} cases already cached.', flush=True)
        return
    model = MedSAMModel(args.checkpoint, CHECKPOINT_SHA, args.device)
    extractor = FeatureExtractor(model)
    start = time.perf_counter()
    print(f'{model.device}: {len(pending)} cases pending ({len(rows)} total)', flush=True)
    timing_path = cache / 'extraction.jsonl'
    # Make a small integration run available while the full cache is generated.
    pilot = {row['key'] for row in pilot_rows(rows)}
    priority = lambda row: (row['key'] not in pilot, not row['audit'])
    for index, row in enumerate(sorted(pending, key=priority), 1):
        image, mask = read_pair(row['image'], row['mask'])
        frame_start = time.perf_counter()
        features, small_mask, boxes = extractor.extract(image, mask, row['key'], args.seed, row['audit'])
        dest = cache / row['feature']
        temp = dest.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.savez(stream, features=features, mask=small_mask, boxes=boxes)
        temp.replace(dest)
        with timing_path.open('a') as stream:
            print(json.dumps(dict(feature=row['feature'], device=str(model.device),
                                  seconds=time.perf_counter()-frame_start)), file=stream)
        if index == 1 or index % 20 == 0 or index == len(pending):
            print(f'{index}/{len(pending)} in {time.perf_counter()-start:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--far', default='data/far_polyp/extracted/Dataset')
    parser.add_argument('--external-manifest', default='manifests/test.json')
    parser.add_argument('--kvasir-root', help='Dataset root when the manifest contains image IDs only')
    parser.add_argument('--external-count', type=int, default=100)
    parser.add_argument('--checkpoint', default='data/checkpoints/medsam_download.pth')
    parser.add_argument('--cache', default='data/withdrawal_cache')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--requests', type=int, default=32)
    parser.add_argument('--device', default='auto', choices=['auto', 'mps', 'cuda', 'cpu'])
    build_cache(parser.parse_args())


if __name__ == '__main__':
    main()
