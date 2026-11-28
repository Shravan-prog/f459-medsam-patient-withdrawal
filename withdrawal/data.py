"""Build disjoint patient groups and a reproducible list of withdrawal requests."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import numpy as np


@dataclass(frozen=True)
class Case:
    key: str
    patient: str
    image: str
    mask: str
    split: str
    audit: bool


def build_cases(root, external_manifest, seed, request_count, external_count, kvasir_root=None):
    root = Path(root)
    patients = {}
    seen = {}
    for folder in sorted(root.glob('Patient*')):
        images = {path.name: path for path in (folder / 'Polyp').glob('*.jpg')}
        masks = {path.name: path for path in (folder / 'BinaryMask').glob('*.jpg')}
        if images.keys() != masks.keys():
            raise ValueError(f'Image/mask inventory mismatch: {folder.name}')
        for name, path in images.items():
            digest = sha256(path.read_bytes()).digest()
            other = seen.setdefault(digest, folder.name)
            if other != folder.name:
                raise ValueError(f'Identical image under two patient IDs: {other}, {folder.name}')
        if images:
            patients[folder.name] = [(images[name], masks[name]) for name in sorted(images)]
    if not patients:
        raise ValueError(f'No patient-grouped polyp images at {root}')
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(sorted(patients)))
    held = set(order[:max(1, round(.2 * len(order)))])
    train = [p for p in order if p not in held]
    if not 1 <= request_count <= len(train):
        raise ValueError('Requested withdrawal count must fit training patients')
    requests = set(train[:request_count])
    cases = [Case(f'far/{patient}/{image.stem}', patient, str(image), str(mask),
                  'far_test' if patient in held else 'train', patient in requests)
             for patient, frames in patients.items() for image, mask in frames]
    if external_count:
        external = json.loads(Path(external_manifest).read_text())
        if not 0 < external_count <= len(external):
            raise ValueError('External count exceeds the sealed Kvasir manifest')
        for row in external[:external_count]:
            image_id = row['image_id']
            if kvasir_root is None:
                image, mask = row['image_path'], row['mask_path']
            else:
                if not image_id.isalnum():
                    raise ValueError(f'Invalid Kvasir image ID: {image_id}')
                directory = Path(kvasir_root)
                image = directory / 'images' / f'{image_id}.jpg'
                mask = directory / 'masks' / f'{image_id}.jpg'
            cases.append(Case(f'kvasir/{image_id}', '', str(image), str(mask), 'kvasir_test', False))
    if len({case.key for case in cases}) != len(cases):
        raise ValueError('Duplicate case keys')
    return cases
