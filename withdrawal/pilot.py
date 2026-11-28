"""Select a fixed small subset for an integration run using the same features."""
from pathlib import Path
import json


def pilot_rows(rows):
    # Use complete patients. The pilot only verifies the full study's pipeline.
    requested = sorted({r['patient'] for r in rows if r['audit']})[:4]
    retained = sorted({r['patient'] for r in rows if r['split']=='train' and not r['audit']})[:10]
    heldout = sorted({r['patient'] for r in rows if r['split']=='far_test'})[:6]
    patients = set(requested + retained + heldout)
    external = [r for r in rows if r['split']=='kvasir_test'][:10]
    return [r for r in rows if r['patient'] in patients] + external


def stage_pilot(cache, destination):
    manifest = json.loads((cache/'manifest.json').read_text())
    manifest['cases'] = pilot_rows(manifest['cases'])
    if any(not (cache / row['feature']).exists() for row in manifest['cases']):
        raise ValueError('Pilot features are still being extracted')
    destination.mkdir(parents=True, exist_ok=True)
    for row in manifest['cases']:
        name = row['feature']
        link = destination / name
        if not link.exists():
            link.symlink_to((cache / name).resolve())
    if (cache/'extraction.jsonl').exists() and not (destination/'extraction.jsonl').exists():
        (destination/'extraction.jsonl').symlink_to((cache/'extraction.jsonl').resolve())
    (destination/'manifest.json').write_text(json.dumps(manifest))


if __name__ == '__main__':
    stage_pilot(Path('data/withdrawal_cache'), Path('data/pilot_cache'))
