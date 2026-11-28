"""Recreate the experiment and print the paper's main results table."""
import argparse
from pathlib import Path

from withdrawal.cache import build_cache
from withdrawal.evaluate import evaluate
from withdrawal.report import render
from withdrawal.verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--far', required=True)
    parser.add_argument('--kvasir', dest='kvasir_root', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, default=Path('outputs/reproduction'))
    parser.add_argument('--cache', type=Path, default=Path('data/withdrawal_cache'))
    parser.add_argument('--device', default='auto', choices=('auto','mps','cuda','cpu'))
    parser.set_defaults(external_manifest=str(Path(__file__).resolve().parents[1] /
                         'manifests/kvasir_test_ids.json'), external_count=100, seed=42, requests=32)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    build_cache(args)
    evaluate(args.cache, args.output)
    verify(args.cache, args.output)
    render(args.output)
    report = (args.output/'RESULTS.md').read_text()
    start = report.index('| Query condition')
    print(report[start:].split('\n\n', 1)[0])


if __name__ == '__main__':
    main()
