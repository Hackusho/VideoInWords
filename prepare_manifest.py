"""Prepare an offline, deterministic image-group split for VideoInWords.

Input: JSONL rows with the notebook's image/key and IIW fields.
No dataset downloads, image reads, model calls or training.
"""
import argparse
import hashlib
import json
from pathlib import Path


def read_rows(path):
    rows = []
    with Path(path).open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'line {line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'line {line_no}: expected object')
            key, caption = row.get('image/key'), row.get('IIW')
            if not isinstance(key, str) or not key.strip() or key != key.strip():
                raise ValueError(f'line {line_no}: invalid image/key')
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f'line {line_no}: invalid IIW caption')
            rows.append((key, caption))
    return rows


def make_manifest(rows, *, seed=42, validation_fraction=0.1):
    if not 0 < validation_fraction < 1:
        raise ValueError('validation fraction must be between zero and one')
    groups = {}
    for key, caption in rows:
        groups.setdefault(key, set()).add(caption)
    if len(groups) < 2:
        raise ValueError('at least two distinct image keys required')
    ordered = sorted(groups, key=lambda key: (
        hashlib.sha256(f'{seed}\0{key}'.encode('utf-8')).digest(), key))
    count = min(len(ordered) - 1, max(1, int(len(ordered) * validation_fraction + 0.5)))
    validation = set(ordered[:count])
    return {
        'schema_version': 1,
        'seed': seed,
        'validation_fraction': validation_fraction,
        'image_groups': len(groups),
        'annotation_rows': len(rows),
        'unique_annotations': sum(len(captions) for captions in groups.values()),
        'train_keys': sorted(set(groups) - validation),
        'validation_keys': sorted(validation),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-fraction', type=float, default=0.1)
    args = parser.parse_args(argv)
    try:
        manifest = make_manifest(read_rows(args.input), seed=args.seed,
                                 validation_fraction=args.validation_fraction)
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'error: {exc}\n')
    print(f"Prepared {manifest['image_groups']} image groups; no model calls.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
