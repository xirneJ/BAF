"""Build a flat ImageNet view (the layout expected by FolderDataset) from a
class-folder tree, e.g. /mnt/win/data/imagenet/train/n01440764/*.JPEG.

Output layout (one entry per image):

    <out>/<split>/<name>.jpeg        symlink (default) or copy of the source image
    <out>/<split>/<name>.meta.json   {"class": <sorted class index>}

Class index is the index of the sorted WNID directory, which is the standard
ImageNet class order, so the labels are the usual 0..999 ids.

Typical use on a read-only dataset mount (no copying of the raw 150GB):

    python scripts/bgc/prepare_flat_imagenet.py \
        --raw /mnt/win/data/imagenet --out data/imagenet_flat --per-class 100

then point the dataset at `data/imagenet_flat/train/`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

IMAGE_EXTS = {'.jpeg', '.jpg', '.png'}


def _iter_class_dirs(raw_split: Path):
    class_dirs = sorted(p for p in raw_split.iterdir() if p.is_dir())
    return class_dirs


def _write_meta(meta_path: Path, class_id: int) -> None:
    meta_path.write_text(json.dumps({'class': class_id}), encoding='utf-8')


def build_split(raw_root: Path, out_root: Path, split: str, per_class: int | None, copy_files: bool) -> tuple[int, int]:
    raw_split = raw_root / split
    if not raw_split.is_dir():
        print(f'[skip] {split}: {raw_split} does not exist')
        return 0, 0

    class_dirs = _iter_class_dirs(raw_split)
    if len(class_dirs) == 0:
        print(f'[skip] {split}: {raw_split} has no class subdirectories '
              f'(flat val splits are not supported by this script)')
        return 0, 0

    out_split = out_root / split
    out_split.mkdir(parents=True, exist_ok=True)

    total = 0
    broken = 0
    for class_id, class_dir in enumerate(class_dirs):
        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if per_class is not None:
            files = files[:per_class]
        for src in files:
            if not src.resolve().exists():
                broken += 1
                continue
            name = src.name.lower()
            dst = out_split / name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            if copy_files:
                shutil.copy2(src, dst)
            else:
                os.symlink(src.resolve(), dst)
            _write_meta(out_split / (dst.stem + '.meta.json'), class_id)
            total += 1
            if total % 20000 == 0:
                print(f'  {split}: {total} entries ...', flush=True)

    print(f'[{split}] {len(class_dirs)} classes, {total} entries written to {out_split}'
          + (f' ({broken} broken sources skipped)' if broken else ''))
    return total, broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--raw', type=Path, required=True,
                        help='Raw ImageNet root with <split>/<wnid>/*.JPEG (e.g. /mnt/win/data/imagenet)')
    parser.add_argument('--out', type=Path, required=True,
                        help='Output root; <out>/<split>/ will contain the flat view')
    parser.add_argument('--splits', default='train', help='Comma-separated splits (default: train)')
    parser.add_argument('--per-class', type=int, default=None,
                        help='Take at most N images per class (default: all)')
    parser.add_argument('--copy', action='store_true',
                        help='Copy images instead of creating symlinks (uses much more disk)')
    args = parser.parse_args(argv)

    if not args.raw.is_dir():
        parser.error(f'--raw is not a directory: {args.raw}')

    grand_total = 0
    for split in [s.strip() for s in args.splits.split(',') if s.strip()]:
        total, _broken = build_split(args.raw, args.out, split, args.per_class, args.copy)
        grand_total += total

    if grand_total == 0:
        print('ERROR: nothing was written', file=sys.stderr)
        return 1
    print(f'DONE: {grand_total} entries in {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
