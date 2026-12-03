#!/usr/bin/env python
"""Build a formal FID reference FeatureStats pkl from an approved split file.

This deliberately requires an explicit split text file.  It never derives a
split and never uses train data as a Dev/Final reference.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import Data
from src.metrics import detectors, metric_utils
from src.structs import EasyDict
from src.utils import distributed as dist


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_flat_view(image_dir: Path, names: list[str], root: Path, raw_dir: Path | None) -> Path:
    view = root / "view"
    view.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = image_dir / name
        if source.exists():
            image_source = source
        elif source.is_symlink():
            # The flat view may point at an old AFP location.  Resolve the
            # wnid/filename from the symlink text and use the verified raw val
            # tree instead.
            if raw_dir is None:
                raise FileNotFoundError(f"Broken split image symlink: {source}")
            link_target = Path(os.readlink(source))
            wnid = link_target.parent.name
            image_source = raw_dir / wnid / link_target.name
        else:
            raise FileNotFoundError(f"Split image does not exist: {source}")
        if not (image_source.exists() or image_source.is_symlink()):
            raise FileNotFoundError(f"Resolved image does not exist: {image_source}")
        target = view / name
        if target.exists() or target.is_symlink():
            continue
        os.symlink(os.path.abspath(image_source), target)
        meta = image_dir / name.replace(".jpeg", ".meta.json")
        if meta.exists() or meta.is_symlink():
            os.symlink(os.path.abspath(meta), view / meta.name)
    return view


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--raw-dir", default=None, help="Verified raw val dir for broken flat symlinks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--detector", default="inception")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    split_file = Path(args.split_file).resolve()
    image_dir = Path(args.image_dir).resolve()
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else None
    out = Path(args.out).resolve()
    names = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) != args.count:
        raise SystemExit(f"Split has {len(names)} items, expected {args.count}.")
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing reference: {out}")

    out.parent.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix=f".fid-ref-{args.count}-", dir=str(out.parent)))
    try:
        view = _make_flat_view(image_dir, names, work_root, raw_dir)
        dist.init()
        device = torch.device(args.device)
        with initialize(config_path="../../configs", version_base="1.2"):
            cfg = compose(
                config_name="evaluate.yaml",
                overrides=[
                    f"dataset.src={view}",
                    "dataset.src_val=null",
                    "dataset.eval_stream=null",
                    "dataset.use_val_data_for_eval_stream=false",
                    "dataset.resolution=[1,256,256]",
                    "dataset.shuffle=false",
                    "dataset.local_dir=null",
                    "dataset.num_workers=0",
                    "dataset.persistent_workers=false",
                    "dataset.prefetch_factor=null",
                    "dataset.print_exceptions=true",
                    "dataset.print_traceback=true",
                    "dataset.batch_size=50",
                    "dataset.batch_gpu=50",
                    "dataset.num_accum_rounds=1",
                ],
            )
        dataset_cfg = EasyDict.init_recursively(cfg.dataset)
        data = Data.init_from_cfg(dataset_cfg)
        dataset = data.dataset_eval
        if dataset is None:
            dataset = data.dataset
        if len(dataset) != args.count:
            raise SystemExit(f"Dataset has {len(dataset)} items, expected {args.count}.")
        try:
            dataset[0]
        except Exception as exc:
            raise SystemExit(f"Direct dataset read failed: {exc!r}") from exc

        opts = EasyDict(
            dataset=dataset,
            dataset_stats_dir=str(out.parent),
            device=device,
            verbose=True,
            detector_batch_gpu=args.batch_size,
            cache=False,
            save_partial_stats_freq=None,
        )
        detector = detectors.construct_inception_detector(device, verbose=True)
        stats = metric_utils.compute_feature_stats_for_dataset(
            opts=opts,
            detector=detector,
            resize_frames=(256, 256),
            stats_type="mean_cov",
            max_items=args.count,
        )
        if stats.num_items != args.count:
            raise SystemExit(f"Reference stats contain {stats.num_items} items, expected {args.count}.")
        stats.safe_save(str(out))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    digest = _sha256(out)
    manifest = {
        "version": "bgc-fid-reference-v1",
        "split_file": str(split_file),
        "split_sha256": _sha256(split_file),
        "image_dir": str(image_dir),
        "raw_dir": str(raw_dir) if raw_dir is not None else None,
        "out": str(out),
        "sha256": digest,
        "count": args.count,
        "detector": args.detector,
        "resize_frames": [256, 256],
        "stats_type": "mean_cov",
    }
    manifest_path = out.with_suffix(out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("FID_REFERENCE_OK")
    print("PATH", out)
    print("SHA256", digest)
    print("MANIFEST", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
