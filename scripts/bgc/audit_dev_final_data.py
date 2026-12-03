#!/usr/bin/env python
"""Read-only audit of available dataset splits/manifests and FID statistics.

This script does not create, move, delete, or select any Dev/Final samples.
It reports what exists so the research owner can confirm the frozen data roles.
"""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_manifest(path: Path) -> bool:
    name = path.name.lower()
    return any(key in name for key in ("split", "manifest", "dev", "final", "meta", "train", "val"))


def _inspect_pickle(path: Path) -> dict:
    info = {"type": None, "num_items": None, "repr": None}
    try:
        with open(path, "rb") as handle:
            obj = pickle.load(handle)
        info["type"] = type(obj).__name__
        for attr in ("num_items", "count", "n"):
            if hasattr(obj, attr):
                info["num_items"] = getattr(obj, attr)
                break
        info["repr"] = repr(obj)[:500]
    except Exception as exc:  # read-only audit must not fail on unrelated pkl
        info["error"] = repr(exc)
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--stats-root", default="data/stats")
    parser.add_argument("--output", default="dev_final_data_audit.json")
    parser.add_argument("--hash-files", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    stats_root = Path(args.stats_root)
    report = {
        "data_root": str(data_root.resolve()),
        "stats_root": str(stats_root.resolve()),
        "directories": [],
        "class_dirs": {},
        "split_like_files": [],
        "fid_stats": [],
        "latent_counts": {},
        "hashes": {},
        "notes": [
            "Read-only audit. No split is selected or modified.",
            "Train/val/50k stats are not automatically Dev 5k or Final 30k.",
        ],
    }

    if data_root.is_dir():
        for path in sorted(data_root.iterdir()):
            if path.is_dir():
                report["directories"].append(str(path))
                try:
                    report["class_dirs"][str(path)] = len(list(path.iterdir()))
                except OSError:
                    pass
        for path in data_root.rglob("*.latents.pkl"):
            parent = str(path.parent)
            report["latent_counts"][parent] = report["latent_counts"].get(parent, 0) + 1
        for path in data_root.rglob("*"):
            if path.is_file() and path.suffix.lower() in (".json", ".txt", ".csv", ".yaml", ".yml"):
                if _looks_like_manifest(path):
                    report["split_like_files"].append(
                        {"path": str(path), "size": path.stat().st_size}
                    )

    if stats_root.is_dir():
        for path in sorted(stats_root.rglob("*.pkl")):
            item = {
                "path": str(path),
                "size": path.stat().st_size,
                "pickle": _inspect_pickle(path),
            }
            if args.hash_files:
                item["sha256"] = _sha256(str(path))
            report["fid_stats"].append(item)

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, default=str)
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
