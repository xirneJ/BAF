#!/usr/bin/env python
"""Build the pre-registered 10/5/5/30 per-class val split files.

The rule was explicitly approved:
  per class, sort the 50 val files by filename:
    0-9   -> meta_train
    10-14 -> meta_holdout
    15-19 -> dev
    20-49 -> final

This script refuses to overwrite existing split files unless --force is given.
No images are copied or modified; only text manifests and a JSON audit are written.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROLE_SIZES = (
    ("meta_train", 10),
    ("meta_holdout", 5),
    ("dev", 5),
    ("final", 30),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _discover_images(flat_dir: Path) -> dict[int, list[str]]:
    classes: dict[int, list[str]] = {}
    for meta_path in sorted(flat_dir.glob("*.meta.json")):
        with open(meta_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        class_id = int(payload["class"])
        stem = meta_path.name[: -len(".meta.json")]
        image = None
        for suffix in (".jpeg", ".JPEG", ".jpg", ".png"):
            candidate = flat_dir / f"{stem}{suffix}"
            if candidate.exists() or candidate.is_symlink():
                image = candidate.name
                break
        if image is None:
            raise FileNotFoundError(f"No image file found for {meta_path.name}.")
        classes.setdefault(class_id, []).append(image)
    return classes


def build_plan(flat_dir: Path) -> tuple[dict[str, list[str]], dict]:
    classes = _discover_images(flat_dir)
    if len(classes) != 1000:
        raise SystemExit(f"Expected 1000 classes, got {len(classes)}.")
    roles = {role: [] for role, _ in ROLE_SIZES}
    histogram = {}
    for class_id, names in sorted(classes.items()):
        if len(names) != 50:
            raise SystemExit(f"Class {class_id} has {len(names)} images, expected 50.")
        ordered = sorted(names)
        offset = 0
        class_hist = {}
        for role, size in ROLE_SIZES:
            chunk = ordered[offset:offset + size]
            if len(chunk) != size:
                raise SystemExit(f"Class {class_id} role {role} has {len(chunk)} items.")
            roles[role].extend(chunk)
            class_hist[role] = len(chunk)
            offset += size
        histogram[str(class_id)] = class_hist
    if offset != 50:
        raise SystemExit("Class split did not consume all 50 images.")
    return roles, histogram


def audit_roles(roles: dict[str, list[str]]) -> dict:
    sets = {role: set(values) for role, values in roles.items()}
    overlaps = {}
    for left in roles:
        for right in roles:
            if left >= right:
                continue
            overlap = sets[left] & sets[right]
            if overlap:
                overlaps[f"{left}/{right}"] = len(overlap)
    if overlaps:
        raise SystemExit(f"Split overlap detected: {overlaps}.")
    counts = {role: len(values) for role, values in roles.items()}
    if counts != {"meta_train": 10000, "meta_holdout": 5000, "dev": 5000, "final": 30000}:
        raise SystemExit(f"Unexpected role counts: {counts}.")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flat-dir", required=True, help="Directory containing *.meta.json and images")
    parser.add_argument("--out-dir", default="p0_splits")
    parser.add_argument("--write", action="store_true", help="Actually write split files")
    parser.add_argument("--force", action="store_true", help="Overwrite existing split files")
    args = parser.parse_args()

    flat_dir = Path(args.flat_dir)
    roles, histogram = build_plan(flat_dir)
    counts = audit_roles(roles)
    out_dir = Path(args.out_dir)
    existing = [out_dir / f"{role}.txt" for role, _ in ROLE_SIZES if (out_dir / f"{role}.txt").exists()]
    if existing and not args.force:
        raise SystemExit(f"Refusing to overwrite existing split files: {[str(p) for p in existing]}")
    print(json.dumps({"flat_dir": str(flat_dir), "counts": counts, "roles": {k: len(v) for k, v in roles.items()}}, indent=2, sort_keys=True))
    if not args.write:
        print("DRY_RUN only; pass --write to create split files.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for role, _ in ROLE_SIZES:
        path = out_dir / f"{role}.txt"
        path.write_text("\n".join(roles[role]) + "\n", encoding="utf-8")
        hashes[role] = _sha256(path)
    manifest = {
        "version": "p0-splits-v1",
        "source": str(flat_dir.resolve()),
        "rule": "per-class sorted filename: 0-9 meta_train, 10-14 meta_holdout, 15-19 dev, 20-49 final",
        "counts": counts,
        "hashes": hashes,
        "class_histogram": histogram,
    }
    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE", out_dir)
    print("SHA256", json.dumps(hashes, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
