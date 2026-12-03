#!/usr/bin/env python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Linux multi-worker persistent DataLoader exact-restore check."""
import argparse

import numpy as np
import torch

from src.data.deterministic import build_deterministic_dataloader
from src.data.stateful import StatefulInfiniteDataloader


class _RandomAugDataset(torch.utils.data.Dataset):
    def __init__(self, size: int = 256):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return {
            "index": int(index),
            "noise": float(np.random.rand()),
        }


def _loader(workers: int, persistent: bool):
    return build_deterministic_dataloader(
        _RandomAugDataset(),
        seed=1234,
        batch_size=8,
        rank=0,
        world_size=1,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        prefetch_factor=3 if workers else None,
        persistent_workers=persistent,
    )


def _batch(batch):
    return [(int(i), float(n)) for i, n in zip(batch["index"], batch["noise"])]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--persistent", action="store_true", default=True)
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()

    source = StatefulInfiniteDataloader(_loader(args.workers, args.persistent))
    for _ in range(5):
        next(source)
    state = source.state_dict()
    assert state["strict_supported"] is True
    expected = [_batch(next(source)) for _ in range(args.batches)]

    torch.manual_seed(99999)
    resumed = StatefulInfiniteDataloader(_loader(args.workers, args.persistent))
    resumed.load_state_dict(state)
    actual = [_batch(next(resumed)) for _ in range(args.batches)]
    if actual != expected:
        print("MULTIWORKER_DATA_MISMATCH", flush=True)
        return 1
    print(
        f"MULTIWORKER_DATA_OK workers={args.workers} persistent={args.persistent} batches={args.batches}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
