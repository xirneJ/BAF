"""Deterministic multi-worker data order and sample-level augmentation seeds.

The training data pipeline must not depend on the current worker RNG.  This
module provides:

* a batch sampler whose permutation is a pure function of
  ``(seed, epoch, rank, dataset identity)``;
* an encoded index space ``epoch * dataset_size + position`` so a worker can
  derive augmentation seeds from stable coordinates without shared state;
* a dataset wrapper that temporarily seeds Python/NumPy/Torch per sample, calls
  the original dataset, and restores the worker RNG state afterwards.

This is the P0-B/P0-C boundary for data.  Strict restore is only claimed for
pipelines built with these primitives; any legacy DataLoader is rejected by the
stateful wrapper.
"""

from __future__ import annotations

import random
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.experiment.rng_protocol import derive_seed

DETERMINISTIC_DATA_VERSION = "bgc-deterministic-data-v1"


class DeterministicBatchSampler:
    """Finite epoch sampler with encoded global positions."""

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        *,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        drop_last: bool = True,
        dataset_id: str = "",
    ):
        if dataset_size < 0 or batch_size <= 0:
            raise ValueError("dataset_size must be >= 0 and batch_size > 0.")
        if rank < 0 or world_size < 1 or rank >= world_size:
            raise ValueError("Invalid rank/world_size.")
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.dataset_id = str(dataset_id)
        self.epoch = 0
        self.is_deterministic = True

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @property
    def version(self) -> str:
        return DETERMINISTIC_DATA_VERSION

    def _permutation(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.dataset_size, dtype=np.int64)
        seed = derive_seed(
            self.seed,
            "data",
            int(epoch),
            self.rank,
            0,
        )
        return np.random.RandomState(seed % (1 << 31)).permutation(self.dataset_size)

    def __iter__(self) -> Iterator[list[int]]:
        indices = self._permutation(self.epoch)
        batch: list[int] = []
        for index in indices:
            batch.append(self.epoch * self.dataset_size + int(index))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_size // self.batch_size
        return (self.dataset_size + self.batch_size - 1) // self.batch_size

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": DETERMINISTIC_DATA_VERSION,
            "epoch": self.epoch,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "batch_size": self.batch_size,
            "drop_last": self.drop_last,
            "shuffle": self.shuffle,
            "dataset_size": self.dataset_size,
            "dataset_id": self.dataset_id,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != DETERMINISTIC_DATA_VERSION:
            raise ValueError(f"Unsupported deterministic data version: {state.get('version')!r}.")
        for key in (
            "seed",
            "rank",
            "world_size",
            "batch_size",
            "drop_last",
            "shuffle",
            "dataset_size",
        ):
            if state.get(key) != getattr(self, key):
                raise ValueError(
                    f"Deterministic sampler config mismatch for {key}: "
                    f"checkpoint={state.get(key)!r}, current={getattr(self, key)!r}."
                )
        self.set_epoch(int(state["epoch"]))


class DeterministicAugmentationDataset(Dataset):
    """Encoded-index dataset with per-sample deterministic random seeds."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        seed: int,
        rank: int = 0,
        augmentation_stream: str = "augmentation",
    ):
        self.dataset = dataset
        self.seed = int(seed)
        self.rank = int(rank)
        self.augmentation_stream = augmentation_stream
        self.dataset_size = len(dataset)
        self.is_deterministic = True

    def __len__(self) -> int:
        return self.dataset_size

    def _decode(self, encoded_index: int) -> tuple[int, int, int]:
        encoded_index = int(encoded_index)
        if encoded_index < 0 or self.dataset_size <= 0:
            raise IndexError(f"Invalid encoded data index: {encoded_index}.")
        epoch, position = divmod(encoded_index, self.dataset_size)
        return epoch, position, position

    def _sample_id(self, base_index: int) -> int:
        if isinstance(self.dataset, Subset):
            try:
                return int(self.dataset.indices[base_index])
            except (IndexError, TypeError):
                return int(base_index)
        return int(base_index)

    def __getitem__(self, encoded_index: int) -> Any:
        epoch, position, base_index = self._decode(encoded_index)
        sample_id = self._sample_id(base_index)
        sample_seed = derive_seed(
            self.seed,
            self.augmentation_stream,
            epoch,
            self.rank,
            position,
            sample_id,
        )

        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        try:
            random.seed(sample_seed)
            np.random.seed(sample_seed % (1 << 32))
            torch.manual_seed(sample_seed)
            return self.dataset[base_index]
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)


def build_deterministic_dataloader(
    base_dataset: Dataset,
    *,
    seed: int,
    batch_size: int,
    rank: int = 0,
    world_size: int = 1,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
    pin_memory: bool = False,
    dataset_id: str = "",
) -> DataLoader:
    dataset = DeterministicAugmentationDataset(
        base_dataset, seed=seed, rank=rank
    )
    sampler = DeterministicBatchSampler(
        len(base_dataset),
        batch_size,
        seed=seed,
        rank=rank,
        world_size=world_size,
        shuffle=shuffle,
        drop_last=drop_last,
        dataset_id=dataset_id,
    )
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_sampler": sampler,
        "num_workers": int(num_workers),
        "persistent_workers": bool(persistent_workers),
        "pin_memory": bool(pin_memory),
    }
    if int(num_workers) > 0 and prefetch_factor is not None:
        kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(**kwargs)
