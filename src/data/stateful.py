"""Minimal stateful infinite DataLoader for BGC P0-B checkpoint resume.

The wrapper records the batch position inside the current DataLoader epoch and
the Torch CPU RNG state captured immediately before that epoch iterator was
created.  Restoring that state recreates the same sampler base seed and fast-
forwards to the saved position.  Worker/attempt-level determinism remains a
P0-C concern.
"""

from __future__ import annotations

from typing import Any, Iterator

import torch


class StatefulInfiniteDataloader:
    def __init__(self, dataloader: torch.utils.data.DataLoader):
        self.dataloader = dataloader
        self._iterator: Iterator | None = None
        self._epoch = 0
        self._position = 0
        self._epoch_start_rng_state: torch.Tensor | None = None

    def _start_new_epoch(self) -> None:
        # Capture immediately before iter(dataloader), which draws the
        # DataLoader sampler base seed from the global Torch RNG.
        self._epoch_start_rng_state = torch.get_rng_state().clone()
        self._iterator = iter(self.dataloader)
        self._position = 0

    def __iter__(self) -> "StatefulInfiniteDataloader":
        return self

    def __next__(self) -> Any:
        if self._iterator is None:
            self._start_new_epoch()
        assert self._iterator is not None
        assert self._epoch_start_rng_state is not None
        try:
            batch = next(self._iterator)
        except StopIteration:
            self._epoch += 1
            self._start_new_epoch()
            assert self._iterator is not None
            batch = next(self._iterator)
        self._position += 1
        return batch

    def state_dict(self) -> dict[str, Any]:
        if self._epoch_start_rng_state is None:
            self._start_new_epoch()
        return {
            "version": 1,
            "epoch": self._epoch,
            "position": self._position,
            "epoch_start_rng_state": self._epoch_start_rng_state.clone(),
            "dataloader_length": len(self.dataloader),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != 1:
            raise ValueError(f"Unsupported data state version: {state.get('version')!r}.")
        self._epoch = int(state["epoch"])
        self._position = int(state["position"])
        epoch_start = state.get("epoch_start_rng_state")
        if not isinstance(epoch_start, torch.Tensor):
            raise ValueError("Data state is missing epoch_start_rng_state.")
        torch.set_rng_state(epoch_start.clone())
        self._iterator = iter(self.dataloader)
        self._epoch_start_rng_state = epoch_start.clone()
        for _ in range(self._position):
            next(self._iterator)
