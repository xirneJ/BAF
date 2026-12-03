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

    def _set_sampler_epoch(self) -> None:
        sampler = getattr(self.dataloader, "batch_sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self._epoch)
        elif sampler is not None and hasattr(sampler, "sampler") and hasattr(sampler.sampler, "set_epoch"):
            sampler.sampler.set_epoch(self._epoch)

    def _start_new_epoch(self) -> None:
        self._set_sampler_epoch()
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
        num_workers = int(getattr(self.dataloader, "num_workers", 0) or 0)
        persistent = bool(getattr(self.dataloader, "persistent_workers", False))
        sampler = getattr(self.dataloader, "batch_sampler", None)
        deterministic_order = bool(getattr(sampler, "is_deterministic", False))
        strict_supported = deterministic_order or (num_workers == 0 and not persistent)
        sampler_state = sampler.state_dict() if hasattr(sampler, "state_dict") else None
        return {
            "version": 1,
            "epoch": self._epoch,
            "position": self._position,
            "epoch_start_rng_state": self._epoch_start_rng_state.clone(),
            "dataloader_length": len(self.dataloader),
            "strict_supported": strict_supported,
            "deterministic_order": deterministic_order,
            "sampler_state": sampler_state,
            "strict_reason": (
                ""
                if strict_supported
                else "multi-worker/persistent DataLoader restore is not strictly verified"
            ),
            "loader_signature": {
                "num_workers": num_workers,
                "persistent_workers": persistent,
                "batch_size": getattr(self.dataloader, "batch_size", None),
                "drop_last": bool(getattr(self.dataloader, "drop_last", False)),
                "dataset_length": len(self.dataloader.dataset),
                "deterministic_order": deterministic_order,
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != 1:
            raise ValueError(f"Unsupported data state version: {state.get('version')!r}.")
        if not state.get("strict_supported", False):
            raise ValueError(
                "Data state is not strictly restorable: "
                f"{state.get('strict_reason', 'unknown reason')}"
            )
        current_signature = {
            "num_workers": int(getattr(self.dataloader, "num_workers", 0) or 0),
            "persistent_workers": bool(getattr(self.dataloader, "persistent_workers", False)),
            "batch_size": getattr(self.dataloader, "batch_size", None),
            "drop_last": bool(getattr(self.dataloader, "drop_last", False)),
            "dataset_length": len(self.dataloader.dataset),
            "deterministic_order": bool(
                getattr(getattr(self.dataloader, "batch_sampler", None), "is_deterministic", False)
            ),
        }
        if current_signature != state.get("loader_signature"):
            raise ValueError(
                "DataLoader configuration differs from the checkpoint data state: "
                f"checkpoint={state.get('loader_signature')}, current={current_signature}."
            )
        self._epoch = int(state["epoch"])
        self._position = int(state["position"])
        epoch_start = state.get("epoch_start_rng_state")
        if not isinstance(epoch_start, torch.Tensor):
            raise ValueError("Data state is missing epoch_start_rng_state.")
        self._set_sampler_epoch()
        sampler = getattr(self.dataloader, "batch_sampler", None)
        sampler_state = state.get("sampler_state")
        if sampler_state is not None and sampler is not None and hasattr(sampler, "load_state_dict"):
            sampler.load_state_dict(sampler_state)
            self._epoch = int(state["epoch"])
            self._set_sampler_epoch()
        torch.set_rng_state(epoch_start.clone())
        self._iterator = iter(self.dataloader)
        self._epoch_start_rng_state = epoch_start.clone()
        for _ in range(self._position):
            next(self._iterator)
