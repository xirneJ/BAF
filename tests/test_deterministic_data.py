import sys
import types

import numpy as np
import pytest
import torch

for _name in (
    "torchvision",
    "torchvision.transforms",
    "torchvision.transforms.functional",
    "torchvision.utils",
):
    _module = types.ModuleType(_name)
    sys.modules.setdefault(_name, _module)
sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
sys.modules["torchvision.transforms"].functional = sys.modules["torchvision.transforms.functional"]
sys.modules["torchvision"].utils = sys.modules["torchvision.utils"]

from src.data.deterministic import (
    DeterministicAugmentationDataset,
    DeterministicBatchSampler,
    build_deterministic_dataloader,
)
from src.data.stateful import StatefulInfiniteDataloader


class _RandomAugDataset(torch.utils.data.Dataset):
    def __init__(self, size=32):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        # Deliberately uses the global NumPy RNG, like the real video-pipeline
        # random offset/resize code.
        noise = float(np.random.rand())
        return {"index": int(index), "noise": noise}


def _loader(num_workers=0, persistent_workers=False):
    return build_deterministic_dataloader(
        _RandomAugDataset(),
        seed=123,
        batch_size=4,
        rank=0,
        world_size=1,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
    )


def _collect(loader, count):
    return [batch for _, batch in zip(range(count), loader)]


def _signature(batch):
    return [(int(i), float(n)) for i, n in zip(batch["index"], batch["noise"])]


@pytest.mark.parametrize("num_workers,persistent", [(0, False)])
def test_deterministic_loader_restores_exact_next_batch_and_augmentation(num_workers, persistent):
    loader = _loader(num_workers, persistent)
    source = StatefulInfiniteDataloader(loader)
    for _ in range(3):
        next(source)
    state = source.state_dict()
    expected = _signature(source.__next__())

    torch.manual_seed(999)  # do not let global RNG mask an incorrect restore
    restored = StatefulInfiniteDataloader(_loader(num_workers, persistent))
    restored.load_state_dict(state)
    actual = _signature(restored.__next__())
    assert state["strict_supported"] is True
    assert actual == expected


@pytest.mark.skipif(sys.platform == "win32", reason="multi-worker restore is verified on Linux CI/server")
@pytest.mark.parametrize("num_workers,persistent", [(6, True), (2, True)])
def test_multi_worker_persistent_exact_restore_matches_continuous_run(num_workers, persistent):
    continuous = StatefulInfiniteDataloader(_loader(num_workers, persistent))
    pre = [_signature(continuous.__next__()) for _ in range(5)]
    restored = StatefulInfiniteDataloader(_loader(num_workers, persistent))
    for _ in range(2):
        next(restored)
    state = restored.state_dict()
    expected = [ _signature(restored.__next__()) for _ in range(3)]

    torch.manual_seed(777)
    resumed = StatefulInfiniteDataloader(_loader(num_workers, persistent))
    resumed.load_state_dict(state)
    actual = [_signature(resumed.__next__()) for _ in range(3)]
    assert actual == expected
    assert len(pre) == 5


def test_sampler_epoch_changes_order_but_is_reproducible():
    sampler = DeterministicBatchSampler(30, 5, seed=1, shuffle=True, drop_last=True)
    sampler.set_epoch(0)
    first = [int(i) for batch in sampler for i in batch]
    sampler.set_epoch(0)
    again = [int(i) for batch in sampler for i in batch]
    sampler.set_epoch(1)
    second = [int(i) for batch in sampler for i in batch]
    assert first == again
    assert first != second
    assert sorted(i % 30 for i in first) == list(range(30))


def test_augmentation_dataset_seeds_are_sample_and_position_specific():
    dataset = DeterministicAugmentationDataset(_RandomAugDataset(8), seed=4)
    a = dataset[0]
    b = dataset[0]
    c = dataset[8]  # epoch 1, position 0
    assert a == b
    assert a["index"] == 0
    assert a["noise"] == pytest.approx(b["noise"])
    assert a["noise"] != pytest.approx(c["noise"])
    # Global RNG must not be polluted by the wrapper.
    np.random.seed(42)
    before = np.random.get_state()[1].copy()
    dataset[0]
    after = np.random.get_state()[1]
    assert np.array_equal(before, after)
