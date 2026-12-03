#!/usr/bin/env python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""CUDA RNG round-trip check. Run only on a Linux GPU host."""
import argparse
import sys

import torch

from src.training.distributed_state import capture_cuda_rng_state, restore_cuda_rng_state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", type=int, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("CUDA unavailable: this script requires a GPU host.", file=sys.stderr)
        return 2
    devices = args.devices or torch.cuda.device_count()
    states = capture_cuda_rng_state()
    if states is None or len(states) < devices:
        print(f"Expected {devices} CUDA RNG states, got {states}.", file=sys.stderr)
        return 1
    expected = []
    for device in range(devices):
        torch.cuda.set_device(device)
        expected.append(torch.rand(8, device=f"cuda:{device}").cpu())
    restore_cuda_rng_state(states)
    actual = []
    for device in range(devices):
        torch.cuda.set_device(device)
        actual.append(torch.rand(8, device=f"cuda:{device}").cpu())
    for device, (left, right) in enumerate(zip(actual, expected)):
        if not torch.equal(left, right):
            print(f"CUDA RNG mismatch on device {device}.", file=sys.stderr)
            return 1
    print(f"CUDA_RNG_OK devices={devices}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
