"""Isolate auxiliary inference from the training process's random streams."""
from contextlib import contextmanager
import random

import numpy as np
import torch


def seed_local_rng(seed, device):
    """Seed CPU and this rank's CUDA generator, without reseeding other GPUs."""
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.init()
        index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.default_generators[index].manual_seed(seed)


@contextmanager
def isolated_training_rng(device):
    """Restore Python, NumPy, CPU and local CUDA RNG, including on exceptions."""
    device = torch.device(device)
    devices = ([torch.cuda.current_device() if device.index is None else device.index]
               if device.type == 'cuda' else [])
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
