import random
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


@contextmanager
def isolated_rng(*, seed=None, devices=()):
    """Protect training RNGs from validation and CPU data processing."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed % 2**32)
                torch.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class TrainingSampler(Sampler):
    """Rebuild a shuffled epoch from a seed, independent of DataLoader prefetch."""

    def __init__(self, size, batch_size, world_size, seed, image_ratio):
        self.size = size
        self.global_batch = batch_size * world_size
        # Match Accelerate's even-batch padding before attaching modality and RNG keys.
        self.padding = -size % self.global_batch if world_size > 1 else 0
        self.seed = seed
        self.image_ratio = image_ratio
        self.epoch = 0

    def __len__(self):
        return self.size + self.padding

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist()
        rng = random.Random(f"{self.seed}:{self.epoch}")
        for position in range(len(self)):
            if position % self.global_batch == 0:
                mode = 'image' if rng.random() < self.image_ratio else 'video'
            yield order[position % self.size], mode, rng.getrandbits(63)


class TrainingDataset(Dataset):
    def __getitem__(self, key):
        if isinstance(key, int):
            return self.get_sample(key, 'video')
        index, mode, seed = key
        with isolated_rng(seed=seed):
            return self.get_sample(index, mode)

    def get_sample(self, index: int, mode: str):
        raise NotImplementedError
