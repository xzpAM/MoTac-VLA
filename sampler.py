"""A global stream of shuffled epochs, addressed by optimizer step."""
from functools import lru_cache

import torch

from settings import GLOBAL, SAMPLE_SEED, WORLD


@lru_cache(maxsize=2)
def _permutation(size, epoch):
    generator = torch.Generator(device="cpu").manual_seed(SAMPLE_SEED + epoch)
    return torch.randperm(size, generator=generator, device="cpu")


def batch_indices(step0, size):
    """Return [rank, example] indices, retaining the tail of every epoch."""
    if not isinstance(step0, int) or step0 < 0 or size < GLOBAL or GLOBAL % WORLD:
        raise ValueError("invalid update index, dataset length or batch configuration")
    epoch, start = divmod(step0 * GLOBAL, size)
    ids = _permutation(size, epoch)[start:start + GLOBAL]
    if len(ids) < GLOBAL:
        ids = torch.cat((ids, _permutation(size, epoch + 1)[:GLOBAL - len(ids)]))
    return ids.reshape(WORLD, GLOBAL // WORLD)
