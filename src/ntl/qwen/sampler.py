"""Batches = whole prompt groups.

In train every prompt was answered by (almost) all 18 models. The centered head subtracts the mean feature
of a prompt group, which removes the topic and leaves "how this model differs from its siblings on the same
question". That only works if a batch contains complete groups, so batches are built per prompt.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterator, Sequence

import numpy as np


class PromptGroupBatchSampler:
    """Yields lists of row indices, one prompt group per batch, in a seeded random order per epoch.

    Usable directly as `batch_sampler=` for a torch DataLoader. Call `set_epoch(e)` to reshuffle.
    """

    def __init__(self, prompt_ids: Sequence, seed: int = 42, shuffle: bool = True):
        groups: dict = defaultdict(list)
        for i, p in enumerate(prompt_ids):
            groups[p].append(i)
        self.groups = [np.asarray(v) for _, v in sorted(groups.items(), key=lambda kv: str(kv[0]))]
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.groups)) if self.shuffle else np.arange(len(self.groups))
        for g in order:
            idx = self.groups[g]
            yield (rng.permutation(idx) if self.shuffle else idx).tolist()
