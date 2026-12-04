"""Deterministic game allocation for a central TextWorld rollout scheduler."""

from __future__ import annotations

import random
from collections.abc import Sequence


class ShuffledGameQueue:
    """Allocate every game once per shuffled epoch.

    Callers share one queue and request work when they have rollout slots free.
    An epoch ends when its games have been allocated; episode completion does
    not gate the next epoch. Requests stop at the current epoch boundary, so a
    returned batch always contains distinct games, including for small pools.
    """

    def __init__(self, game_files: Sequence[str], seed: int):
        if isinstance(game_files, (str, bytes)):
            raise ValueError("game_files must be a nonempty sequence of game paths")
        games = tuple(game_files)
        if not games:
            raise ValueError("game_files must contain at least one game")
        if any(not isinstance(game, str) or not game for game in games):
            raise ValueError("game_files must contain nonempty string paths")
        if len(set(games)) != len(games):
            raise ValueError("game_files must contain unique game paths")

        self._games = games
        self._random = random.Random(seed)
        self._pending: list[str] = []
        self._cursor = 0
        self.epoch = 0
        self.dispatched = 0
        self._start_epoch()

    def _start_epoch(self) -> None:
        self._pending = list(self._games)
        self._random.shuffle(self._pending)
        self._cursor = 0
        self.epoch += 1

    def get_batch(self, batch_size: int) -> list[str]:
        """Return up to batch_size games without crossing an epoch boundary."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if self._cursor == len(self._pending):
            self._start_epoch()

        end = min(self._cursor + batch_size, len(self._pending))
        batch = self._pending[self._cursor:end]
        self._cursor = end
        self.dispatched += len(batch)
        return batch
