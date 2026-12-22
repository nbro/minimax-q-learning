"""Seeding the random number generator, to reproduce runs, evaluations and games."""

from __future__ import annotations

import secrets

import numpy as np


def set_seed(seed: int | None = None) -> int:
    """Seed np.random with seed (by default, a random one).

    np.random is the source of all randomness (actions, exploration, the order
    of the moves and the start states).

    Args:
        seed: The seed; None to draw a random one.

    Returns:
        The seed, so that it can be saved or shown to reproduce the run.
    """
    if seed is None:
        seed = secrets.randbelow(2**32)
    np.random.seed(seed)
    return seed
