"""Inputs for Figures 2 and 3, indexed by the number of previous pulls."""
from pathlib import Path
from functools import lru_cache
import random

import numpy as np

INPUTS = Path(__file__).resolve().parents[1] / "inputs"
SYNTHETIC = ("ltf", "concave")
HORIZONS = {
    "ltf": (20000, 40000, 60000, 80000, 100000),
    "concave": (20000, 40000, 60000, 80000, 100000),
    "imdb": tuple(range(5000, 50001, 5000)),
    "xsum": tuple(range(100, 1001, 100)),
}


@lru_cache(maxsize=1)
def reward_table(task, instance, horizon):
    """One-based instance IDs. The same curves are shared across all horizons."""
    if task in SYNTHETIC:
        if task == "ltf":
            from .instances.ltf import lambdas
        else:
            from .instances.concave import lambdas
        return np.stack(
            [
                np.fromiter((fn(n) for n in range(horizon)), dtype=float, count=horizon)
                for fn in lambdas[instance]
            ]
        )
    with np.load(INPUTS / (task + ".npz"), allow_pickle=False) as data:
        return data["means"][:, :horizon]


def imdb_streams(seed):
    # Only the first 5K evaluation used the initial classifier shuffle.
    with np.load(INPUTS / "imdb.npz", allow_pickle=False) as data:
        return tuple(
            np.unpackbits(data[f"{key}_{seed}"], axis=1) for key in ("first", "later")
        )


def observation_noise(seed, horizon, sd):
    # Same per-round Gaussian values for every policy and horizon in a trial.
    generator = random.Random(seed)
    return np.fromiter(
        (generator.gauss(0, sd) for _ in range(horizon)), dtype=float, count=horizon
    )
