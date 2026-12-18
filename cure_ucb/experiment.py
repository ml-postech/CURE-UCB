"""Paired trials and evaluation against the best fixed arm for each budget."""
from functools import lru_cache
import numpy as np

from . import policy
from .baselines import make_policy
from .benchmarks import SYNTHETIC, imdb_streams, observation_noise, reward_table

fast_simulator = lru_cache(maxsize=1)(policy.accelerated)


def baseline(key, task, observed, noise, horizon, seed):
    np.random.seed(seed)
    agent = make_policy(key, task)
    agent.set_horizon(horizon)
    agent.set_arms_number(len(observed))
    for j in range(horizon):
        arm = agent.select_arm()
        value = observed[arm, agent.number_of_pulls[arm]] + noise[j]
        agent.new_observation(arm, float(value))
    return str(agent), agent.pulled_arm_ids


def evaluate(means, history):
    """Policy regret uses mean rewards, even for binary classifier feedback."""
    totals = means[:, : len(history)].sum(axis=1)
    pulls = np.bincount(history, minlength=len(means))
    earned = sum(row[:count].sum() for row, count in zip(means, pulls))
    best = int(totals.argmax())
    return best, float(totals[best] - earned)


def trial(args):
    cfg, instance, seed = args
    task = cfg.task
    largest = max(cfg.horizons)
    # In the synthetic runs the eight prefix baselines used one long history.
    prefix_keys = (
        set(cfg.algorithms) - {"cure", "redae"} if task in SYNTHETIC else set()
    )
    if prefix_keys and cfg.paper:
        largest = 150000 if task == "concave" else 100000
    means = reward_table(task, instance, largest)
    if task == "imdb":
        first, later = imdb_streams(seed)
        noise = np.zeros(largest)
    else:
        noise = observation_noise(seed, largest, cfg.noise)
    prefixes = {
        key: baseline(key, task, means, noise, largest, seed) for key in prefix_keys
    }
    results = []
    for horizon in cfg.horizons:
        observed = means
        if task == "imdb":
            observed = first if horizon == 5000 else later
        for key in cfg.algorithms:
            if key == "cure":
                simulate = fast_simulator() if cfg.fast else policy.simulate
                history = simulate(
                    observed,
                    noise,
                    horizon,
                    cfg.window,
                    cfg.sigma,
                    cfg.variant == "eq6",
                    cfg.estimate_length,
                    cfg.bonus_length,
                )
                name = "CURE-UCB" if cfg.variant == "experiment" else "CURE-UCB (Eq. 6)"
            elif key in prefixes:
                name, path = prefixes[key]
                history = path[:horizon]
            else:
                name, history = baseline(key, task, observed, noise, horizon, seed)
            best, regret = evaluate(means, history)
            results.append((instance, seed, horizon, name, best, regret))
    return results
