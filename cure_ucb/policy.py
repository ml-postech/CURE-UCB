"""CURE-UCB with two adjacent observation windows (Algorithm 1, Eq. 6)."""
import math
import numpy as np


def index(
    prefix,
    weighted,
    n,
    t,
    horizon,
    window,
    sigma,
    exact,
    estimate_length=0,
    bonus_length=0,
):
    """Score an arm using only its first n observations. Rounds start at 1.

    Zero lookahead means use the remaining horizon. Positive overrides implement
    the fixed-lookahead ablation separately for the estimate and the bonus.
    """
    h = max(n // window, 1)
    recent = prefix[n] - prefix[n - h]
    previous = prefix[n - h] - prefix[n - 2 * h]
    # Signed observation-age correction: sum (n-l)(X_l-X_{l-h}) / h^2.
    correction = (
        n * recent
        - (weighted[n] - weighted[n - h])
        - (n - h) * previous
        + (weighted[n - h] - weighted[n - 2 * h])
    ) / h**2
    current = recent / h + correction
    growth = (recent - previous) / h**2
    remaining = horizon - t + 1
    length = estimate_length or remaining
    bonus_distance = (bonus_length or remaining) - 1 + 2 * h
    if exact:
        forecast = current + growth * (length + 1) / 2
        h_weight, log_weight = 8, 3
    else:
        # Average min(1, current + k * max(growth, 0)) for k=1,...,length
        # in constant time, splitting the arithmetic series at saturation.
        growth = max(0.0, growth)
        if current + growth >= 1.0:
            total = float(length)
        elif growth > 0 and (1.0 - current) / growth <= length:
            first_flat = math.ceil((1.0 - current) / growth)
            k = first_flat - 1
            total = k * current + growth * (k * (k + 1) / 2.0) + (length - k)
        else:
            total = length * current + growth * (length * (length + 1) / 2.0)
        forecast = total / length
        h_weight, log_weight = 1, 1
    bonus = sigma * math.sqrt(
        2
        * (3 * bonus_distance**2 + h_weight * h**2)
        * (log_weight * math.log(t))
        / (4.0 * float(h) ** 3)
    )
    return forecast + bonus


def simulate(
    observations,
    noise,
    horizon,
    window,
    sigma,
    exact=False,
    estimate_length=0,
    bonus_length=0,
):
    """Return zero-based pull history. window is the integer reciprocal of epsilon."""
    if window < 2 or sigma < 0 or estimate_length < 0 or bonus_length < 0:
        raise ValueError("Invalid window, bonus scale or lookahead")
    if horizon < 1 or horizon > observations.shape[1] or horizon > len(noise):
        raise ValueError("Insufficient observations for the requested horizon")
    arms = len(observations)
    counts = np.zeros(arms, dtype=np.int64)
    prefix = np.zeros((arms, horizon + 1))
    weighted = np.zeros_like(prefix)
    history = np.empty(horizon, dtype=np.int16)
    for j in range(horizon):
        if j < 2 * window * arms:
            arm = j % arms
        else:
            best = -np.inf
            arm = 0
            for i in range(arms):
                score = index(
                    prefix[i],
                    weighted[i],
                    counts[i],
                    j + 1,
                    horizon,
                    window,
                    sigma,
                    exact,
                    estimate_length,
                    bonus_length,
                )
                if score > best:  # deterministic smallest-index tie break
                    arm, best = i, score
        n = counts[arm]
        value = observations[arm, n] + noise[j]
        prefix[arm, n + 1] = prefix[arm, n] + value
        weighted[arm, n + 1] = weighted[arm, n] + (n + 1) * value
        counts[arm] += 1
        history[j] = arm
    return history


def accelerated():
    """Optional compilation for large sweeps. The default path only needs NumPy."""
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(index)
    return njit(cache=True)(simulate)
