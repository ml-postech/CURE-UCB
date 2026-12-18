"""Aggregate terminal regret and paired (instance, seed) win rates."""
from collections import defaultdict
import csv

import numpy as np

FIELDS = ("instance", "seed", "horizon", "algorithm", "best_arm", "regret")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def summarize(rows, synthetic):
    # Synthetic error bars use instance means. Application trials share one
    # environment, so uncertainty is measured across observation seeds.
    groups = defaultdict(list)
    trials = defaultdict(dict)
    for instance, seed, horizon, name, _, regret in rows:
        unit = instance if synthetic else seed
        groups[horizon, name, unit].append(regret)
        trials[horizon, name][instance, seed] = regret
    scores = defaultdict(dict)
    for (horizon, name, unit), values in groups.items():
        scores[horizon, name][unit] = np.mean(values)
    summary, pairs = [], []
    for (horizon, name), units in sorted(scores.items()):
        values = list(units.values())
        count = len(values)
        ci = (
            1.96 * np.std(values, ddof=int(synthetic)) / np.sqrt(count)
            if count > 1
            else None
        )
        summary.append((horizon, name, count, np.mean(values), ci))
        runs = trials[horizon, name]
        for (other_horizon, other), rivals in sorted(trials.items()):
            if horizon == other_horizon and name != other:
                wins = sum(runs[u] < rivals[u] for u in runs)
                ties = sum(runs[u] == rivals[u] for u in runs)
                pairs.append(
                    (
                        horizon,
                        name,
                        other,
                        len(runs),
                        wins / len(runs),
                        ties / len(runs),
                    )
                )
    return summary, pairs


def plot(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for label in sorted({row[1] for row in summary}):
        points = [row for row in summary if row[1] == label]
        x, _, _, y, error = zip(*points)
        ax.errorbar(
            x,
            y,
            yerr=None if None in error else error,
            label=label,
            marker="*" if label.startswith("CURE") else "o",
            capsize=3,
        )
    ax.set(xlabel="Time horizon", ylabel="Mean cumulative regret")
    ax.legend(fontsize="small", ncol=2)
    ax.grid(alpha=0.2)
    fig.savefig(output, dpi=160)
    plt.close(fig)
