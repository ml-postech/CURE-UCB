import unittest
from pathlib import Path
import subprocess
import sys
import tempfile
import csv

import numpy as np

from cure_ucb.__main__ import parse_args
from cure_ucb.benchmarks import HORIZONS, INPUTS, SYNTHETIC, imdb_streams, reward_table
from cure_ucb.experiment import evaluate, trial
from cure_ucb.policy import index, simulate
from cure_ucb.report import summarize


class PolicyTests(unittest.TestCase):
    def test_index_against_direct_sums(self):
        rng = np.random.default_rng(42)
        for n in (4, 7, 20, 101):
            for window in (2, 4, 8):
                for x in (
                    rng.random(n),
                    np.linspace(0.1, 0.9, n),
                    np.linspace(0.9, 0.1, n),
                ):
                    h = max(n // window, 1)
                    t, T, sigma = n + 2, n + 50, 0.012
                    recent = x[-h:]
                    slopes = (recent - x[-2 * h : -h]) / h
                    ages = np.arange(h - 1, -1, -1)
                    p = np.r_[0.0, np.cumsum(x)]
                    q = np.r_[0.0, np.cumsum(x * np.arange(1, n + 1))]
                    for exact in (True, False):
                        if exact:
                            prediction = np.mean(
                                recent + ((T - t + 2) / 2 + ages) * slopes
                            )
                            weight, log_term = 8, np.log(t**3)
                        else:
                            current = np.mean(recent + ages * slopes)
                            future = current + np.arange(1, T - t + 2) * max(
                                0, slopes.mean()
                            )
                            prediction = np.minimum(1.0, future).mean()
                            weight, log_term = 1, np.log(t)
                        bonus = sigma * np.sqrt(
                            2
                            * (3 * (T - t + 2 * h) ** 2 + weight * h * h)
                            * log_term
                            / (4 * h**3)
                        )
                        self.assertAlmostEqual(
                            index(p, q, n, t, T, window, sigma, exact),
                            prediction + bonus,
                        )

    def test_fixed_lookahead(self):
        p = np.array([0., .1, .3, .6, 1.])
        q = np.array([0., .1, .5, 1.4, 3.])
        # With both components fixed, changing the true budget has no effect.
        for exact in (True, False):
            a = index(p, q, 4, 5, 10, 2, .01, exact, 3, 7)
            b = index(p, q, 4, 5, 40, 2, .01, exact, 3, 7)
            self.assertEqual(a, b)
            self.assertNotEqual(a, index(p, q, 4, 5, 40, 2, .01, exact))

    def test_round_robin_and_ties(self):
        history = simulate(np.zeros((3, 24)), np.zeros(24), 24, 2, 0)
        self.assertEqual(history.tolist(), [0, 1, 2] * 4 + [0] * 12)

    def test_regret_uses_own_pull_counts(self):
        means = np.array([[0.4, 0.4, 0.4, 0.4], [0, 0.4, 0.8, 1.0]])
        self.assertEqual(evaluate(means, [0, 0]), (0, 0.0))
        best, regret = evaluate(means, [1, 0, 1, 0])
        self.assertEqual(best, 1)
        self.assertAlmostEqual(regret, 1.0)

    def test_pairing_and_summary(self):
        rows = [
            (i, seed, 200, label, 0, r)
            for i in (1, 2)
            for seed, regrets in enumerate([(0, 1), (10, 1), (2, 2)], 1)
            for label, r in zip("AB", regrets)
        ]
        summary, pairs = summarize(rows, True)
        self.assertEqual(summary[0][2], 2)
        self.assertEqual(pairs[0][3:], (6, 1 / 3, 1 / 3))


class ExperimentTests(unittest.TestCase):
    def test_all_benchmarks_and_policies(self):
        for task in HORIZONS:
            with self.subTest(task=task):
                if task not in SYNTHETIC and not (INPUTS / f"{task}.npz").is_file():
                    self.skipTest(f"Private {task} input unavailable")
                cfg = parse_args(
                    ["--task", task, "--horizons", "100", "--algorithms", "all"]
                )
                rows = trial((cfg, 1, 1))
                self.assertEqual(len(rows), 10)
                self.assertTrue(all(np.isfinite(row[-1]) for row in rows))
                self.assertEqual(rows, trial((cfg, 1, 1)))

    @unittest.skipUnless((INPUTS / "xsum.npz").is_file(), "Private XSum input unavailable")
    def test_xsum_inputs(self):
        self.assertEqual(reward_table("xsum", 1, 1000).shape, (5, 1000))

    @unittest.skipUnless((INPUTS / "imdb.npz").is_file(), "Private IMDB input unavailable")
    def test_imdb_inputs(self):
        self.assertEqual(reward_table("imdb", 1, 50000).shape, (7, 50000))
        for seed in (1, 50):
            first, later = imdb_streams(seed)
            self.assertEqual(first.shape, (7, 5000))
            self.assertEqual(later.shape, (7, 50000))

    def test_paper_dimensions(self):
        for task in HORIZONS:
            cfg = parse_args(["--task", task, "--paper"])
            self.assertEqual(
                cfg.instances * cfg.seeds, 4000 if task in ("ltf", "concave") else 50
            )
            self.assertEqual(cfg.horizons, list(HORIZONS[task]))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trial"
            cmd = [
                sys.executable,
                "-m",
                "cure_ucb",
                "--out",
                str(output),
                "--horizons",
                "120",
                "--workers",
                "2",
                "--seeds",
                "2",
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            with (output / "trials.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 6)
            self.assertTrue((output / "summary.csv").exists())
            self.assertTrue((output / "win_rates.csv").exists())
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
