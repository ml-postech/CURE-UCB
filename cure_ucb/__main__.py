"""Run a small paired comparison or a full benchmark sweep."""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path

from .baselines import POLICIES
from .benchmarks import HORIZONS, INPUTS, SYNTHETIC
from .experiment import trial
from .report import FIELDS, plot, summarize, write_csv


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=HORIZONS, default="ltf")
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Use the main experiment grid and all policies unless overridden",
    )
    parser.add_argument(
        "--horizons", nargs="+", type=int, help="Independent evaluation budgets"
    )
    parser.add_argument(
        "--instances", type=int, help="Number of synthetic instances, starting from 1"
    )
    parser.add_argument(
        "--seeds", type=int, help="Number of paired random seeds, starting from 1"
    )
    parser.add_argument("--algorithms", nargs="+", choices=["all", "cure", *POLICIES])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--fast", action="store_true", help="Compile CURE-UCB with Numba"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Save regret.png with Matplotlib"
    )
    parser.add_argument("--out", type=Path, help="New result directory")
    parser.add_argument(
        "--variant", choices=["experiment", "eq6"], default="experiment"
    )
    parser.add_argument(
        "--window", type=int, help="Reciprocal of CURE-UCB epsilon (integer >= 2)"
    )
    parser.add_argument("--sigma", type=float, help="CURE-UCB exploration scale")
    parser.add_argument(
        "--noise", type=float, help="Observation noise SD, except for IMDB"
    )
    parser.add_argument(
        "--estimate-length",
        type=int,
        default=0,
        help="Fixed forecast length, 0 for remaining horizon",
    )
    parser.add_argument(
        "--bonus-length",
        type=int,
        default=0,
        help="Fixed bonus lookahead, 0 for remaining horizon",
    )
    args = parser.parse_args(argv)
    synthetic = args.task in SYNTHETIC
    if args.horizons is None:
        args.horizons = HORIZONS[args.task] if args.paper else (500, 1000)
    args.horizons = sorted(set(args.horizons))
    if args.horizons[0] < 2 or args.horizons[-1] > max(HORIZONS[args.task]):
        parser.error(
            f"Choose horizons between 2 and {max(HORIZONS[args.task])} for {args.task}"
        )
    if args.instances is None:
        args.instances = 100 if args.paper and synthetic else 1
    if not 1 <= args.instances <= (100 if synthetic else 1):
        parser.error("Use 1 to 100 synthetic instances or 1 application instance")
    if args.seeds is None:
        args.seeds = (40 if synthetic else 50) if args.paper else 1
    if not 1 <= args.seeds < 2**32 or args.workers < 1:
        parser.error("Use positive workers and a seed count between 1 and 2^32 - 1")
    if args.task == "imdb" and (args.seeds > 50 or args.noise is not None):
        parser.error("IMDB uses 50 recorded observation streams and no added noise")
    if args.algorithms is None:
        args.algorithms = ["all"] if args.paper else ["cure", "red", "swucb"]
    if "all" in args.algorithms:
        args.algorithms = ["cure", *POLICIES]
    args.algorithms = list(dict.fromkeys(args.algorithms))
    if args.window is None:
        args.window = 4 if args.task == "xsum" else 2
    if args.sigma is None:
        args.sigma = 0.01 if args.task == "xsum" else 0.001
    if args.noise is None:
        args.noise = 0 if args.task == "imdb" else 0.001
    if args.window < 2 or min(args.estimate_length, args.bonus_length) < 0:
        parser.error("Window must be >= 2 and lookahead lengths nonnegative")
    if not all(math.isfinite(x) and x >= 0 for x in (args.noise, args.sigma)):
        parser.error("Noise and sigma must be finite and nonnegative")
    if args.out is None:
        args.out = Path("results") / (
            args.task + datetime.now().strftime("-%Y%m%d-%H%M%S-%f")
        )
    if args.out.exists():
        parser.error(f"{args.out} already exists. Select a new --out directory.")
    if args.fast:
        try:
            import numba
        except ImportError:
            parser.error("Install numba to use --fast")
    if args.plot:
        try:
            import matplotlib
        except ImportError:
            parser.error("Install matplotlib to use --plot")
    return args


def main():
    cfg = parse_args()
    if cfg.task not in SYNTHETIC and not (INPUTS / f"{cfg.task}.npz").is_file():
        raise SystemExit(
            f"Missing private benchmark input: inputs/{cfg.task}.npz. "
            "See inputs/README.md or use --task ltf or --task concave."
        )
    cfg.out.mkdir(parents=True)
    (cfg.out / "config.json").write_text(
        json.dumps(vars(cfg), indent=2, default=str) + "\n"
    )
    jobs = product([cfg], range(1, cfg.instances + 1), range(1, cfg.seeds + 1))
    total = cfg.instances * cfg.seeds
    print(f"{cfg.task} | {total} trials | {cfg.out}", flush=True)
    rows = []
    with (cfg.out / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)

        def collect(batches):
            for n, batch in enumerate(batches, 1):
                writer.writerows(batch)
                rows.extend(batch)
                if n % max(1, total // 10) == 0:
                    stream.flush()
                    if total >= 10:
                        print(f"{n}/{total} trials complete", flush=True)

        if cfg.workers == 1:
            collect(map(trial, jobs))
        else:
            with ProcessPoolExecutor(min(cfg.workers, total)) as pool:
                collect(
                    pool.map(
                        trial,
                        jobs,
                        chunksize=cfg.seeds if cfg.instances >= cfg.workers else 1,
                    )
                )

    summary, pairs = summarize(rows, cfg.task in SYNTHETIC)
    write_csv(
        cfg.out / "summary.csv",
        ["horizon", "algorithm", "units", "mean_regret", "ci95_half_width"],
        summary,
    )
    if pairs:
        write_csv(
            cfg.out / "win_rates.csv",
            [
                "horizon",
                "algorithm",
                "opponent",
                "paired_trials",
                "win_rate",
                "tie_rate",
            ],
            pairs,
        )
    for horizon, label, _, mean, ci in summary:
        interval = "" if ci is None else f" ± {ci:.4f}"
        print(f"T={horizon:6d}  {label:<18} {mean:12.4f}{interval}")
    if cfg.plot:
        plot(summary, cfg.out / "regret.png")


if __name__ == "__main__":
    main()
