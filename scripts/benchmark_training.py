"""Benchmark AlphaMon training throughput and win-rate robustness."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

AVERAGE_TP_RE = re.compile(r"Average throughput:\s+([0-9]+(?:\.[0-9]+)?)\s+ep/s")
FINAL_WIN_RE = re.compile(r"Training ended\. Overall win rate:\s+([0-9]+(?:\.[0-9]+)?)%")


@dataclass(slots=True)
class BenchmarkRunResult:
    num_envs: int
    train_every: int
    hidden_dim: int
    warmup_steps: int
    episodes: int
    seed: int
    throughput_eps: float | None
    win_rate: float | None
    wall_seconds: float
    return_code: int
    output_log: str


@dataclass(slots=True)
class BenchmarkAggregate:
    num_envs: int
    train_every: int
    hidden_dim: int
    warmup_steps: int
    episodes: int
    seeds: list[int]
    successful_runs: int
    throughput_mean: float | None
    throughput_std: float | None
    win_rate_mean: float | None
    win_rate_std: float | None


def _parse_int_list(raw: str) -> list[int]:
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    if not values:
        raise ValueError("Expected at least one integer value.")
    return values


def _write_log(path: Path, output: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark AlphaMon training stability")
    parser.add_argument(
        "--python",
        type=str,
        default=".venv/Scripts/python.exe",
        help="Python executable used to run training.",
    )
    parser.add_argument(
        "--num-envs",
        type=str,
        default="4,8,12",
        help="Comma-separated list of num-envs values.",
    )
    parser.add_argument(
        "--train-every",
        type=str,
        default="2,4,8",
        help="Comma-separated list of train-every values.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated list of seeds for each benchmark configuration.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension used for all runs.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=250,
        help="Warmup steps used for all runs.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=250,
        help="Episodes per benchmark run.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="artifacts_benchmark",
        help="Artifact directory passed to each train run.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/benchmark",
        help="Directory where benchmark summary/logs are written.",
    )
    return parser.parse_args()


def _aggregate_results(results: list[BenchmarkRunResult]) -> list[BenchmarkAggregate]:
    groups: dict[tuple[int, int, int, int, int], list[BenchmarkRunResult]] = {}
    for result in results:
        key = (
            result.num_envs,
            result.train_every,
            result.hidden_dim,
            result.warmup_steps,
            result.episodes,
        )
        groups.setdefault(key, []).append(result)

    aggregates: list[BenchmarkAggregate] = []
    for key, rows in groups.items():
        num_envs, train_every, hidden_dim, warmup_steps, episodes = key
        successful = [
            row
            for row in rows
            if row.return_code == 0 and row.throughput_eps is not None and row.win_rate is not None
        ]

        throughputs = [float(row.throughput_eps) for row in successful if row.throughput_eps is not None]
        win_rates = [float(row.win_rate) for row in successful if row.win_rate is not None]

        aggregate = BenchmarkAggregate(
            num_envs=num_envs,
            train_every=train_every,
            hidden_dim=hidden_dim,
            warmup_steps=warmup_steps,
            episodes=episodes,
            seeds=[int(row.seed) for row in rows],
            successful_runs=len(successful),
            throughput_mean=float(np.mean(throughputs)) if throughputs else None,
            throughput_std=float(np.std(throughputs)) if throughputs else None,
            win_rate_mean=float(np.mean(win_rates)) if win_rates else None,
            win_rate_std=float(np.std(win_rates)) if win_rates else None,
        )
        aggregates.append(aggregate)

    return sorted(
        aggregates,
        key=lambda agg: (
            -1.0 * (agg.win_rate_mean if agg.win_rate_mean is not None else -1.0),
            agg.win_rate_std if agg.win_rate_std is not None else float("inf"),
            -1.0 * (agg.throughput_mean if agg.throughput_mean is not None else -1.0),
        ),
    )


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    python_exe = (project_root / args.python).resolve()

    if not python_exe.exists():
        print(f"Python executable not found: {python_exe}")
        return 2

    num_env_values = _parse_int_list(args.num_envs)
    train_every_values = _parse_int_list(args.train_every)
    seeds = _parse_int_list(args.seeds)

    output_root = (project_root / args.output_dir).resolve()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{run_id}"
    logs_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    total_runs = len(num_env_values) * len(train_every_values) * len(seeds)
    print(f"[benchmark] Output directory: {run_dir}", flush=True)
    print(
        f"[benchmark] Fixed protocol: envs={num_env_values}, train_every={train_every_values}, "
        f"seeds={seeds}, episodes={args.episodes}",
        flush=True,
    )
    print(f"[benchmark] Total runs: {total_runs}", flush=True)

    results: list[BenchmarkRunResult] = []
    run_idx = 0

    for envs in num_env_values:
        for train_every in train_every_values:
            for seed in seeds:
                run_idx += 1
                cmd = [
                    str(python_exe),
                    "-m",
                    "alphamon.train",
                    "--episodes",
                    str(args.episodes),
                    "--num-envs",
                    str(envs),
                    "--train-every",
                    str(train_every),
                    "--hidden-dim",
                    str(args.hidden_dim),
                    "--warmup-steps",
                    str(args.warmup_steps),
                    "--checkpoint-every",
                    "0",
                    "--disable-promotion-eval",
                    "--seed",
                    str(seed),
                    "--artifacts-dir",
                    args.artifacts_dir,
                ]

                print(
                    f"[benchmark] ({run_idx}/{total_runs}) envs={envs:>2} "
                    f"train_every={train_every:>2} seed={seed:>4}",
                    flush=True,
                )

                started = time.perf_counter()
                completed = subprocess.run(
                    cmd,
                    cwd=project_root,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                wall_seconds = time.perf_counter() - started

                output = completed.stdout + ("\n" + completed.stderr if completed.stderr else "")
                log_name = f"run_env{envs}_te{train_every}_seed{seed}_h{args.hidden_dim}.log"
                _write_log(logs_dir / log_name, output)

                tp_match = AVERAGE_TP_RE.search(output)
                win_match = FINAL_WIN_RE.search(output)
                throughput_eps = float(tp_match.group(1)) if tp_match else None
                win_rate = float(win_match.group(1)) if win_match else None

                result = BenchmarkRunResult(
                    num_envs=envs,
                    train_every=train_every,
                    hidden_dim=args.hidden_dim,
                    warmup_steps=args.warmup_steps,
                    episodes=args.episodes,
                    seed=seed,
                    throughput_eps=throughput_eps,
                    win_rate=win_rate,
                    wall_seconds=wall_seconds,
                    return_code=completed.returncode,
                    output_log=log_name,
                )
                results.append(result)

                tp_text = f"{throughput_eps:.2f} ep/s" if throughput_eps is not None else "n/a"
                wr_text = f"{win_rate:.1f}%" if win_rate is not None else "n/a"
                print(
                    f"[benchmark] -> return={completed.returncode} tp={tp_text} "
                    f"win={wr_text} wall={wall_seconds:.1f}s",
                    flush=True,
                )

    aggregates = _aggregate_results(results)

    summary_path = run_dir / "summary.json"
    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "num_envs": num_env_values,
            "train_every": train_every_values,
            "seeds": seeds,
            "episodes": int(args.episodes),
            "hidden_dim": int(args.hidden_dim),
            "warmup_steps": int(args.warmup_steps),
        },
        "runs": [asdict(result) for result in results],
        "aggregates": [asdict(aggregate) for aggregate in aggregates],
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    if aggregates and aggregates[0].win_rate_mean is not None:
        best = aggregates[0]
        print(
            "\n[benchmark] Best aggregate "
            f"envs={best.num_envs}, train_every={best.train_every}: "
            f"win={best.win_rate_mean:.2f}% (+/- {best.win_rate_std:.2f}), "
            f"tp={best.throughput_mean:.2f} ep/s (+/- {best.throughput_std:.2f})",
            flush=True,
        )
    else:
        print("\n[benchmark] No successful benchmark runs.", flush=True)

    print(f"[benchmark] Summary JSON: {summary_path}", flush=True)
    print(f"[benchmark] Logs directory: {logs_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
