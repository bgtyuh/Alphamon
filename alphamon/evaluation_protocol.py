"""Checkpoint evaluation and promotion protocol for AlphaMon runs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from alphamon.agent import DQNAgent
from alphamon.config import TrainingConfig
from alphamon.env import RLPlayer
from alphamon.runtime_utils import (
    action_space_size,
    close_env_safe,
    normalize_reset_output,
    normalize_step_output,
    reset_env,
    set_seed,
    valid_actions,
    win_count,
)

try:
    from poke_env import LocalhostServerConfiguration
except ImportError:  # pragma: no cover - compatibility fallback
    from poke_env.ps_client.server_configuration import (  # type: ignore[attr-defined]
        LocalhostServerConfiguration,
    )


def _evaluate_checkpoint_once(
    checkpoint_path: Path,
    episodes: int,
    seed: int,
    config: TrainingConfig,
) -> dict[str, float | int | str]:
    """Evaluate one checkpoint on one seed."""
    set_seed(seed)

    env: RLPlayer | None = None
    try:
        env = RLPlayer(
            opponent=None,
            battle_format=config.battle_format,
            server_configuration=LocalhostServerConfiguration,
        )

        initial_state, _ = normalize_reset_output(reset_env(env, seed=seed))
        agent = DQNAgent(
            state_dim=int(initial_state.shape[0]),
            action_dim=action_space_size(env),
            config=config,
        )
        agent.load(str(checkpoint_path))
        agent.epsilon = 0.0

        wins = 0
        rewards: list[float] = []

        for episode_idx in range(episodes):
            state, _ = normalize_reset_output(reset_env(env, seed=seed + episode_idx + 1))
            done = False
            total_reward = 0.0
            wins_before = win_count(env)

            while not done:
                action = agent.select_action(
                    state,
                    greedy=True,
                    valid_actions=valid_actions(env),
                )
                step_output = env.step(np.int64(action))
                next_state, reward, terminated, truncated, _ = normalize_step_output(step_output)
                state = next_state
                total_reward += reward
                done = terminated or truncated

            wins += int(win_count(env) > wins_before)
            rewards.append(total_reward)

        win_rate = 100.0 * wins / max(episodes, 1)
        avg_reward = float(np.mean(rewards)) if rewards else 0.0
        return {
            "seed": int(seed),
            "episodes": int(episodes),
            "win_rate": float(win_rate),
            "avg_reward": float(avg_reward),
            "checkpoint": str(checkpoint_path),
        }
    finally:
        if env is not None:
            close_env_safe(env)


def _aggregate_results(rows: list[dict[str, float | int | str]]) -> dict[str, Any]:
    """Aggregate per-seed results for one checkpoint."""
    win_rates = [float(row["win_rate"]) for row in rows]
    avg_rewards = [float(row["avg_reward"]) for row in rows]

    return {
        "runs": rows,
        "num_seeds": len(rows),
        "win_rate_mean": float(np.mean(win_rates)) if win_rates else 0.0,
        "win_rate_std": float(np.std(win_rates)) if win_rates else 0.0,
        "avg_reward_mean": float(np.mean(avg_rewards)) if avg_rewards else 0.0,
        "avg_reward_std": float(np.std(avg_rewards)) if avg_rewards else 0.0,
    }


def _select_promoted_checkpoint(
    best_metrics: dict[str, Any] | None,
    final_metrics: dict[str, Any] | None,
    *,
    max_win_rate_std: float,
    min_win_rate_delta: float,
) -> dict[str, Any]:
    """Apply the promotion rule: promote best only if stable and sufficiently better."""
    if best_metrics is None and final_metrics is None:
        return {
            "promoted_label": None,
            "promoted_checkpoint": None,
            "reason": "no_checkpoint_available",
        }

    if best_metrics is None:
        return {
            "promoted_label": "final",
            "promoted_checkpoint": final_metrics["checkpoint_path"],
            "reason": "best_checkpoint_missing",
        }

    if final_metrics is None:
        best_stable = float(best_metrics["win_rate_std"]) <= max_win_rate_std
        reason = "best_only_stable" if best_stable else "best_only_unstable"
        return {
            "promoted_label": "best",
            "promoted_checkpoint": best_metrics["checkpoint_path"],
            "reason": reason,
        }

    best_mean = float(best_metrics["win_rate_mean"])
    final_mean = float(final_metrics["win_rate_mean"])
    best_std = float(best_metrics["win_rate_std"])
    best_stable = best_std <= max_win_rate_std

    if best_stable and best_mean >= final_mean + min_win_rate_delta:
        return {
            "promoted_label": "best",
            "promoted_checkpoint": best_metrics["checkpoint_path"],
            "reason": "best_stable_and_better",
        }

    if not best_stable:
        return {
            "promoted_label": "final",
            "promoted_checkpoint": final_metrics["checkpoint_path"],
            "reason": "best_unstable_fallback_to_final",
        }

    return {
        "promoted_label": "final",
        "promoted_checkpoint": final_metrics["checkpoint_path"],
        "reason": "best_not_better_than_final",
    }


def evaluate_run_checkpoints(
    *,
    run_dir: Path,
    config: TrainingConfig,
    episodes: int | None = None,
    seeds: tuple[int, ...] | None = None,
    max_win_rate_std: float | None = None,
    min_win_rate_delta: float | None = None,
) -> dict[str, Any]:
    """Evaluate best/final checkpoints of a run and produce a promotion report."""
    run_dir = run_dir.resolve()
    checkpoints_dir = run_dir / "checkpoints"

    episodes = max(int(episodes or config.promotion_eval_episodes), 1)
    seeds = tuple(int(seed) for seed in (seeds or config.promotion_eval_seeds))
    if not seeds:
        raise ValueError("At least one evaluation seed is required.")

    max_win_rate_std = float(
        max_win_rate_std
        if max_win_rate_std is not None
        else config.promotion_max_win_rate_std
    )
    min_win_rate_delta = float(
        min_win_rate_delta
        if min_win_rate_delta is not None
        else config.promotion_min_win_rate_delta
    )

    candidates = {
        "best": checkpoints_dir / "best_policy.pt",
        "final": checkpoints_dir / "final_policy.pt",
    }

    checkpoints: dict[str, dict[str, Any]] = {}

    for label, checkpoint_path in candidates.items():
        if not checkpoint_path.exists():
            continue

        per_seed_rows: list[dict[str, float | int | str]] = []
        for seed in seeds:
            row = _evaluate_checkpoint_once(
                checkpoint_path=checkpoint_path,
                episodes=episodes,
                seed=int(seed),
                config=config,
            )
            per_seed_rows.append(row)

        aggregate = _aggregate_results(per_seed_rows)
        aggregate["checkpoint_path"] = str(checkpoint_path)
        checkpoints[label] = aggregate

    best_metrics = checkpoints.get("best")
    final_metrics = checkpoints.get("final")
    promotion = _select_promoted_checkpoint(
        best_metrics,
        final_metrics,
        max_win_rate_std=max_win_rate_std,
        min_win_rate_delta=min_win_rate_delta,
    )

    report = {
        "run_dir": str(run_dir),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "battle_format": config.battle_format,
        "episodes_per_seed": episodes,
        "seeds": list(seeds),
        "promotion_rule": {
            "best_must_be_stable": True,
            "max_win_rate_std": max_win_rate_std,
            "min_win_rate_delta": min_win_rate_delta,
        },
        "checkpoints": checkpoints,
        "promotion": promotion,
    }

    report_path = run_dir / "evaluation_report.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

