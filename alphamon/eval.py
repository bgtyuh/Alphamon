"""Evaluation entrypoint for AlphaMon checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import trange

from alphamon.agent import DQNAgent
from alphamon.config import TrainingConfig
from alphamon.env import RLPlayer
from alphamon.evaluation_protocol import evaluate_run_checkpoints
from alphamon.runtime_utils import (
    action_space_size,
    close_env_safe,
    normalize_reset_output,
    normalize_step_output,
    parse_int_csv,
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


def _find_latest_run_dir(project_root: Path, artifacts_dir: str) -> Path | None:
    artifacts_path = (project_root / artifacts_dir).resolve()
    if not artifacts_path.exists():
        return None

    runs = [path for path in artifacts_path.glob("run_*") if path.is_dir()]
    if not runs:
        return None

    return max(runs, key=lambda path: path.stat().st_mtime)


def _find_latest_checkpoint(project_root: Path, artifacts_dir: str) -> Path | None:
    artifacts_path = (project_root / artifacts_dir).resolve()
    if not artifacts_path.exists():
        return None

    candidates = list(artifacts_path.glob("run_*/checkpoints/final_policy.pt"))
    if not candidates:
        candidates = list(artifacts_path.glob("run_*/checkpoints/best_policy.pt"))
    if not candidates:
        return None

    return max(candidates, key=lambda p: p.stat().st_mtime)


def evaluate_single_checkpoint(
    checkpoint_path: Path,
    episodes: int,
    config: TrainingConfig,
    seed: int,
) -> None:
    """Evaluate one checkpoint in greedy mode."""
    set_seed(seed)

    env: RLPlayer | None = None
    try:
        print("Initializing evaluation environment...", flush=True)
        env = RLPlayer(
            opponent=None,
            battle_format=config.battle_format,
            server_configuration=LocalhostServerConfiguration,
        )

        print("Waiting for first battle to start...", flush=True)
        initial_state, _ = normalize_reset_output(reset_env(env, seed=seed))
        action_dim = action_space_size(env)

        agent = DQNAgent(
            state_dim=int(initial_state.shape[0]),
            action_dim=action_dim,
            config=config,
        )
        agent.load(str(checkpoint_path))
        agent.epsilon = 0.0

        wins = 0
        rewards: list[float] = []

        progress = trange(1, episodes + 1, desc="Evaluation", unit="battle")
        for episode_idx in progress:
            state, _ = normalize_reset_output(reset_env(env, seed=seed + episode_idx))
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
                done = terminated or truncated
                state = next_state
                total_reward += reward

            won = int(win_count(env) > wins_before)
            wins += won
            rewards.append(total_reward)

            current_win_rate = 100.0 * wins / max(len(rewards), 1)
            progress.set_postfix(win_rate=f"{current_win_rate:4.1f}%")

        win_rate = 100.0 * wins / max(episodes, 1)
        avg_reward = float(np.mean(rewards)) if rewards else 0.0

        print("Evaluation completed.")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"Battles: {episodes}")
        print(f"Win rate: {win_rate:.2f}%")
        print(f"Average reward: {avg_reward:.3f}")

    finally:
        if env is not None:
            close_env_safe(env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained AlphaMon checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint file (.pt). If omitted, latest checkpoint is used.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation battles.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Artifacts directory used to find latest checkpoints/runs.",
    )
    parser.add_argument(
        "--battle-format",
        type=str,
        default=None,
        help="Showdown battle format used during evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed used for single-checkpoint evaluation.",
    )
    parser.add_argument(
        "--protocol",
        action="store_true",
        help="Evaluate both best/final checkpoints with the promotion protocol.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Run directory containing checkpoints for protocol evaluation.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds for protocol mode.",
    )
    parser.add_argument(
        "--promotion-max-win-rate-std",
        type=float,
        default=None,
        help="Protocol: max std threshold for best checkpoint stability.",
    )
    parser.add_argument(
        "--promotion-min-win-rate-delta",
        type=float,
        default=None,
        help="Protocol: minimum mean win-rate delta to promote best over final.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig()

    if args.artifacts_dir is not None:
        config.artifacts_dir = str(args.artifacts_dir)
    if args.battle_format is not None:
        config.battle_format = str(args.battle_format)

    project_root = Path(__file__).resolve().parents[1]

    if args.protocol:
        if args.run_dir is None:
            run_dir = _find_latest_run_dir(project_root, config.artifacts_dir)
            if run_dir is None:
                raise FileNotFoundError("No run directory found. Train first or pass --run-dir.")
        else:
            run_dir = Path(args.run_dir).resolve()
            if not run_dir.exists():
                raise FileNotFoundError(f"Run directory not found: {run_dir}")

        protocol_seeds = parse_int_csv(args.seeds) if args.seeds is not None else None
        report = evaluate_run_checkpoints(
            run_dir=run_dir,
            config=config,
            episodes=max(int(args.episodes), 1),
            seeds=protocol_seeds,
            max_win_rate_std=args.promotion_max_win_rate_std,
            min_win_rate_delta=args.promotion_min_win_rate_delta,
        )

        promotion = report.get("promotion", {})
        print("Protocol evaluation completed.")
        print(f"Run directory: {run_dir}")
        print(f"Promotion report: {report['report_path']}")
        print(f"Promoted checkpoint: {promotion.get('promoted_checkpoint')}")
        print(f"Promotion reason: {promotion.get('reason')}")
        return

    if args.checkpoint is None:
        checkpoint = _find_latest_checkpoint(project_root, config.artifacts_dir)
        if checkpoint is None:
            raise FileNotFoundError(
                "No checkpoint found. Train first or pass --checkpoint explicitly."
            )
    else:
        checkpoint = Path(args.checkpoint).resolve()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    seed = int(args.seed) if args.seed is not None else int(config.seed)
    evaluate_single_checkpoint(
        checkpoint_path=checkpoint,
        episodes=max(int(args.episodes), 1),
        config=config,
        seed=seed,
    )


if __name__ == "__main__":
    main()
