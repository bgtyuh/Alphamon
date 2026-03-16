"""Main training entrypoint for AlphaMon."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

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


def _start_local_showdown_server(
    config: TrainingConfig, project_root: Path
) -> subprocess.Popen[Any] | None:
    if not config.auto_start_server:
        print(
            "Auto-start server is disabled. "
            "Start Pokemon Showdown manually with: node pokemon-showdown start --no-security"
        )
        return None

    showdown_path = config.showdown_path(project_root)
    if not showdown_path.exists():
        print(f"Could not find showdown server directory: {showdown_path}")
        print("Start the server manually or clone it under showdown_server/pokemon-showdown")
        return None

    print(f"Starting local Pokemon Showdown server in {showdown_path} ...")
    try:
        process = subprocess.Popen(
            list(config.showdown_start_command),
            cwd=showdown_path,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        print(f"Failed to launch showdown server: {exc}")
        print("Ensure Node.js is installed and available in PATH.")
        return None

    time.sleep(config.server_startup_wait_seconds)
    return process


def _stop_local_showdown_server(process: subprocess.Popen[Any] | None) -> None:
    if process is None:
        return
    if process.poll() is not None:
        return

    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def _prepare_run_dirs(config: TrainingConfig, project_root: Path) -> tuple[Path, Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = config.artifacts_path(project_root) / f"run_{timestamp}"
    checkpoints_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv_path = run_dir / "metrics.csv"
    return run_dir, checkpoints_dir, metrics_csv_path


def _build_env(config: TrainingConfig, env_idx: int) -> tuple[RLPlayer, np.ndarray]:
    env = RLPlayer(
        opponent=None,
        battle_format=config.battle_format,
        server_configuration=LocalhostServerConfiguration,
    )
    initial_state, _ = normalize_reset_output(reset_env(env, seed=config.seed + env_idx))
    return env, initial_state


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _drop_env(
    *,
    env_idx: int,
    envs: list[RLPlayer | None],
    states: list[np.ndarray | None],
    active_env_indices: set[int],
) -> None:
    env = envs[env_idx]
    states[env_idx] = None
    active_env_indices.discard(env_idx)
    if env is not None:
        close_env_safe(env)
    envs[env_idx] = None


def train(config: TrainingConfig) -> None:
    """Train a DQN agent against random opponents."""
    set_seed(config.seed)

    project_root = Path(__file__).resolve().parents[1]
    run_dir, checkpoints_dir, metrics_csv_path = _prepare_run_dirs(config, project_root)
    print(f"Run artifacts directory: {run_dir}")

    num_envs = max(int(config.num_envs), 1)
    required_active_envs = min(max(int(config.min_active_envs), 1), num_envs)

    config_effective_path = run_dir / "config_effective.json"
    run_summary_path = run_dir / "run_summary.json"

    config_effective = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(project_root),
        "run_dir": str(run_dir),
        "resolved_artifacts_dir": str(config.artifacts_path(project_root)),
        "resolved_showdown_dir": str(config.showdown_path(project_root)),
        "required_active_envs": required_active_envs,
        "config": asdict(config),
    }
    _write_json(config_effective_path, config_effective)

    server_process = _start_local_showdown_server(config, project_root)

    envs: list[RLPlayer | None] = [None for _ in range(num_envs)]
    states: list[np.ndarray | None] = [None for _ in range(num_envs)]
    episode_rewards_by_env: list[float] = [0.0 for _ in range(num_envs)]
    episode_losses_by_env: list[list[float]] = [[] for _ in range(num_envs)]
    wins_before_by_env: list[int] = [0 for _ in range(num_envs)]
    step_failures_by_env: list[int] = [0 for _ in range(num_envs)]
    reset_failures_by_env: list[int] = [0 for _ in range(num_envs)]

    active_env_indices: set[int] = set()

    rewards_history: list[float] = []
    wins_history: list[int] = []
    episode_loss_history: list[float] = []

    episodes_completed = 0
    total_steps = 0
    init_failures_total = 0
    step_failures_total = 0
    reset_failures_total = 0
    dropped_envs_total = 0
    dropped_due_step_failures = 0
    dropped_due_reset_failures = 0
    best_running_win_rate = -1.0
    last_running_win_rate = 0.0

    active_env_samples: list[int] = []
    min_active_observed = num_envs

    status = "completed"
    stop_reason = "completed_target_episodes"
    runtime_error: str | None = None

    final_checkpoint_path: Path | None = None
    evaluation_report_path: Path | None = None
    promotion_label: str | None = None
    promotion_checkpoint: str | None = None
    evaluation_error: str | None = None

    train_start_time = time.perf_counter()

    try:
        print(
            f"Initializing {num_envs} environment(s), minimum active required: "
            f"{required_active_envs}...",
            flush=True,
        )

        with ThreadPoolExecutor(max_workers=num_envs) as init_pool:
            init_futures: dict[Any, int] = {}
            for env_idx in range(num_envs):
                print(f"Launching env {env_idx + 1}/{num_envs}...", flush=True)
                init_futures[init_pool.submit(_build_env, config, env_idx)] = env_idx

            print("Waiting for first environment to start...", flush=True)
            first_env: RLPlayer | None = None
            first_state: np.ndarray | None = None
            first_idx: int | None = None

            while init_futures and first_env is None:
                future = next(as_completed(init_futures))
                env_idx = init_futures.pop(future)
                try:
                    env, init_state = future.result()
                except Exception as exc:
                    init_failures_total += 1
                    print(
                        f"Warning: env {env_idx + 1}/{num_envs} failed to initialize "
                        f"({exc})."
                    )
                    if init_failures_total >= config.max_init_failures:
                        status = "stopped_early"
                        stop_reason = "max_init_failures_reached"
                        break
                    continue

                envs[env_idx] = env
                states[env_idx] = init_state
                wins_before_by_env[env_idx] = win_count(env)
                active_env_indices.add(env_idx)
                first_env = env
                first_state = init_state
                first_idx = env_idx

            if first_env is None or first_state is None or first_idx is None:
                status = "stopped_early"
                stop_reason = "init_env_unavailable"
                raise RuntimeError("No environment could be initialized. Is Showdown running?")

            print(
                f"First env ready ({first_idx + 1}/{num_envs}). "
                "Starting training while remaining envs initialize.",
                flush=True,
            )

            action_dim = action_space_size(first_env)
            state_dim = int(first_state.shape[0])

            agent = DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                config=config,
            )

            with metrics_csv_path.open("w", newline="", encoding="ascii") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "episode",
                        "episode_reward",
                        "won",
                        "epsilon",
                        "episode_avg_loss",
                        "running_win_rate",
                        "overall_win_rate",
                        "total_steps",
                        "elapsed_seconds",
                        "throughput_eps",
                        "throughput_steps",
                        "active_envs",
                        "step_failures_total",
                        "reset_failures_total",
                        "env_failure_rate",
                    ],
                )
                writer.writeheader()

                progress_bar = trange(config.num_episodes, desc="Training", unit="episode")
                with ThreadPoolExecutor(max_workers=num_envs) as step_pool:
                    while episodes_completed < config.num_episodes:
                        newly_ready_count = 0
                        for future, env_idx in list(init_futures.items()):
                            if not future.done():
                                continue

                            init_futures.pop(future)
                            try:
                                env, init_state = future.result()
                            except Exception as exc:
                                init_failures_total += 1
                                print(
                                    f"Warning: env {env_idx + 1}/{num_envs} failed to initialize "
                                    f"({exc})."
                                )
                                continue

                            envs[env_idx] = env
                            states[env_idx] = init_state
                            wins_before_by_env[env_idx] = win_count(env)
                            active_env_indices.add(env_idx)
                            newly_ready_count += 1

                        if newly_ready_count > 0:
                            print(
                                f"{newly_ready_count} additional environment(s) ready "
                                f"({len(active_env_indices)}/{num_envs} active).",
                                flush=True,
                            )

                        active_count = len(active_env_indices)
                        active_env_samples.append(active_count)
                        min_active_observed = min(min_active_observed, active_count)

                        if active_count < required_active_envs and not init_futures:
                            status = "stopped_early"
                            stop_reason = (
                                "insufficient_active_envs_"
                                f"{active_count}_lt_{required_active_envs}"
                            )
                            print(
                                "Stopping early: active environments below threshold "
                                f"({active_count} < {required_active_envs})."
                            )
                            break

                        if not active_env_indices:
                            if not init_futures:
                                status = "stopped_early"
                                stop_reason = "no_active_envs_remaining"
                                print("No active environments remaining; stopping training early.")
                                break

                            next_future = next(as_completed(init_futures))
                            env_idx = init_futures.pop(next_future)
                            try:
                                env, init_state = next_future.result()
                            except Exception as exc:
                                init_failures_total += 1
                                print(
                                    f"Warning: env {env_idx + 1}/{num_envs} failed to initialize "
                                    f"({exc})."
                                )
                                continue

                            envs[env_idx] = env
                            states[env_idx] = init_state
                            wins_before_by_env[env_idx] = win_count(env)
                            active_env_indices.add(env_idx)
                            print(
                                f"Recovered with env {env_idx + 1}/{num_envs} ready "
                                f"({len(active_env_indices)}/{num_envs} active).",
                                flush=True,
                            )

                        for env_idx in list(active_env_indices):
                            env = envs[env_idx]
                            if env is None:
                                active_env_indices.discard(env_idx)
                                continue

                            if states[env_idx] is not None:
                                continue

                            try:
                                recovered_state, _ = normalize_reset_output(reset_env(env))
                            except Exception as exc:
                                reset_failures_total += 1
                                reset_failures_by_env[env_idx] += 1
                                print(
                                    f"Warning: env {env_idx + 1}/{num_envs} recovery reset failed "
                                    f"({exc}) [streak={reset_failures_by_env[env_idx]}]."
                                )
                                if (
                                    reset_failures_by_env[env_idx]
                                    >= config.max_reset_failures_per_env
                                ):
                                    dropped_envs_total += 1
                                    dropped_due_reset_failures += 1
                                    print(
                                        f"Dropping env {env_idx + 1}/{num_envs}: "
                                        "too many reset failures."
                                    )
                                    _drop_env(
                                        env_idx=env_idx,
                                        envs=envs,
                                        states=states,
                                        active_env_indices=active_env_indices,
                                    )
                                continue

                            states[env_idx] = recovered_state
                            episode_rewards_by_env[env_idx] = 0.0
                            episode_losses_by_env[env_idx] = []
                            wins_before_by_env[env_idx] = win_count(env)
                            step_failures_by_env[env_idx] = 0
                            reset_failures_by_env[env_idx] = 0

                        pending_steps: dict[Any, tuple[int, int]] = {}
                        for env_idx in list(active_env_indices):
                            env = envs[env_idx]
                            state = states[env_idx]
                            if env is None or state is None:
                                continue

                            action = agent.select_action(
                                state,
                                valid_actions=valid_actions(env),
                            )
                            action_int = int(action)
                            future = step_pool.submit(env.step, np.int64(action_int))
                            pending_steps[future] = (env_idx, action_int)

                        if not pending_steps:
                            time.sleep(0.01)
                            continue

                        for future in as_completed(pending_steps):
                            env_idx, action_int = pending_steps[future]
                            env = envs[env_idx]
                            state = states[env_idx]
                            if env is None or state is None:
                                continue

                            try:
                                step_output = future.result()
                            except Exception as exc:
                                step_failures_total += 1
                                step_failures_by_env[env_idx] += 1
                                states[env_idx] = None
                                print(
                                    f"Warning: env {env_idx + 1}/{num_envs} step failed ({exc}) "
                                    f"[streak={step_failures_by_env[env_idx]}]."
                                )
                                if (
                                    step_failures_by_env[env_idx]
                                    >= config.max_step_failures_per_env
                                ):
                                    dropped_envs_total += 1
                                    dropped_due_step_failures += 1
                                    print(
                                        f"Dropping env {env_idx + 1}/{num_envs}: "
                                        "too many step failures."
                                    )
                                    _drop_env(
                                        env_idx=env_idx,
                                        envs=envs,
                                        states=states,
                                        active_env_indices=active_env_indices,
                                    )
                                continue

                            step_failures_by_env[env_idx] = 0
                            next_state, reward, terminated, truncated, _ = normalize_step_output(
                                step_output
                            )
                            done = terminated or truncated

                            agent.store_transition(state, action_int, reward, next_state, done)

                            if (
                                total_steps >= config.warmup_steps
                                and total_steps % max(config.train_every, 1) == 0
                            ):
                                loss = agent.train_step()
                                if loss is not None:
                                    episode_losses_by_env[env_idx].append(loss)

                            episode_rewards_by_env[env_idx] += reward
                            total_steps += 1

                            if not done:
                                states[env_idx] = next_state
                                continue

                            if episodes_completed >= config.num_episodes:
                                states[env_idx] = None
                                continue

                            episodes_completed += 1
                            agent.decay_epsilon()

                            won = int(win_count(env) > wins_before_by_env[env_idx])
                            episode_reward = float(episode_rewards_by_env[env_idx])
                            episode_losses = episode_losses_by_env[env_idx]
                            episode_avg_loss = (
                                float(np.mean(episode_losses)) if episode_losses else float("nan")
                            )

                            wins_history.append(won)
                            rewards_history.append(episode_reward)
                            if not np.isnan(episode_avg_loss):
                                episode_loss_history.append(episode_avg_loss)

                            running_window = min(len(wins_history), config.print_every)
                            last_running_win_rate = 100.0 * (
                                sum(wins_history[-running_window:]) / max(running_window, 1)
                            )
                            overall_win_rate = 100.0 * (
                                sum(wins_history) / max(len(wins_history), 1)
                            )

                            elapsed = max(time.perf_counter() - train_start_time, 1e-9)
                            throughput_eps = episodes_completed / elapsed
                            throughput_steps = total_steps / elapsed
                            env_failure_rate = (
                                step_failures_total + reset_failures_total
                            ) / max(total_steps, 1)

                            writer.writerow(
                                {
                                    "episode": episodes_completed,
                                    "episode_reward": f"{episode_reward:.6f}",
                                    "won": won,
                                    "epsilon": f"{agent.epsilon:.6f}",
                                    "episode_avg_loss": f"{episode_avg_loss:.6f}",
                                    "running_win_rate": f"{last_running_win_rate:.6f}",
                                    "overall_win_rate": f"{overall_win_rate:.6f}",
                                    "total_steps": total_steps,
                                    "elapsed_seconds": f"{elapsed:.6f}",
                                    "throughput_eps": f"{throughput_eps:.6f}",
                                    "throughput_steps": f"{throughput_steps:.6f}",
                                    "active_envs": len(active_env_indices),
                                    "step_failures_total": step_failures_total,
                                    "reset_failures_total": reset_failures_total,
                                    "env_failure_rate": f"{env_failure_rate:.8f}",
                                }
                            )
                            csv_file.flush()

                            if (
                                config.checkpoint_every > 0
                                and episodes_completed % config.checkpoint_every == 0
                            ):
                                checkpoint_path = (
                                    checkpoints_dir / f"policy_ep{episodes_completed:04d}.pt"
                                )
                                agent.save(str(checkpoint_path))

                            if (
                                config.save_best_checkpoint
                                and last_running_win_rate >= best_running_win_rate
                            ):
                                best_running_win_rate = last_running_win_rate
                                best_path = checkpoints_dir / "best_policy.pt"
                                agent.save(str(best_path))

                            if episodes_completed % config.print_every == 0:
                                recent_wins = wins_history[-config.print_every :]
                                recent_rewards = rewards_history[-config.print_every :]
                                recent_losses = episode_loss_history[-config.print_every :]

                                win_rate = 100.0 * (sum(recent_wins) / max(len(recent_wins), 1))
                                avg_reward = (
                                    float(np.mean(recent_rewards)) if recent_rewards else 0.0
                                )
                                avg_loss = (
                                    float(np.mean(recent_losses))
                                    if recent_losses
                                    else float("nan")
                                )

                                print(
                                    f"Episode {episodes_completed:04d} | "
                                    f"Win rate ({config.print_every} ep): {win_rate:5.1f}% | "
                                    f"Avg reward: {avg_reward:7.3f} | "
                                    f"Avg loss: {avg_loss:7.4f} | "
                                    f"Epsilon: {agent.epsilon:0.3f} | "
                                    f"Active envs: {len(active_env_indices):02d} | "
                                    f"Fail rate: {env_failure_rate:0.5f} | "
                                    f"Speed: {throughput_eps:5.2f} ep/s, "
                                    f"{throughput_steps:6.1f} step/s"
                                )

                            progress_bar.update(1)
                            progress_bar.set_postfix(
                                win_rate=f"{last_running_win_rate:4.1f}%",
                                epsilon=f"{agent.epsilon:.3f}",
                            )

                            if episodes_completed >= config.num_episodes:
                                states[env_idx] = None
                                continue

                            try:
                                reset_state, _ = normalize_reset_output(reset_env(env))
                            except Exception as exc:
                                reset_failures_total += 1
                                reset_failures_by_env[env_idx] += 1
                                states[env_idx] = None
                                print(
                                    f"Warning: env {env_idx + 1}/{num_envs} reset failed ({exc}) "
                                    f"[streak={reset_failures_by_env[env_idx]}]."
                                )
                                if (
                                    reset_failures_by_env[env_idx]
                                    >= config.max_reset_failures_per_env
                                ):
                                    dropped_envs_total += 1
                                    dropped_due_reset_failures += 1
                                    print(
                                        f"Dropping env {env_idx + 1}/{num_envs}: "
                                        "too many reset failures."
                                    )
                                    _drop_env(
                                        env_idx=env_idx,
                                        envs=envs,
                                        states=states,
                                        active_env_indices=active_env_indices,
                                    )
                                continue

                            states[env_idx] = reset_state
                            episode_rewards_by_env[env_idx] = 0.0
                            episode_losses_by_env[env_idx] = []
                            wins_before_by_env[env_idx] = win_count(env)
                            reset_failures_by_env[env_idx] = 0

                progress_bar.close()

            final_checkpoint_path = checkpoints_dir / "final_policy.pt"
            agent.save(str(final_checkpoint_path))

            # Close training envs before post-training evaluation to avoid stale sessions.
            for env_idx, env in enumerate(envs):
                if env is None:
                    continue
                close_env_safe(env)
                envs[env_idx] = None

            if config.enable_promotion_eval:
                try:
                    eval_report = evaluate_run_checkpoints(run_dir=run_dir, config=config)
                    evaluation_report_path = Path(str(eval_report["report_path"]))
                    promotion_data = eval_report.get("promotion", {})
                    promotion_label = promotion_data.get("promoted_label")
                    promoted = promotion_data.get("promoted_checkpoint")
                    promotion_checkpoint = str(promoted) if promoted is not None else None
                    print(
                        "Promotion report generated: "
                        f"{evaluation_report_path} (promoted={promotion_label})"
                    )
                except Exception as exc:
                    evaluation_error = str(exc)
                    print(f"Warning: promotion evaluation failed ({exc}).")

            total_win_rate = 100.0 * (sum(wins_history) / max(len(wins_history), 1))
            elapsed_total = max(time.perf_counter() - train_start_time, 1e-9)
            print(f"Training ended. Overall win rate: {total_win_rate:.2f}%")
            print(f"Average throughput: {episodes_completed / elapsed_total:.2f} ep/s")
            print(f"Metrics CSV: {metrics_csv_path}")
            print(f"Checkpoints: {checkpoints_dir}")

    except KeyboardInterrupt:
        status = "interrupted"
        stop_reason = "keyboard_interrupt"
        print("Training interrupted by user.")
    except RuntimeError as exc:
        runtime_error = str(exc)
        if status == "completed":
            status = "stopped_early"
            stop_reason = "runtime_error"
        print(f"Training stopped: {exc}")
    finally:
        for env in envs:
            if env is not None:
                close_env_safe(env)
        _stop_local_showdown_server(server_process)

        elapsed_total = max(time.perf_counter() - train_start_time, 1e-9)
        overall_win_rate = 100.0 * (sum(wins_history) / max(len(wins_history), 1))
        avg_active_envs = float(np.mean(active_env_samples)) if active_env_samples else 0.0
        min_active = int(min_active_observed) if active_env_samples else 0
        env_failure_rate = (step_failures_total + reset_failures_total) / max(total_steps, 1)

        if episodes_completed < config.num_episodes and status == "completed":
            status = "stopped_early"
            stop_reason = "episodes_incomplete"

        summary = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "status": status,
            "stop_reason": stop_reason,
            "runtime_error": runtime_error,
            "episodes_target": int(config.num_episodes),
            "episodes_completed": int(episodes_completed),
            "total_steps": int(total_steps),
            "overall_win_rate": float(overall_win_rate),
            "last_running_win_rate": float(last_running_win_rate),
            "duration_seconds": float(elapsed_total),
            "throughput_eps": float(episodes_completed / elapsed_total),
            "throughput_steps": float(total_steps / elapsed_total),
            "env_failure_rate": float(env_failure_rate),
            "env": {
                "requested": int(num_envs),
                "min_required_active": int(required_active_envs),
                "avg_active": float(avg_active_envs),
                "min_active_observed": int(min_active),
                "dropped_total": int(dropped_envs_total),
                "dropped_due_step_failures": int(dropped_due_step_failures),
                "dropped_due_reset_failures": int(dropped_due_reset_failures),
                "init_failures_total": int(init_failures_total),
                "step_failures_total": int(step_failures_total),
                "reset_failures_total": int(reset_failures_total),
            },
            "paths": {
                "run_dir": str(run_dir),
                "metrics_csv": str(metrics_csv_path),
                "checkpoints_dir": str(checkpoints_dir),
                "config_effective": str(config_effective_path),
                "final_checkpoint": str(final_checkpoint_path) if final_checkpoint_path else None,
                "evaluation_report": (
                    str(evaluation_report_path) if evaluation_report_path is not None else None
                ),
                "run_summary": str(run_summary_path),
            },
            "promotion": {
                "promoted_label": promotion_label,
                "promoted_checkpoint": promotion_checkpoint,
                "error": evaluation_error,
            },
        }
        _write_json(run_summary_path, summary)
        print(f"Run summary: {run_summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DQN agent on Pokemon Showdown")
    parser.add_argument("--episodes", type=int, default=None, help="Number of training episodes")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--auto-start-server",
        action="store_true",
        help="Attempt to start the local Pokemon Showdown server automatically",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Save a checkpoint every N episodes",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Directory where metrics/checkpoints are saved",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Number of parallel environments collecting experience.",
    )
    parser.add_argument(
        "--min-active-envs",
        type=int,
        default=None,
        help="Minimum number of active environments required to keep training.",
    )
    parser.add_argument(
        "--max-step-failures-per-env",
        type=int,
        default=None,
        help="Drop an environment after this many consecutive step failures.",
    )
    parser.add_argument(
        "--max-reset-failures-per-env",
        type=int,
        default=None,
        help="Drop an environment after this many consecutive reset failures.",
    )
    parser.add_argument(
        "--max-init-failures",
        type=int,
        default=None,
        help="Maximum tolerated environment initialization failures.",
    )
    parser.add_argument(
        "--battle-format",
        type=str,
        default=None,
        help="Showdown battle format (e.g. gen9randombattle).",
    )
    parser.add_argument(
        "--train-every",
        type=int,
        default=None,
        help="Run one gradient step every N environment steps (higher is faster).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Number of steps collected before starting gradient updates.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="Hidden size of the DQN MLP (smaller can be faster).",
    )
    parser.add_argument(
        "--disable-promotion-eval",
        action="store_true",
        help="Skip post-training best/final multi-seed evaluation.",
    )
    parser.add_argument(
        "--promotion-eval-episodes",
        type=int,
        default=None,
        help="Episodes per seed for post-training checkpoint promotion.",
    )
    parser.add_argument(
        "--promotion-eval-seeds",
        type=str,
        default=None,
        help="Comma-separated seeds used for post-training checkpoint promotion.",
    )
    parser.add_argument(
        "--promotion-max-win-rate-std",
        type=float,
        default=None,
        help="Maximum win-rate std for considering best checkpoint stable.",
    )
    parser.add_argument(
        "--promotion-min-win-rate-delta",
        type=float,
        default=None,
        help="Minimum mean win-rate advantage required to promote best over final.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig()

    if args.episodes is not None:
        config.num_episodes = int(args.episodes)
    if args.seed is not None:
        config.seed = int(args.seed)
    if args.auto_start_server:
        config.auto_start_server = True
    if args.checkpoint_every is not None:
        config.checkpoint_every = max(int(args.checkpoint_every), 0)
    if args.artifacts_dir is not None:
        config.artifacts_dir = str(args.artifacts_dir)
    if args.num_envs is not None:
        config.num_envs = max(int(args.num_envs), 1)
    if args.min_active_envs is not None:
        config.min_active_envs = max(int(args.min_active_envs), 1)
    if args.max_step_failures_per_env is not None:
        config.max_step_failures_per_env = max(int(args.max_step_failures_per_env), 1)
    if args.max_reset_failures_per_env is not None:
        config.max_reset_failures_per_env = max(int(args.max_reset_failures_per_env), 1)
    if args.max_init_failures is not None:
        config.max_init_failures = max(int(args.max_init_failures), 1)
    if args.battle_format is not None:
        config.battle_format = str(args.battle_format)
    if args.train_every is not None:
        config.train_every = max(int(args.train_every), 1)
    if args.warmup_steps is not None:
        config.warmup_steps = max(int(args.warmup_steps), 0)
    if args.hidden_dim is not None:
        config.hidden_dim = max(int(args.hidden_dim), 16)
    if args.disable_promotion_eval:
        config.enable_promotion_eval = False
    if args.promotion_eval_episodes is not None:
        config.promotion_eval_episodes = max(int(args.promotion_eval_episodes), 1)
    if args.promotion_eval_seeds is not None:
        config.promotion_eval_seeds = parse_int_csv(args.promotion_eval_seeds)
    if args.promotion_max_win_rate_std is not None:
        config.promotion_max_win_rate_std = max(float(args.promotion_max_win_rate_std), 0.0)
    if args.promotion_min_win_rate_delta is not None:
        config.promotion_min_win_rate_delta = float(args.promotion_min_win_rate_delta)

    train(config)


if __name__ == "__main__":
    main()






