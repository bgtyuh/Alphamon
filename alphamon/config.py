"""Project-wide configuration for AlphaMon training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TrainingConfig:
    """Hyperparameters and runtime options for the DQN trainer."""

    # Core DQN parameters.
    learning_rate: float = 1e-3
    gamma: float = 0.99
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    replay_buffer_size: int = 50_000
    batch_size: int = 64
    num_episodes: int = 250

    # Training loop options.
    hidden_dim: int = 128
    target_update_interval: int = 250
    warmup_steps: int = 250
    train_every: int = 4
    seed: int = 42
    print_every: int = 10
    num_envs: int = 8
    min_active_envs: int = 1
    max_step_failures_per_env: int = 5
    max_reset_failures_per_env: int = 3
    max_init_failures: int = 8

    # Logging and checkpoints.
    artifacts_dir: str = "artifacts"
    checkpoint_every: int = 50
    save_best_checkpoint: bool = True

    # Post-training checkpoint promotion protocol.
    enable_promotion_eval: bool = True
    promotion_eval_episodes: int = 100
    promotion_eval_seeds: tuple[int, ...] = (11, 29, 47)
    promotion_max_win_rate_std: float = 10.0
    promotion_min_win_rate_delta: float = 0.0

    # Battle / showdown runtime options.
    battle_format: str = "gen9randombattle"
    auto_start_server: bool = False
    showdown_dir: str = "showdown_server/pokemon-showdown"
    showdown_start_command: tuple[str, ...] = (
        "node",
        "pokemon-showdown",
        "start",
        "--no-security",
    )
    server_startup_wait_seconds: float = 8.0

    def showdown_path(self, project_root: Path) -> Path:
        """Return absolute path to the local pokemon-showdown clone."""
        return (project_root / self.showdown_dir).resolve()

    def artifacts_path(self, project_root: Path) -> Path:
        """Return absolute path to the root artifacts directory."""
        return (project_root / self.artifacts_dir).resolve()
