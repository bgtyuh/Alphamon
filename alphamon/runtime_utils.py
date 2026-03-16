"""Runtime helpers shared by training and evaluation entrypoints."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def close_env_safe(env: Any) -> None:
    """Close an environment while tolerating poke-env shutdown quirks."""
    if not hasattr(env, "close"):
        return
    try:
        env.close()
    except AssertionError:
        base_env = getattr(env, "env", None)
        if base_env is not None and hasattr(base_env, "close"):
            try:
                base_env.close(force=False, wait=False)
            except Exception:
                pass
    except Exception:
        pass


def unwrap_observation(observation: Any) -> Any:
    """Extract a single observation from dict-wrapped outputs when needed."""
    if isinstance(observation, dict) and observation:
        return next(iter(observation.values()))
    return observation


def unwrap_scalar(value: Any) -> Any:
    """Extract a scalar from dict-wrapped outputs when needed."""
    if isinstance(value, dict) and value:
        return next(iter(value.values()))
    return value


def unwrap_info(info: Any) -> dict[str, Any]:
    """Normalize info payloads to a plain dictionary."""
    if isinstance(info, dict) and info:
        first_value = next(iter(info.values()))
        if isinstance(first_value, dict):
            return first_value
        return info
    if isinstance(info, dict):
        return info
    return {}


def normalize_reset_output(reset_output: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize reset outputs across poke-env/Gymnasium compatibility layers."""
    if isinstance(reset_output, tuple) and len(reset_output) == 2:
        observation, info = reset_output
    else:
        observation, info = reset_output, {}

    observation = np.asarray(unwrap_observation(observation), dtype=np.float32)
    return observation, unwrap_info(info)


def normalize_step_output(
    step_output: Any,
) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
    """Normalize step outputs to Gymnasium's 5-tuple contract."""
    if not isinstance(step_output, tuple) or len(step_output) != 5:
        raise ValueError(
            "Expected Gymnasium step output: (obs, reward, terminated, truncated, info)"
        )

    observation, reward, terminated, truncated, info = step_output

    observation = np.asarray(unwrap_observation(observation), dtype=np.float32)
    reward = float(unwrap_scalar(reward))
    terminated = bool(unwrap_scalar(terminated))
    truncated = bool(unwrap_scalar(truncated))

    return observation, reward, terminated, truncated, unwrap_info(info)


def reset_env(env: Any, seed: int | None = None) -> Any:
    """Reset env with backward-compatible handling of reset signatures."""
    if seed is None:
        return env.reset()
    try:
        return env.reset(seed=seed)
    except TypeError:
        return env.reset()


def action_space_size(env: Any) -> int:
    """Resolve discrete action-space size across API variants."""
    action_space = getattr(env, "action_space", None)
    if action_space is not None and hasattr(action_space, "n"):
        return int(action_space.n)

    action_spaces = getattr(env, "action_spaces", None)
    if isinstance(action_spaces, dict) and action_spaces:
        first_space = next(iter(action_spaces.values()))
        if hasattr(first_space, "n"):
            return int(first_space.n)

    raise RuntimeError("Could not determine action space size from environment")


def win_count(env: Any) -> int:
    """Read cumulative win count from env or wrapped agent object."""
    if hasattr(env, "n_won_battles"):
        return int(getattr(env, "n_won_battles"))

    agent_obj = getattr(env, "agent", None)
    if agent_obj is not None and hasattr(agent_obj, "n_won_battles"):
        return int(getattr(agent_obj, "n_won_battles"))

    return 0


def valid_actions(env: Any) -> list[int] | None:
    """Return currently valid action ids when exposed by the env."""
    method = getattr(env, "valid_actions", None)
    if not callable(method):
        return None
    try:
        actions = [int(action_id) for action_id in method()]
    except Exception:
        return None
    return actions or None


def parse_int_csv(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated integer list."""
    values: list[int] = []
    for chunk in raw.split(","):
        value = chunk.strip()
        if not value:
            continue
        values.append(int(value))
    if not values:
        raise ValueError("Expected at least one integer value.")
    return tuple(values)
