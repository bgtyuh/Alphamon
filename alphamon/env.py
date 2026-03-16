"""poke-env environment/player integration for AlphaMon."""

from __future__ import annotations

import importlib
import uuid
from typing import Any, Type

import numpy as np

from alphamon.rewards import RewardTracker
from alphamon.state_encoder import BattleStateEncoder

try:
    from poke_env import LocalhostServerConfiguration, RandomPlayer
except ImportError:  # pragma: no cover - compatibility fallback
    from poke_env.player import RandomPlayer  # type: ignore[attr-defined]
    from poke_env.ps_client.server_configuration import (  # type: ignore[attr-defined]
        LocalhostServerConfiguration,
    )

try:
    from poke_env.player import Player
except ImportError:  # pragma: no cover - compatibility fallback
    from poke_env.player.player import Player  # type: ignore[attr-defined]


def _resolve_legacy_env_player_base() -> Type[Player] | None:
    """Find pre-0.9 poke-env Gym-compatible player classes if available."""
    candidates = [
        ("poke_env.player", "Gen9EnvSinglePlayer"),
        ("poke_env.player", "Gen8EnvSinglePlayer"),
        ("poke_env.player", "Gen9EnvPlayer"),
        ("poke_env.player", "Gen8EnvPlayer"),
        ("poke_env.player.env_player", "Gen9EnvSinglePlayer"),
        ("poke_env.player.env_player", "Gen8EnvSinglePlayer"),
        ("poke_env.player.env_player", "Gen9EnvPlayer"),
        ("poke_env.player.env_player", "Gen8EnvPlayer"),
        ("poke_env.player.env_player", "EnvPlayer"),
    ]

    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue

        env_cls = getattr(module, class_name, None)
        if env_cls is not None:
            return env_cls

    return None


_LegacyEnvPlayerBase = _resolve_legacy_env_player_base()


def _discrete_action_count(action_space: Any) -> int:
    n = getattr(action_space, "n", None)
    if n is None:
        return 0
    try:
        return max(int(n), 0)
    except Exception:
        return 0


def _all_actions_from_space(action_space: Any) -> list[int]:
    action_count = _discrete_action_count(action_space)
    return list(range(action_count))


def _orders_to_actions(order_to_action_fn: Any, battle: Any, action_space: Any) -> list[int]:
    valid_orders = list(getattr(battle, "valid_orders", []))
    if not valid_orders:
        return _all_actions_from_space(action_space)

    actions: set[int] = set()
    for order in valid_orders:
        try:
            action = order_to_action_fn(order, battle, fake=False, strict=False)
            actions.add(int(action))
        except Exception:
            continue

    if not actions:
        return _all_actions_from_space(action_space)

    action_count = _discrete_action_count(action_space)
    if action_count > 0:
        actions = {a for a in actions if 0 <= a < action_count}

    return sorted(actions) if actions else _all_actions_from_space(action_space)


if _LegacyEnvPlayerBase is not None:
    class RLPlayer(_LegacyEnvPlayerBase):  # type: ignore[misc]
        """Gymnasium-style RL player using the legacy poke-env env-player API."""

        def __init__(
            self,
            opponent: Player | None = None,
            *,
            battle_format: str = "gen9randombattle",
            state_encoder: BattleStateEncoder | None = None,
            reward_tracker: RewardTracker | None = None,
            server_configuration: Any = LocalhostServerConfiguration,
            start_timer_on_battle_start: bool = True,
            **kwargs: Any,
        ) -> None:
            self.state_encoder = state_encoder or BattleStateEncoder()
            self.reward_tracker = reward_tracker or RewardTracker()

            if opponent is None:
                opponent = RandomPlayer(
                    battle_format=battle_format,
                    server_configuration=server_configuration,
                )

            try:
                super().__init__(
                    battle_format=battle_format,
                    opponent=opponent,
                    server_configuration=server_configuration,
                    start_timer_on_battle_start=start_timer_on_battle_start,
                    **kwargs,
                )
            except TypeError:  # pragma: no cover - older constructor signatures
                super().__init__(
                    battle_format=battle_format,
                    server_configuration=server_configuration,
                    start_timer_on_battle_start=start_timer_on_battle_start,
                    **kwargs,
                )
                setattr(self, "opponent", opponent)

            obs_space = self.state_encoder.observation_space()
            possible_agents = getattr(self, "possible_agents", None)
            if possible_agents:
                try:
                    self.observation_spaces = {
                        agent_name: obs_space for agent_name in possible_agents
                    }
                except Exception:
                    pass

            try:
                self.observation_space = obs_space
            except Exception:
                pass

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            self.reward_tracker.reset()
            return super().reset(*args, **kwargs)

        def battle_to_state(self, battle: Any) -> np.ndarray:
            return self.state_encoder.encode(battle)

        def embed_battle(self, battle: Any) -> np.ndarray:
            return self.battle_to_state(battle)

        def describe_embedding(self) -> Any:
            return self.state_encoder.observation_space()

        def calc_reward(self, *battles: Any) -> float:
            battle = battles[-1]
            return self.reward_tracker.compute_reward(battle)

        def compute_reward(self, *battles: Any) -> float:
            return self.calc_reward(*battles)

        def valid_actions(self) -> list[int]:
            action_space = getattr(self, "action_space", None)
            battle = getattr(self, "battle", None)
            if battle is None:
                battle = getattr(self, "current_battle", None)
            if battle is None:
                return _all_actions_from_space(action_space)

            order_to_action_fn = getattr(self, "order_to_action", None)
            if not callable(order_to_action_fn):
                return _all_actions_from_space(action_space)

            return _orders_to_actions(order_to_action_fn, battle, action_space)
else:
    try:
        from poke_env.environment.single_agent_wrapper import SingleAgentWrapper
        from poke_env.environment.singles_env import SinglesEnv
        from poke_env.ps_client import AccountConfiguration
    except ImportError as exc:  # pragma: no cover - hard failure if neither API exists
        raise ImportError(
            "AlphaMon requires a poke-env version exposing either legacy EnvPlayer "
            "classes or modern SinglesEnv wrappers."
        ) from exc

    def _safe_account(prefix: str) -> AccountConfiguration:
        suffix = uuid.uuid4().hex[:6]
        return AccountConfiguration(username=f"{prefix}{suffix}"[:18], password=None)


    class _AlphaMonSinglesEnv(SinglesEnv):
        """Modern poke-env environment implementation."""

        def __init__(
            self,
            *,
            battle_format: str,
            state_encoder: BattleStateEncoder,
            reward_tracker: RewardTracker,
            server_configuration: Any,
            start_timer_on_battle_start: bool,
            **kwargs: Any,
        ) -> None:
            self.state_encoder = state_encoder
            self.reward_tracker = reward_tracker
            kwargs.setdefault("strict", False)
            kwargs.setdefault("log_level", 40)
            kwargs.setdefault("account_configuration1", _safe_account("amenv1"))
            kwargs.setdefault("account_configuration2", _safe_account("amenv2"))

            super().__init__(
                battle_format=battle_format,
                server_configuration=server_configuration,
                start_timer_on_battle_start=start_timer_on_battle_start,
                **kwargs,
            )

            obs_space = self.state_encoder.observation_space()
            self.observation_spaces = {
                agent_name: obs_space for agent_name in self.possible_agents
            }

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            self.reward_tracker.reset()
            return super().reset(*args, **kwargs)

        def embed_battle(self, battle: Any) -> np.ndarray:
            return self.state_encoder.encode(battle)

        def calc_reward(self, battle: Any) -> float:
            return self.reward_tracker.compute_reward(battle)



    class RLPlayer(SingleAgentWrapper):
        """Single-agent Gym wrapper compatible with modern poke-env versions."""

        def __init__(
            self,
            opponent: Player | None = None,
            *,
            battle_format: str = "gen9randombattle",
            state_encoder: BattleStateEncoder | None = None,
            reward_tracker: RewardTracker | None = None,
            server_configuration: Any = LocalhostServerConfiguration,
            start_timer_on_battle_start: bool = True,
            **kwargs: Any,
        ) -> None:
            self.state_encoder = state_encoder or BattleStateEncoder()
            self.reward_tracker = reward_tracker or RewardTracker()

            base_env = _AlphaMonSinglesEnv(
                battle_format=battle_format,
                state_encoder=self.state_encoder,
                reward_tracker=self.reward_tracker,
                server_configuration=server_configuration,
                start_timer_on_battle_start=start_timer_on_battle_start,
                **kwargs,
            )
            self._base_env = base_env

            if opponent is None:
                opponent = RandomPlayer(
                    battle_format=battle_format,
                    server_configuration=server_configuration,
                    start_listening=False,
                )

            super().__init__(base_env, opponent)

        @property
        def n_won_battles(self) -> int:
            return int(getattr(self._base_env.agent1, "n_won_battles", 0))

        @property
        def n_finished_battles(self) -> int:
            return int(getattr(self._base_env.agent1, "n_finished_battles", 0))

        def battle_to_state(self, battle: Any) -> np.ndarray:
            return self.state_encoder.encode(battle)

        def valid_actions(self) -> list[int]:
            action_space = getattr(self, "action_space", None)
            battle = getattr(self._base_env, "battle1", None)
            if battle is None:
                return _all_actions_from_space(action_space)
            return _orders_to_actions(self._base_env.order_to_action, battle, action_space)
