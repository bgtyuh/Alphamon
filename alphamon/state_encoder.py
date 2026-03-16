"""Battle state encoder for AlphaMon."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from poke_env.data import GenData

STATUS_INDEX = {
    "brn": 0,
    "frz": 1,
    "par": 2,
    "psn": 3,
    "tox": 4,
    "slp": 5,
}


@dataclass(slots=True)
class BattleStateEncoder:
    """Convert poke-env battles into fixed-size numerical vectors."""

    max_moves: int = 4
    max_team_size: int = 6
    default_gen: int = 9
    _type_charts: dict[int, Any] = field(default_factory=dict)

    @property
    def state_size(self) -> int:
        """Length of the encoded battle vector."""
        return 2 + (2 * self.max_moves) + 2 + (2 * len(STATUS_INDEX))

    def observation_space(self) -> gym.spaces.Box:
        """Gymnasium observation space for encoded battle vectors."""
        low = np.array(
            [0.0, 0.0]
            + [0.0] * self.max_moves
            + [0.0] * self.max_moves
            + [0.0, 0.0]
            + [0.0] * (2 * len(STATUS_INDEX)),
            dtype=np.float32,
        )
        high = np.array(
            [1.0, 1.0]
            + [2.0] * self.max_moves
            + [4.0] * self.max_moves
            + [1.0, 1.0]
            + [1.0] * (2 * len(STATUS_INDEX)),
            dtype=np.float32,
        )
        return gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def encode(self, battle: Any) -> np.ndarray:
        """Encode a poke-env battle into a numeric state vector."""
        active = getattr(battle, "active_pokemon", None)
        opponent = getattr(battle, "opponent_active_pokemon", None)

        active_hp = self._hp_fraction(active)
        opponent_hp = self._hp_fraction(opponent)

        base_power = np.zeros(self.max_moves, dtype=np.float32)
        effectiveness = np.ones(self.max_moves, dtype=np.float32)
        available_moves = list(getattr(battle, "available_moves", []))

        for idx, move in enumerate(available_moves[: self.max_moves]):
            raw_base_power = float(getattr(move, "base_power", 0.0) or 0.0)
            base_power[idx] = np.clip(raw_base_power / 150.0, 0.0, 2.0)
            effectiveness[idx] = self._type_effectiveness(move, battle)

        remaining_self = self._remaining_team_ratio(getattr(battle, "team", {}))
        remaining_opponent = self._remaining_team_ratio(
            getattr(battle, "opponent_team", {})
        )

        active_status = self._status_one_hot(active)
        opponent_status = self._status_one_hot(opponent)

        vector = np.concatenate(
            [
                np.array([active_hp, opponent_hp], dtype=np.float32),
                base_power,
                effectiveness,
                np.array([remaining_self, remaining_opponent], dtype=np.float32),
                active_status,
                opponent_status,
            ]
        )
        return vector.astype(np.float32, copy=False)

    def _hp_fraction(self, pokemon: Any) -> float:
        if pokemon is None:
            return 0.0
        hp_fraction = getattr(pokemon, "current_hp_fraction", None)
        if hp_fraction is None:
            return 0.0
        return float(np.clip(hp_fraction, 0.0, 1.0))

    def _remaining_team_ratio(self, team: Any) -> float:
        members = self._team_members(team)
        if not members:
            return 0.0
        remaining = sum(1 for mon in members if not bool(getattr(mon, "fainted", False)))
        return float(np.clip(remaining / max(self.max_team_size, 1), 0.0, 1.0))

    @staticmethod
    def _team_members(team: Any) -> list[Any]:
        if team is None:
            return []
        if isinstance(team, dict):
            return list(team.values())
        return list(team)

    def _status_one_hot(self, pokemon: Any) -> np.ndarray:
        one_hot = np.zeros(len(STATUS_INDEX), dtype=np.float32)
        if pokemon is None:
            return one_hot

        raw_status = getattr(pokemon, "status", None)
        if raw_status is None:
            return one_hot

        status_name = getattr(raw_status, "name", str(raw_status)).lower()
        idx = STATUS_INDEX.get(status_name)
        if idx is not None:
            one_hot[idx] = 1.0
        return one_hot

    def _type_effectiveness(self, move: Any, battle: Any) -> float:
        move_type = getattr(move, "type", None)
        opponent = getattr(battle, "opponent_active_pokemon", None)
        if move_type is None or opponent is None:
            return 1.0

        type_1 = getattr(opponent, "type_1", None)
        type_2 = getattr(opponent, "type_2", None)
        damage_multiplier = getattr(move_type, "damage_multiplier", None)
        if not callable(damage_multiplier):
            return 1.0

        try:
            return float(damage_multiplier(type_1, type_2))
        except TypeError:
            type_chart = self._type_chart_for_battle(battle)
            if type_chart is None:
                return 1.0
            try:
                return float(damage_multiplier(type_1, type_2, type_chart=type_chart))
            except TypeError:
                try:
                    return float(damage_multiplier(type_1, type_2, type_chart))
                except Exception:
                    return 1.0
            except Exception:
                return 1.0
        except Exception:
            return 1.0

    def _type_chart_for_battle(self, battle: Any) -> Any | None:
        generation = int(getattr(battle, "gen", self.default_gen))
        if generation not in self._type_charts:
            try:
                self._type_charts[generation] = GenData.from_gen(generation).type_chart
            except Exception:
                return None
        return self._type_charts[generation]

