"""Reward shaping utilities for AlphaMon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Reward weights for turn-by-turn reinforcement learning."""

    damage_opponent: float = 1.0
    knockout_opponent: float = 5.0
    lose_pokemon: float = -5.0
    win_battle: float = 10.0
    lose_battle: float = -10.0


@dataclass(slots=True)
class BattleSnapshot:
    """Reduced battle information used to compute reward deltas."""

    opponent_total_hp: float
    self_total_hp: float
    opponent_fainted: int
    self_fainted: int


def _team_members(team: Any) -> list[Any]:
    if team is None:
        return []
    if isinstance(team, dict):
        return list(team.values())
    return list(team)


def _total_hp(team: Any) -> float:
    total = 0.0
    for pokemon in _team_members(team):
        total += float(getattr(pokemon, "current_hp_fraction", 0.0) or 0.0)
    return total


def _fainted_count(team: Any) -> int:
    return sum(1 for pokemon in _team_members(team) if bool(getattr(pokemon, "fainted", False)))


def _snapshot(battle: Any) -> BattleSnapshot:
    return BattleSnapshot(
        opponent_total_hp=_total_hp(getattr(battle, "opponent_team", {})),
        self_total_hp=_total_hp(getattr(battle, "team", {})),
        opponent_fainted=_fainted_count(getattr(battle, "opponent_team", {})),
        self_fainted=_fainted_count(getattr(battle, "team", {})),
    )


class RewardTracker:
    """Compute shaped rewards from battle transitions."""

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()
        self._previous_by_battle: dict[str, BattleSnapshot] = {}

    def reset(self) -> None:
        """Clear cached battle snapshots."""
        self._previous_by_battle.clear()

    def compute_reward(self, battle: Any) -> float:
        """Return reward for the latest transition of a battle."""
        battle_tag = str(getattr(battle, "battle_tag", id(battle)))
        current = _snapshot(battle)
        previous = self._previous_by_battle.get(battle_tag)

        if previous is None:
            self._previous_by_battle[battle_tag] = current
            previous = current

        reward = 0.0

        if current.opponent_total_hp < (previous.opponent_total_hp - 1e-6):
            reward += self.config.damage_opponent

        knocked_out = max(current.opponent_fainted - previous.opponent_fainted, 0)
        fainted = max(current.self_fainted - previous.self_fainted, 0)

        reward += knocked_out * self.config.knockout_opponent
        reward += fainted * self.config.lose_pokemon

        if bool(getattr(battle, "won", False)):
            reward += self.config.win_battle
        elif bool(getattr(battle, "lost", False)):
            reward += self.config.lose_battle

        self._previous_by_battle[battle_tag] = current

        finished = bool(getattr(battle, "finished", False))
        if finished or bool(getattr(battle, "won", False)) or bool(getattr(battle, "lost", False)):
            self._previous_by_battle.pop(battle_tag, None)

        return float(reward)

