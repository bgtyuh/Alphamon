"""Unit tests for reward shaping behavior."""

from __future__ import annotations

import unittest

from alphamon.rewards import RewardConfig, RewardTracker


class _FakePokemon:
    def __init__(self, hp: float, fainted: bool = False, status: str | None = None) -> None:
        self.current_hp_fraction = hp
        self.fainted = fainted
        self.status = status


class _FakeBattle:
    def __init__(
        self,
        *,
        battle_tag: str,
        team: dict[str, _FakePokemon],
        opponent_team: dict[str, _FakePokemon],
        won: bool = False,
        lost: bool = False,
        finished: bool = False,
    ) -> None:
        self.battle_tag = battle_tag
        self.team = team
        self.opponent_team = opponent_team
        self.won = won
        self.lost = lost
        self.finished = finished


class RewardTrackerTests(unittest.TestCase):
    def test_reward_delta_and_terminal_cleanup(self) -> None:
        tracker = RewardTracker(
            RewardConfig(
                damage_opponent=1.0,
                knockout_opponent=5.0,
                lose_pokemon=-5.0,
                win_battle=10.0,
                lose_battle=-10.0,
            )
        )

        battle_tag = "battle-1"

        baseline = _FakeBattle(
            battle_tag=battle_tag,
            team={
                "a": _FakePokemon(1.0),
                "b": _FakePokemon(1.0),
            },
            opponent_team={
                "x": _FakePokemon(1.0),
                "y": _FakePokemon(1.0),
            },
        )

        self.assertEqual(tracker.compute_reward(baseline), 0.0)

        progressed = _FakeBattle(
            battle_tag=battle_tag,
            team={
                "a": _FakePokemon(1.0),
                "b": _FakePokemon(1.0),
            },
            opponent_team={
                "x": _FakePokemon(0.0, fainted=True),
                "y": _FakePokemon(1.0),
            },
        )

        self.assertEqual(tracker.compute_reward(progressed), 6.0)

        terminal = _FakeBattle(
            battle_tag=battle_tag,
            team={
                "a": _FakePokemon(0.0, fainted=True),
                "b": _FakePokemon(1.0),
            },
            opponent_team={
                "x": _FakePokemon(0.0, fainted=True),
                "y": _FakePokemon(1.0),
            },
            lost=True,
            finished=True,
        )

        self.assertEqual(tracker.compute_reward(terminal), -15.0)
        self.assertNotIn(battle_tag, tracker._previous_by_battle)


if __name__ == "__main__":
    unittest.main()
