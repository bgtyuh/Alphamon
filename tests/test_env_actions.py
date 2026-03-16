"""Unit tests for valid-action filtering helpers."""

from __future__ import annotations

import unittest

from alphamon.env import _all_actions_from_space, _orders_to_actions


class _FakeSpace:
    def __init__(self, n: int) -> None:
        self.n = n


class _FakeBattle:
    def __init__(self, valid_orders: list[object]) -> None:
        self.valid_orders = valid_orders


class EnvActionHelperTests(unittest.TestCase):
    def test_orders_to_actions_filters_invalid_and_sorts(self) -> None:
        action_space = _FakeSpace(6)
        battle = _FakeBattle(valid_orders=["a", "b", "c", "dup"])

        mapping = {
            "a": 3,
            "b": 0,
            "c": 99,
            "dup": 3,
        }

        def order_to_action(order: object, _battle: object, fake: bool, strict: bool) -> int:
            self.assertFalse(fake)
            self.assertFalse(strict)
            return int(mapping[order])

        actions = _orders_to_actions(order_to_action, battle, action_space)
        self.assertEqual(actions, [0, 3])

    def test_orders_to_actions_falls_back_when_no_orders(self) -> None:
        action_space = _FakeSpace(4)
        battle = _FakeBattle(valid_orders=[])

        actions = _orders_to_actions(lambda *_: 0, battle, action_space)
        self.assertEqual(actions, [0, 1, 2, 3])

    def test_orders_to_actions_falls_back_when_conversion_fails(self) -> None:
        action_space = _FakeSpace(3)
        battle = _FakeBattle(valid_orders=["x"])

        def failing_order_to_action(*_args: object, **_kwargs: object) -> int:
            raise RuntimeError("boom")

        actions = _orders_to_actions(failing_order_to_action, battle, action_space)
        self.assertEqual(actions, [0, 1, 2])

    def test_all_actions_from_space_handles_non_positive(self) -> None:
        self.assertEqual(_all_actions_from_space(_FakeSpace(0)), [])


if __name__ == "__main__":
    unittest.main()
