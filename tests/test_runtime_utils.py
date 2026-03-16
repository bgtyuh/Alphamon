"""Unit tests for runtime output normalization helpers."""

from __future__ import annotations

import unittest

import numpy as np

from alphamon.runtime_utils import normalize_reset_output, normalize_step_output


class RuntimeUtilsTests(unittest.TestCase):
    def test_normalize_reset_output_supports_tuple_and_info(self) -> None:
        observation, info = normalize_reset_output(({"agent": [1, 2, 3]}, {"agent": {"k": 1}}))

        self.assertTrue(np.array_equal(observation, np.array([1.0, 2.0, 3.0], dtype=np.float32)))
        self.assertEqual(info, {"k": 1})

    def test_normalize_reset_output_without_info(self) -> None:
        observation, info = normalize_reset_output([0.1, 0.2])

        self.assertTrue(np.array_equal(observation, np.array([0.1, 0.2], dtype=np.float32)))
        self.assertEqual(info, {})

    def test_normalize_step_output_unwraps_wrapped_values(self) -> None:
        step_output = (
            {"agent": [3, 4]},
            {"agent": 2.5},
            {"agent": True},
            {"agent": False},
            {"agent": {"battle_tag": "test"}},
        )

        observation, reward, terminated, truncated, info = normalize_step_output(step_output)

        self.assertTrue(np.array_equal(observation, np.array([3.0, 4.0], dtype=np.float32)))
        self.assertEqual(reward, 2.5)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info, {"battle_tag": "test"})

    def test_normalize_step_output_rejects_invalid_tuple(self) -> None:
        with self.assertRaises(ValueError):
            normalize_step_output((np.zeros(2, dtype=np.float32), 1.0, False, {}))


if __name__ == "__main__":
    unittest.main()
