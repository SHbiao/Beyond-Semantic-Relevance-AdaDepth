"""Focused unit tests for GA-HEL-R's path, leakage, and review semantics."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "gahel_r"))
from core import exact_match, valid_output  # noqa: E402
from develop_and_freeze_gahel_r import assert_pilot_only  # noqa: E402


class GahelRTests(unittest.TestCase):
    def test_legal_path_matrix(self) -> None:
        self.assertTrue(valid_output("none", "", "", ""))
        self.assertTrue(valid_output("episode_only", "SL1", "EP1", ""))
        self.assertTrue(valid_output("atomic_exact", "SL1", "EP1", "AE1"))
        self.assertFalse(valid_output("atomic_exact", "SL1", "EP1", ""))

    def test_hierarchical_exact_requires_full_path(self) -> None:
        gold = {"assignment_level": "atomic_exact", "storyline_label": "SL1", "episode_label": "EP1", "atomic_event_label": "AE1"}
        self.assertTrue(exact_match(gold, {"assignment_level": "atomic_exact", "storyline_id": "SL1", "episode_id": "EP1", "atomic_id": "AE1"}))
        self.assertFalse(exact_match(gold, {"assignment_level": "episode_only", "storyline_id": "SL1", "episode_id": "EP1", "atomic_id": ""}))

    def test_development_rejects_expansion_path(self) -> None:
        with self.assertRaises(AssertionError):
            assert_pilot_only(Path("datasets/expansion/gold/expansion_clean_gold_v1_0.csv"))

    def test_review_is_not_imputed_as_correct(self) -> None:
        accepted = np.asarray([True, False, True])
        correct = np.asarray([True, True, False])
        self.assertAlmostEqual(float(correct[accepted].mean()), 0.5)
        self.assertNotEqual(float(correct.mean()), float(correct[accepted].mean()))


if __name__ == "__main__":
    unittest.main()
