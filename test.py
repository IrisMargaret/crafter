"""Smoke tests for the Crafter runner."""

import json
import tempfile
import unittest
from pathlib import Path

from main import run_episode


class CrafterRunnerTest(unittest.TestCase):
    def test_short_episode_runs_and_writes_stats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = run_episode(max_steps=2, log_dir=directory, seed=7)

            self.assertEqual(summary["steps"], 2)
            self.assertEqual(summary["termination"], "step_limit")
            self.assertEqual(summary["observation_height"], 64)
            self.assertEqual(summary["observation_width"], 64)
            self.assertTrue(Path(summary["image_path"]).is_file())
            self.assertTrue(Path(summary["steps_json_path"]).is_file())
            self.assertTrue(Path(summary["steps_csv_path"]).is_file())

            step_lines = Path(summary["steps_json_path"]).read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(step_lines), 2)
            last_step = json.loads(step_lines[-1])
            self.assertEqual(last_step["step"], 2)
            self.assertIn("inventory", last_step)
            self.assertIn("achievements", last_step)

            stats_path = Path(directory, "stats.jsonl")
            self.assertTrue(stats_path.is_file())
            stats = json.loads(stats_path.read_text(encoding="utf-8").strip())
            self.assertEqual(stats["length"], 2)


if __name__ == "__main__":
    unittest.main()
