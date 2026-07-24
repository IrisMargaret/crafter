"""Per-step data recording for Crafter runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image


class StepRecorder:
    CSV_FIELDS = (
        "step",
        "action_id",
        "action",
        "reward",
        "cumulative_reward",
        "done",
        "position_x",
        "position_y",
        "health",
        "food",
        "drink",
        "energy",
        "unlocked_achievements",
    )

    def __init__(self, run_dir: Path, *, save_frames: bool = False) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.json_path = self.run_dir / "steps.jsonl"
        self.csv_path = self.run_dir / "steps.csv"
        self.frames_dir = self.run_dir / "frames"
        self.save_frames = save_frames
        if save_frames:
            self.frames_dir.mkdir()

        self._json_file = self.json_path.open("w", encoding="utf-8")
        self._csv_file = self.csv_path.open("w", encoding="utf-8-sig", newline="")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self.CSV_FIELDS)
        self._csv_writer.writeheader()

    @staticmethod
    def snapshot(info: dict) -> tuple[dict[str, int], dict[str, int], list[int]]:
        inventory = {name: int(value) for name, value in info["inventory"].items()}
        achievements = {
            name: int(value) for name, value in info["achievements"].items()
        }
        position = [int(value) for value in info["player_pos"]]
        return inventory, achievements, position

    def save_initial_frame(self, observation) -> None:
        if self.save_frames:
            Image.fromarray(observation).save(self.frames_dir / "step_000000.png")

    def record(
        self,
        *,
        step: int,
        action_id: int,
        action: str,
        reward: float,
        cumulative_reward: float,
        done: bool,
        info: dict,
        observation,
    ) -> None:
        inventory, achievements, position = self.snapshot(info)
        unlocked = {name: count for name, count in achievements.items() if count > 0}
        frame_path = None
        if self.save_frames:
            frame = self.frames_dir / f"step_{step:06d}.png"
            Image.fromarray(observation).save(frame)
            frame_path = str(frame.relative_to(self.run_dir))

        data = {
            "step": step,
            "action_id": action_id,
            "action": action,
            "reward": round(float(reward), 4),
            "cumulative_reward": round(cumulative_reward, 4),
            "done": bool(done),
            "discount": float(info["discount"]),
            "player_position": position,
            "inventory": inventory,
            "achievements": achievements,
            "observation_shape": list(observation.shape),
            "frame": frame_path,
        }
        self._json_file.write(json.dumps(data, ensure_ascii=False) + "\n")
        self._json_file.flush()

        self._csv_writer.writerow(
            {
                "step": step,
                "action_id": action_id,
                "action": action,
                "reward": data["reward"],
                "cumulative_reward": data["cumulative_reward"],
                "done": done,
                "position_x": position[0],
                "position_y": position[1],
                "health": inventory.get("health"),
                "food": inventory.get("food"),
                "drink": inventory.get("drink"),
                "energy": inventory.get("energy"),
                "unlocked_achievements": ";".join(
                    f"{name}:{count}" for name, count in unlocked.items()
                ),
            }
        )
        self._csv_file.flush()

    def close(self) -> None:
        self._json_file.close()
        self._csv_file.close()

    def __enter__(self) -> "StepRecorder":
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()
