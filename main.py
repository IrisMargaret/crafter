"""Run a random-agent episode in the Crafter environment."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import crafter
from PIL import Image

from crafter_ui import CrafterWindow
from step_recording import StepRecorder


ACHIEVEMENT_NAMES = {
    "collect_coal": "收集煤炭",
    "collect_diamond": "收集钻石",
    "collect_drink": "饮水",
    "collect_iron": "收集铁",
    "collect_sapling": "收集树苗",
    "collect_stone": "收集石头",
    "collect_wood": "收集木材",
    "defeat_skeleton": "击败骷髅",
    "defeat_zombie": "击败僵尸",
    "eat_cow": "食用牛肉",
    "eat_plant": "食用植物",
    "make_iron_pickaxe": "制作铁镐",
    "make_iron_sword": "制作铁剑",
    "make_stone_pickaxe": "制作石镐",
    "make_stone_sword": "制作石剑",
    "make_wood_pickaxe": "制作木镐",
    "make_wood_sword": "制作木剑",
    "place_furnace": "放置熔炉",
    "place_plant": "种植植物",
    "place_stone": "放置石头",
    "place_table": "放置工作台",
    "wake_up": "睡醒",
}


def run_episode(
    *,
    max_steps: int = 1_000,
    log_dir: str | Path = "logs",
    seed: int | None = None,
    gui: bool = False,
    fps: int = 10,
    save_frames: bool = False,
) -> dict[str, object]:
    """Run one episode and return a small execution summary.

    Crafter provides its own environment class, so Gym is not required here.
    The statistics file uses Crafter Recorder's JSON Lines format, while being
    opened with a context manager so it is closed correctly on Windows.
    """
    if max_steps <= 0:
        raise ValueError("max_steps must be greater than zero")
    if fps <= 0:
        raise ValueError("fps must be greater than zero")

    env = crafter.Env(reward=True, length=max_steps, seed=seed)
    action_random = random.Random(seed)
    observation = env.reset()

    log_path = Path(log_dir).expanduser()
    log_path.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    run_dir = log_path / run_id

    done = False
    user_quit = False
    episode_reward = 0.0
    steps = 0
    last_action = "等待开始"
    last_reward = 0.0
    info: dict = {
        "inventory": env._player.inventory.copy(),
        "achievements": env._player.achievements.copy(),
        "discount": 1.0,
        "player_pos": env._player.pos.copy(),
    }
    window = CrafterWindow(fps) if gui else None

    try:
        with StepRecorder(run_dir, save_frames=save_frames) as recorder:
            recorder.save_initial_frame(observation)
            if window:
                window.draw(
                    observation,
                    step=steps,
                    max_steps=max_steps,
                    action=last_action,
                    reward=last_reward,
                    total_reward=episode_reward,
                    info=info,
                )

            while not done:
                if window and not window.process_events():
                    user_quit = True
                    break
                if window and window.paused:
                    window.draw(
                        observation,
                        step=steps,
                        max_steps=max_steps,
                        action=last_action,
                        reward=last_reward,
                        total_reward=episode_reward,
                        info=info,
                    )
                    continue

                action_id = action_random.randrange(env.action_space.n)
                action_name = env.action_names[action_id]
                observation, reward, done, info = env.step(action_id)
                last_action = action_name
                last_reward = float(reward)
                episode_reward += last_reward
                steps += 1
                recorder.record(
                    step=steps,
                    action_id=action_id,
                    action=action_name,
                    reward=last_reward,
                    cumulative_reward=episode_reward,
                    done=done,
                    info=info,
                    observation=observation,
                )

                if window:
                    window.draw(
                        observation,
                        step=steps,
                        max_steps=max_steps,
                        action=last_action,
                        reward=last_reward,
                        total_reward=episode_reward,
                        info=info,
                        finished=done,
                    )
    finally:
        if window:
            window.close()

    termination = (
        "user_quit"
        if user_quit
        else "died"
        if info["discount"] == 0
        else "step_limit"
    )

    stats: dict[str, float | int] = {
        "length": steps,
        "reward": round(episode_reward, 1),
    }
    for name, count in info["achievements"].items():
        stats[f"achievement_{name}"] = int(count)

    stats_path = Path(log_path, "stats.jsonl")
    image_path = Path(run_dir, "final_observation.png")
    with stats_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(stats) + "\n")
    Image.fromarray(observation).save(image_path)

    achievements = {
        name: int(count)
        for name, count in info["achievements"].items()
        if count > 0
    }
    inventory = {
        name: int(count)
        for name, count in info["inventory"].items()
        if count > 0 or name in {"health", "food", "drink", "energy"}
    }
    return {
        "steps": steps,
        "max_steps": max_steps,
        "reward": round(episode_reward, 2),
        "termination": termination,
        "observation_height": int(observation.shape[0]),
        "observation_width": int(observation.shape[1]),
        "achievements": achievements,
        "inventory": inventory,
        "run_dir": str(run_dir.resolve()),
        "stats_path": str(stats_path.resolve()),
        "steps_json_path": str((run_dir / "steps.jsonl").resolve()),
        "steps_csv_path": str((run_dir / "steps.csv").resolve()),
        "image_path": str(image_path.resolve()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1_000,
        help="maximum number of environment steps (default: 1000)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs"),
        help="directory for episode statistics (default: logs)",
    )
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="show a real-time Pygame monitoring window",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="GUI updates per second (default: 10)",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="save the observation image for every step",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_episode(
        max_steps=args.max_steps,
        log_dir=args.log_dir,
        seed=args.seed,
        gui=args.gui,
        fps=args.fps,
        save_frames=args.save_frames,
    )
    termination_names = {
        "died": "角色死亡，回合提前结束",
        "step_limit": "达到最大步数",
        "user_quit": "用户关闭界面，回合提前结束",
    }
    print("\nCrafter 运行结果")
    print("=" * 48)
    print(f"终止原因：{termination_names[str(summary['termination'])]}")
    print(f"运行步数：{summary['steps']} / {summary['max_steps']}")
    print(f"累计奖励：{summary['reward']}")
    print(
        f"最终观测：{summary['observation_height']} × "
        f"{summary['observation_width']} 像素"
    )

    achievements = summary["achievements"]
    print(f"\n已解锁成就（{len(achievements)} / {len(ACHIEVEMENT_NAMES)}）：")
    if achievements:
        for name, count in achievements.items():
            label = ACHIEVEMENT_NAMES.get(name, name)
            print(f"  - {label}（{name}）：{count} 次")
    else:
        print("  - 本回合未解锁成就")

    print("\n最终角色状态/物品：")
    for name, count in summary["inventory"].items():
        print(f"  - {name}: {count}")

    print(f"\n本次运行目录：{summary['run_dir']}")
    print(f"逐步详细数据：{summary['steps_json_path']}")
    print(f"逐步表格数据：{summary['steps_csv_path']}")
    print(f"回合汇总统计：{summary['stats_path']}")
    print(f"最终画面：{summary['image_path']}")


if __name__ == "__main__":
    main()
