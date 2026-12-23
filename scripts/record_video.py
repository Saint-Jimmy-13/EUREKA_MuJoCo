from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import imageio
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from eureka_mujoco.envs.fitness import FitnessInfoWrapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render an MP4 rollout video from best_model.zip + best_vecnormalize.pkl."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to task YAML config (e.g., configs/lunar_lander.yaml).",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Run directory containing best_model.zip (and optional best_vecnormalize.pkl).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .mp4 path (defaults to <run-dir>/rollout.mp4).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of deterministic episodes to record.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Evaluation seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    env_id = str(config["env_id"])
    task_name = str(config["task_name"])
    run_dir = Path(args.run_dir)
    model_path = run_dir / "best_model.zip"
    vecnorm_path = run_dir / "best_vecnormalize.pkl"
    output_path = Path(args.output) if args.output else run_dir / "rollout.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    def _make_render_env() -> gym.Env:
        env = gym.make(env_id, render_mode="rgb_array")
        env = FitnessInfoWrapper(env, task_name)
        env.reset(seed=args.seed)
        return env

    dummy_env = DummyVecEnv([_make_render_env])
    if vecnorm_path.exists():
        eval_env = VecNormalize.load(str(vecnorm_path), dummy_env)
        eval_env.training = False
        eval_env.norm_reward = False
    else:
        eval_env = dummy_env

    model = PPO.load(str(model_path), device="cpu")

    # Keep playback real-time and <= 62.5 fps (Hopper native fps is 125)
    raw_env = dummy_env.envs[0]
    native_fps = int(raw_env.metadata.get("render_fps", 30))
    stride = max(1, round(native_fps / 60))
    out_fps = native_fps / stride

    frames = []
    try:
        for ep in range(args.episodes):
            obs = eval_env.reset()
            done = False
            step = 0
            ep_default_return = 0.0
            ep_displacement = 0.0
            last_info = {}

            frame = raw_env.render()
            if frame is not None:
                frames.append(frame)

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = eval_env.step(action)
                done = bool(dones[0])
                last_info = infos[0]
                step += 1

                ep_default_return += float(last_info["default_reward"])
                if task_name == "hopper":
                    ep_displacement += float(last_info["step_displacement"])

                if step % stride == 0 or done:
                    frame = raw_env.render()
                    if frame is not None:
                        frames.append(frame)

            if task_name == "hopper":
                print(f"Episode {ep + 1}: fitness={ep_displacement:.2f} m | len={step}")
            else:
                print(
                    f"Episode {ep + 1}: fitness={ep_default_return:.2f} | "
                    f"len={step} | pad_land={last_info.get('landed_on_pad', False)}"
                )
    finally:
        eval_env.close()

    # macro_block_size=1 avoids padding warnings on 600x400 LunarLander frames
    with imageio.get_writer(
        str(output_path), fps=out_fps, codec="libx264", macro_block_size=1
    ) as writer:
        for frame in frames:
            writer.append_data(frame)

    print(f"Saved {len(frames)} frames ({out_fps:.1f} fps) -> {output_path}")


if __name__ == "__main__":
    main()