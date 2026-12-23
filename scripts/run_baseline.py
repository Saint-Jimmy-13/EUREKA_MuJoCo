from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from eureka_mujoco.rl.train_ppo import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Human or Sparse PPO baseline.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to task YAML config (e.g., configs/hopper.yaml).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["human", "sparse"],
        required=True,
        help="Baseline reward type: 'human' or 'sparse'.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Optional override for ppo.total_timesteps (for fast smoke tests).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    if args.timesteps is not None:
        config["ppo"]["total_timesteps"] = args.timesteps
    
    output_dir = (
        Path("runs") / "baselines" / config["task_name"] / args.mode / f"seed_{args.seed}"
    )

    print(
        f"Running {args.mode.upper()} baseline on {config['env_id']} "
        f"(seed={args.seed}, budget={config['ppo']['total_timesteps']:,} steps)..."
    )
    fitness, stats = train(
        task=config["task_name"],
        reward_fn=None,
        seed=args.seed,
        mode=args.mode,
        config=config,
        output_dir=output_dir,
    )

    print("\n--- Baseline Summary ---")
    print(f"Max fitness   : {fitness:.2f}")
    print(f"Final fitness : {stats['final_fitness']:.2f}")
    print(f"Elapsed time  : {stats['elapsed_seconds']:.1f}s")
    print(f"Saved to      : {output_dir / 'metrics.json'}")

if __name__ == "__main__":
    main()