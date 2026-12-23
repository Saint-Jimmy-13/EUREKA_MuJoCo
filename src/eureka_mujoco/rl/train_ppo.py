from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization

from eureka_mujoco.envs.fitness import evaluate_policy_fitness
from eureka_mujoco.envs.make_env import RewardFn, build_vec_envs

TASK_TO_CONFIG = {
    "hopper": "hopper.yaml",
    "Hopper-v5": "hopper.yaml",
    "lunar_lander": "lunar_lander.yaml",
    "LunarLander-v3": "lunar_lander.yaml",
}


def load_task_config(task: str) -> dict[str, Any]:
    """Loads the YAML config for a task name or Gymnasium env_id."""
    if task not in TASK_TO_CONFIG:
        raise ValueError(
            f"Unknown task '{task}'. Expected one of {sorted(TASK_TO_CONFIG)}."
        )
    repo_root = Path(__file__).resolve().parents[3]
    cfg_path = repo_root / "configs" / TASK_TO_CONFIG[task]
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class CheckpointEvalCallback(BaseCallback):
    """Evaluates policy fitness F and logs reward component stats at N checkpoints."""

    def __init__(
        self,
        eval_env: VecNormalize,
        task_name: str,
        total_timesteps: int,
        n_checkpoints: int,
        n_eval_episodes: int,
        output_dir: Path | None = None,
        save_best: bool = True,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.task_name = task_name
        self.n_eval_episodes = n_eval_episodes
        self.output_dir = output_dir
        self.save_best = save_best

        self.checkpoint_steps = [
            int(round(total_timesteps * (i + 1) / n_checkpoints))
            for i in range(n_checkpoints)
        ]
        self._next_idx = 0
        self.history: list[dict[str, Any]] = []
        self.best_fitness = float("-inf")

        # Accumulators for custom reward components between checkpoints
        self._comp_sums: dict[str, float] = defaultdict(float)
        self._comp_counts: dict[str, int] = defaultdict(int)

    def _on_step(self) -> bool:
        # Accumulate per-step reward components if using CustomRewardWrapper
        for info in self.locals.get("infos", []):
            components = info.get("reward_components")
            if components:
                for key, val in components.items():
                    self._comp_sums[key] += float(val)
                    self._comp_counts[key] += 1
        
        if (
            self._next_idx < len(self.checkpoint_steps)
            and self.num_timesteps >= self.checkpoint_steps[self._next_idx]
        ):
            self._evaluate_checkpoint()
            self._next_idx += 1
        return True

    def _evaluate_checkpoint(self) -> None:
        sync_envs_normalization(self.training_env, self.eval_env)
        metrics = evaluate_policy_fitness(
            model=self.model,
            eval_env=self.eval_env,
            task_name=self.task_name,
            n_episodes=self.n_eval_episodes,
        )

        # Snapshot mean of each reward component over the interval since last ckpt
        comp_means = {
            k: self._comp_sums[k] / self._comp_counts[k]
            for k in sorted(self._comp_sums)
            if self._comp_counts[k] > 0
        }
        self._comp_sums.clear()
        self._comp_counts.clear()

        record: dict[str, Any] = {
            "timestep": int(self.num_timesteps),
            **metrics,
            "reward_components": comp_means,
        }
        self.history.append(record)

        if metrics["mean_fitness"] > self.best_fitness:
            self.best_fitness = metrics["mean_fitness"]
            if self.save_best and self.output_dir is not None:
                self.model.save(self.output_dir / "best_model.zip")
                self.training_env.save(str(self.output_dir / "best_vecnormalize.pkl"))
            
        if self.verbose > 0:
            extra = ""
            if "landed_on_pad_rate" in metrics:
                extra = f" | pad_land={metrics['landed_on_pad_rate']:.0%}"
            print(
                f"  [ckpt {len(self.history):2d}/{len(self.checkpoint_steps)} | "
                f"step {self.num_timesteps:7,d}] "
                f"fitness={metrics['mean_fitness']:8.2f} ± {metrics['std_fitness']:5.2f} | "
                f"ep_len={metrics['mean_ep_length']:6.1f}{extra}",
                flush=True,
            )


def _summarize_components(history: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregates per-checkpoint reward components for EUREKA Reward Reflection."""
    all_keys: list[str] = sorted(
        {k for ckpt in history for k in ckpt.get("reward_components", {})}
    )
    summary: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        vals = [
            float(ckpt["reward_components"][k])
            for ckpt in history
            if k in ckpt.get("reward_components", {})
        ]
        summary[k] = {
            "values": vals,
            "max": float(max(vals)),
            "mean": float(np.mean(vals)),
            "min": float(min(vals)),
        }
    return summary


def train(
    task: str,
    reward_fn: RewardFn | None,
    seed: int = 0,
    *,
    mode: str | None = None,
    config: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
    save_model: bool = True,
    verbose: int = 1,
) -> tuple[float, dict[str, Any]]:
    """
    - Pass `reward_fn` (callable) for EUREKA candidates (auto-sets mode='custom').
    - Pass `reward_fn=None` with `mode='human'` or `mode='sparse'` for baselines.
    """
    cfg = config if config is not None else load_task_config(task)
    resolved_mode = mode if mode is not None else ("custom" if reward_fn is not None else "human")

    out_path = (
        Path(output_dir)
        if output_dir is not None
        else Path("runs") / cfg["task_name"] / resolved_mode / f"seed_{seed}"
    )
    out_path.mkdir(parents=True, exist_ok=True)

    ppo_cfg = cfg["ppo"]
    eval_cfg = cfg["eval"]
    total_timesteps = int(ppo_cfg["total_timesteps"])

    train_env, eval_env = build_vec_envs(
        config=cfg,
        mode=resolved_mode,
        seed=seed,
        reward_fn=reward_fn,
    )

    start_time = time.perf_counter()
    try:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=float(ppo_cfg["learning_rate"]),
            n_steps=int(ppo_cfg["n_steps"]),
            batch_size=int(ppo_cfg["batch_size"]),
            n_epochs=int(ppo_cfg["n_epochs"]),
            gamma=float(ppo_cfg["gamma"]),
            gae_lambda=float(ppo_cfg["gae_lambda"]),
            clip_range=float(ppo_cfg["clip_range"]),
            ent_coef=float(ppo_cfg["ent_coef"]),
            device=str(ppo_cfg["device"]),
            seed=seed,
            verbose=0,
        )

        callback = CheckpointEvalCallback(
            eval_env=eval_env,
            task_name=str(cfg["task_name"]),
            total_timesteps=total_timesteps,
            n_checkpoints=int(eval_cfg["n_checkpoints"]),
            n_eval_episodes=int(eval_cfg["n_eval_episodes"]),
            output_dir=out_path,
            save_best=save_model,
            verbose=verbose,
        )

        model.learn(total_timesteps=total_timesteps, callback=callback)
    finally:
        train_env.close()
        eval_env.close()
    
    elapsed_sec = time.perf_counter() - start_time
    fitness_traj = [float(c["mean_fitness"]) for c in callback.history]
    ep_len_traj = [float(c["mean_ep_length"]) for c in callback.history]
    max_fitness = float(max(fitness_traj)) if fitness_traj else float("-inf")

    stats: dict[str, Any] = {
        "task_name": cfg["task_name"],
        "env_id": cfg["env_id"],
        "mode": resolved_mode,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "elapsed_seconds": round(elapsed_sec, 2),
        "max_fitness": max_fitness,
        "final_fitness": float(fitness_traj[-1]) if fitness_traj else float("-inf"),
        "mean_fitness": float(np.mean(fitness_traj)) if fitness_traj else float("-inf"),
        "min_fitness": float(min(fitness_traj)) if fitness_traj else float("-inf"),
        "fitness_trajectory": fitness_traj,
        "ep_length_trajectory": ep_len_traj,
        "reward_components": _summarize_components(callback.history),
        "checkpoints": callback.history,
    }

    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    
    return max_fitness, stats