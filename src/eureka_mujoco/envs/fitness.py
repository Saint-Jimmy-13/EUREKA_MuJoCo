from __future__ import annotations

import gymnasium as gym
import numpy as np

SUPPORTED_TASKS = {"hopper", "lunar_lander"}

class FitnessInfoWrapper(gym.Wrapper):
    """Records raw, unnormalized ground-truth task metrics into `info`.

    Must sit *below* `VecNormalize` so metrics are never distorted by
    observation or reward normalization.
    """

    def __init__(self, env: gym.Env, task_name: str) -> None:
        super().__init__(env)
        if task_name not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported task '{task_name}'. Expected one of {sorted(SUPPORTED_TASKS)}."
            )
        self.task_name = task_name
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["default_reward"] = float(reward)

        if self.task_name == "hopper":
            # Summing x_velocity * dt over an episode equals exact (x_end - x_start)
            dt = float(self.env.unwrapped.dt)
            info["step_displacement"] = float(info["x_velocity"]) * dt

        elif self.task_name == "lunar_lander":
            unwrapped = self.env.unwrapped
            crashed = bool(unwrapped.game_over or abs(float(obs[0])) >= 1.0)
            landed = bool((not unwrapped.lander.awake) and (not crashed))
            # Landing pad flags are located at x = -0.2 and x = +0.2
            landed_on_pad = bool(landed and abs(float(obs[0])) <= 0.2)
            info["crashed"] = crashed
            info["landed"] = landed
            info["landed_on_pad"] = landed_on_pad
        
        return obs, reward, terminated, truncated, info

class SparseRewardWrapper(gym.Wrapper):
    """Replaces the default shaped reward with the unshaped sparse task reward.

    Assumes `FitnessInfoWrapper` is already wrapped underneath it.
    """

    def __init__(self, env: gym.Env, task_name: str) -> None:
        super().__init__(env)
        if task_name not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported task '{task_name}'. Expected one of {sorted(SUPPORTED_TASKS)}."
            )
        self.task_name = task_name

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        if self.task_name == "hopper":
            sparse_reward = float(info["step_displacement"])
        elif self.task_name == "lunar_lander":
            if info["landed"]:
                sparse_reward = 100.0
            elif info["crashed"]:
                sparse_reward = -100.0
            else:
                sparse_reward = 0.0
        else:
            raise ValueError(f"Unsupported task '{self.task_name}'.")

        return obs, sparse_reward, terminated, truncated, info

def evaluate_policy_fitness(
    model,
    eval_env,
    task_name: str,
    n_episodes: int = 10,
) -> dict[str, float]:
    """Evaluates a policy deterministically using the ground-truth fitness F.

    Expects `eval_env` to be a 1-env SB3 VecEnv wrapping `FitnessInfoWrapper`.
    """
    if task_name not in SUPPORTED_TASKS:
        raise ValueError(
            f"Unsupported task '{task_name}'. Expected one of {sorted(SUPPORTED_TASKS)}."
        )
    if getattr(eval_env, "num_envs", None) != 1:
        raise ValueError("eval_env must be a 1-env SB3 VecEnv (num_envs == 1).")

    fitness_scores: list[float] = []
    ep_lengths: list[int] = []
    default_returns: list[float] = []
    landed_flags: list[float] = []
    landed_on_pad_flags: list[float] = []

    for _ in range(n_episodes):
        obs = eval_env.reset()
        done = False
        ep_len = 0
        ep_default_return = 0.0
        ep_displacement = 0.0
        last_info: dict = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = eval_env.step(action)
            done = bool(dones[0])
            last_info = infos[0]
            ep_len += 1
            ep_default_return += float(last_info["default_reward"])

            if task_name == "hopper":
                ep_displacement += float(last_info["step_displacement"])

        ep_lengths.append(ep_len)
        default_returns.append(ep_default_return)

        if task_name == "hopper":
            fitness_scores.append(ep_displacement)
        elif task_name == "lunar_lander":
            fitness_scores.append(ep_default_return)
            landed_flags.append(float(last_info["landed"]))
            landed_on_pad_flags.append(float(last_info["landed_on_pad"]))

    metrics: dict[str, float] = {
        "mean_fitness": float(np.mean(fitness_scores)),
        "std_fitness": float(np.std(fitness_scores)),
        "mean_ep_length": float(np.mean(ep_lengths)),
        "mean_default_return": float(np.mean(default_returns)),
    }
    if task_name == "lunar_lander":
        metrics["landed_rate"] = float(np.mean(landed_flags))
        metrics["landed_on_pad_rate"] = float(np.mean(landed_on_pad_flags))

    return metrics