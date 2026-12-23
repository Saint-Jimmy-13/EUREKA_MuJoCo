from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from eureka_mujoco.envs.fitness import FitnessInfoWrapper, SparseRewardWrapper

# reward_fn(obs, action, next_obs, terminated) -> (total_reward, {"term": value})
RewardFn = Callable[
    [np.ndarray, Any, np.ndarray, bool],
    tuple[float, dict[str, float]],
]


class CustomRewardWrapper(gym.Wrapper):
    """Wraps an env with a custom (e.g., LLM-generated) reward function.

    Passes raw (unnormalized) `(obs, action, next_obs, terminated)` to `reward_fn`
    and stores the returned component dict in `info["reward_components"]` so
    PPO callbacks can log them for EUREKA Reward Reflection.
    """

    def __init__(self, env: gym.Env, reward_fn: RewardFn) -> None:
        super().__init__(env)
        self.reward_fn = reward_fn
        self._last_obs: np.ndarray | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = np.array(obs, copy=True)
        return obs, info
    
    def step(self, action):
        if self._last_obs is None:
            raise RuntimeError("Environment must be reset before calling step().")

        prev_obs = self._last_obs
        next_obs, _, terminated, truncated, info = self.env.step(action)
        next_obs_copy = np.array(next_obs, copy=True)

        # Normalize action copy so LLM code cannot mutate env state or buffers
        if isinstance(action, np.ndarray):
            action_arg: Any = action.copy()
        elif isinstance(action, np.integer):
            action_arg = int(action)
        else:
            action_arg = action
        
        total_reward, raw_components = self.reward_fn(
            prev_obs.copy(), action_arg, next_obs_copy.copy(), bool(terminated)
        )
        self._last_obs = next_obs_copy

        total_reward_f = float(total_reward)
        components = {str(k): float(v) for k, v in raw_components.items()}

        info = dict(info)
        info["reward_components"] = components
        return next_obs, total_reward_f, terminated, truncated, info


def make_env(
    env_id: str,
    task_name: str,
    mode: str = "human",
    seed: int = 0,
    rank: int = 0,
    reward_fn: RewardFn | None = None,
) -> Callable[[], gym.Env]:
    """Returns a factory that builds one seeded env with the full wrapper stack."""

    def _init() -> gym.Env:
        env = gym.make(env_id)
        env = FitnessInfoWrapper(env, task_name)

        if mode == "sparse":
            env = SparseRewardWrapper(env, task_name)
        elif mode == "custom":
            if reward_fn is None:
                raise ValueError("reward_fn must be provided when mode='custom'.")
            env = CustomRewardWrapper(env, reward_fn)
        elif mode != "human":
            raise ValueError(
                f"Unknown mode '{mode}'. Expected 'human', 'sparse', or 'custom'"
            )
        
        env = Monitor(env)
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env

    return _init


def build_vec_envs(
    config: dict[str, Any],
    mode: str = "human",
    seed: int = 0,
    reward_fn: RewardFn | None = None,
) -> tuple[VecNormalize, VecNormalize]:
    """Builds parallel training VecEnv and deterministic 1-env evaluation VecEnv."""
    env_id = str(config["env_id"])
    task_name = str(config["task_name"])
    ppo_cfg = config["ppo"]

    n_envs = int(ppo_cfg["n_envs"])
    norm_obs = bool(ppo_cfg["normalize_obs"])
    norm_reward = bool(ppo_cfg["normalize_reward"])
    gamma = float(ppo_cfg["gamma"])

    train_fns = [
        make_env(env_id, task_name, mode=mode, seed=seed, rank=i, reward_fn=reward_fn)
        for i in range(n_envs)
    ]
    raw_train_env = SubprocVecEnv(train_fns) if n_envs > 1 else DummyVecEnv(train_fns)
    train_env = VecNormalize(
        raw_train_env,
        training=True,
        norm_obs=norm_obs,
        norm_reward=norm_reward,
        gamma=gamma,
    )

    # Eval env always uses mode="human" (fitness F only reads FitnessInfoWrapper keys)
    raw_eval_env = DummyVecEnv(
        [make_env(env_id, task_name, mode="human", seed=seed + 10_000, rank=0)]
    )
    eval_env = VecNormalize(
        raw_eval_env,
        training=False,
        norm_obs=norm_obs,
        norm_reward=False,
        gamma=gamma
    )
    return train_env, eval_env