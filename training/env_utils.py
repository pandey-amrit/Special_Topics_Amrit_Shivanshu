"""Environment utilities for parallel training."""

import os
import logging
from typing import Callable, Optional

from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from city_supply_chain_env import CitySupplyChainEnv

logger = logging.getLogger(__name__)


def make_env(rank: int, seed: int = 0, monitor_dir: Optional[str] = None) -> Callable:
    """Create a single environment factory."""
    def _init():
        env = CitySupplyChainEnv(seed=seed + rank)
        if monitor_dir:
            os.makedirs(monitor_dir, exist_ok=True)
            env = Monitor(env, os.path.join(monitor_dir, f"env_{rank}"))
        return env
    return _init


def create_vec_env(
    n_envs: int = 8,
    seed: int = 0,
    normalize: bool = True,
    clip_obs: float = 10.0,
    clip_reward: float = 10.0,
    gamma: float = 0.995,
    monitor_dir: Optional[str] = None,
) -> VecNormalize:
    """Create parallel vectorized environments with normalization."""
    
    logger.info(f"Creating {n_envs} parallel environments...")
    
    if n_envs == 1:
        env = DummyVecEnv([make_env(0, seed, monitor_dir)])
    else:
        env = SubprocVecEnv([make_env(i, seed, monitor_dir) for i in range(n_envs)])
    
    if normalize:
        env = VecNormalize(
            env, training=True, norm_obs=True, norm_reward=True,
            clip_obs=clip_obs, clip_reward=clip_reward, gamma=gamma
        )
        logger.info("Applied observation and reward normalization")
    
    return env
