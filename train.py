"""
Training Script for City Pharmaceutical Supply Chain RL
Supports: PPO, SAC, TD3, A2C
"""

import os
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from stable_baselines3 import PPO, SAC, TD3, A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from city_supply_chain_env import CitySupplyChainEnv

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    # Training settings
    'algorithm': 'PPO',  # Options: 'PPO', 'SAC', 'TD3', 'A2C'
    'total_timesteps': 1_600_000,
    'n_envs': 8,
    'seed': 42,
    
    # PPO hyperparameters
    'ppo': {
        'learning_rate': 1e-4,
        'n_steps': 720,
        'batch_size': 144,
        'n_epochs': 10,
        'gamma': 0.995,
        'gae_lambda': 0.95,
        'clip_range': 0.1,
        'ent_coef': 0.01,
        'vf_coef': 0.5,
        'max_grad_norm': 1.0,
    },
    
    # SAC hyperparameters
    'sac': {
        'learning_rate': 3e-4,
        'buffer_size': 100_000,
        'learning_starts': 1000,
        'batch_size': 256,
        'tau': 0.005,
        'gamma': 0.995,
        'ent_coef': 'auto',
    },
    
    # TD3 hyperparameters
    'td3': {
        'learning_rate': 1e-3,
        'buffer_size': 100_000,
        'learning_starts': 1000,
        'batch_size': 256,
        'tau': 0.005,
        'gamma': 0.995,
    },
    
    # A2C hyperparameters
    'a2c': {
        'learning_rate': 7e-4,
        'n_steps': 720,
        'gamma': 0.995,
        'gae_lambda': 0.95,
        'ent_coef': 0.01,
        'vf_coef': 0.5,
        'max_grad_norm': 0.5,
    },
    
    # Network architecture
    'net_arch': {
        'pi': [512, 512, 256],
        'vf': [512, 512, 256],
    },
    
    # Normalization
    'normalize_obs': True,
    'normalize_reward': True,
    'clip_obs': 10.0,
    'clip_reward': 10.0,
}


# =============================================================================
# Environment Creation
# =============================================================================

def make_env(seed: int, rank: int, log_dir: Optional[str] = None):
    """Create a single environment instance."""
    def _init():
        env = CitySupplyChainEnv()
        env.reset(seed=seed + rank)
        if log_dir:
            env = Monitor(env, os.path.join(log_dir, f"env_{rank}"))
        return env
    return _init


def create_training_env(n_envs: int, seed: int, log_dir: str):
    """Create vectorized training environment with normalization."""
    logger.info(f"Creating {n_envs} parallel environments...")
    
    env = SubprocVecEnv([make_env(seed, i, log_dir) for i in range(n_envs)])
    
    env = VecNormalize(
        env,
        norm_obs=CONFIG['normalize_obs'],
        norm_reward=CONFIG['normalize_reward'],
        clip_obs=CONFIG['clip_obs'],
        clip_reward=CONFIG['clip_reward'],
        gamma=CONFIG['ppo']['gamma'],
    )
    
    logger.info(f"[OK] Created {n_envs} parallel environments with normalization")
    return env


# =============================================================================
# Model Creation
# =============================================================================

def create_model(algorithm: str, env, device: str, log_dir: str, seed: int):
    """Create the RL model based on algorithm choice."""
    
    policy_kwargs = dict(
        net_arch=CONFIG['net_arch'],
        activation_fn=nn.ReLU,
    )
    
    algo = algorithm.upper()
    logger.info(f"Creating {algo} model...")
    
    if algo == 'PPO':
        params = CONFIG['ppo']
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=params['learning_rate'],
            n_steps=params['n_steps'],
            batch_size=params['batch_size'],
            n_epochs=params['n_epochs'],
            gamma=params['gamma'],
            gae_lambda=params['gae_lambda'],
            clip_range=params['clip_range'],
            ent_coef=params['ent_coef'],
            vf_coef=params['vf_coef'],
            max_grad_norm=params['max_grad_norm'],
            target_kl=None,  # Disable early stopping
            tensorboard_log=log_dir,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            device=device,
        )
    
    elif algo == 'SAC':
        params = CONFIG['sac']
        # SAC doesn't support SubprocVecEnv, need single env
        logger.warning("SAC works best with single environment. Using n_envs=1")
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=params['learning_rate'],
            buffer_size=params['buffer_size'],
            learning_starts=params['learning_starts'],
            batch_size=params['batch_size'],
            tau=params['tau'],
            gamma=params['gamma'],
            ent_coef=params['ent_coef'],
            tensorboard_log=log_dir,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            device=device,
        )
    
    elif algo == 'TD3':
        params = CONFIG['td3']
        logger.warning("TD3 works best with single environment. Using n_envs=1")
        model = TD3(
            "MlpPolicy",
            env,
            learning_rate=params['learning_rate'],
            buffer_size=params['buffer_size'],
            learning_starts=params['learning_starts'],
            batch_size=params['batch_size'],
            tau=params['tau'],
            gamma=params['gamma'],
            tensorboard_log=log_dir,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            device=device,
        )
    
    elif algo == 'A2C':
        params = CONFIG['a2c']
        model = A2C(
            "MlpPolicy",
            env,
            learning_rate=params['learning_rate'],
            n_steps=params['n_steps'],
            gamma=params['gamma'],
            gae_lambda=params['gae_lambda'],
            ent_coef=params['ent_coef'],
            vf_coef=params['vf_coef'],
            max_grad_norm=params['max_grad_norm'],
            tensorboard_log=log_dir,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            device=device,
        )
    
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Choose from: PPO, SAC, TD3, A2C")
    
    logger.info(f"[OK] {algo} model created on device: {device}")
    return model


# =============================================================================
# Progress Callback
# =============================================================================

class ProgressCallback(BaseCallback):
    """Callback for progress bar and logging."""
    
    def __init__(self, total_timesteps: int):
        super().__init__()
        self.pbar = tqdm(total=total_timesteps, desc="Training", unit="steps")
        self.total_timesteps = total_timesteps
        self.last_timesteps = 0
    
    def _on_step(self):
        current = self.model.num_timesteps
        delta = current - self.last_timesteps
        if delta > 0:
            self.pbar.update(delta)
            self.last_timesteps = current
        return True
    
    def _on_training_end(self):
        self.pbar.close()
        logger.info(f"Training ended at {self.model.num_timesteps:,} timesteps")


# =============================================================================
# Main Training Function
# =============================================================================

def train(
    algorithm: str = None,
    total_timesteps: int = None,
    n_envs: int = None,
    seed: int = None,
):
    """
    Main training function.
    
    Args:
        algorithm: RL algorithm ('PPO', 'SAC', 'TD3', 'A2C')
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        seed: Random seed
    """
    # Use config defaults if not specified
    algorithm = algorithm or CONFIG['algorithm']
    total_timesteps = total_timesteps or CONFIG['total_timesteps']
    n_envs = n_envs or CONFIG['n_envs']
    seed = seed or CONFIG['seed']
    
    # For off-policy algorithms, use single environment
    if algorithm.upper() in ['SAC', 'TD3']:
        n_envs = 1
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create directories
    log_dir = f"logs/{algorithm.lower()}_{timestamp}"
    model_dir = "models"
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    
    # Print header
    logger.info("=" * 70)
    logger.info("CITY PHARMACEUTICAL SUPPLY CHAIN RL TRAINING")
    logger.info("=" * 70)
    logger.info(f"Algorithm: {algorithm.upper()}")
    logger.info(f"Total timesteps: {total_timesteps:,}")
    logger.info(f"Parallel environments: {n_envs}")
    logger.info(f"Seed: {seed}")
    logger.info(f"Timestamp: {timestamp}")
    
    # Check GPU
    if torch.cuda.is_available():
        device = 'cuda'
        logger.info(f"[GPU] {torch.cuda.get_device_name(0)}")
        logger.info(f"[GPU] CUDA {torch.version.cuda}, Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = 'cpu'
        logger.info("[CPU] CUDA not available, using CPU")
    
    # Create environment
    env = create_training_env(n_envs, seed, log_dir)
    
    # Create model
    model = create_model(algorithm, env, device, log_dir, seed)
    
    # Train
    logger.info("=" * 70)
    logger.info("Starting training...")
    logger.info(f"Expected duration: ~{total_timesteps / 100_000 * 1.6:.0f} minutes")
    logger.info("=" * 70)
    
    callback = ProgressCallback(total_timesteps)
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=10,
            tb_log_name=algorithm.upper(),
            reset_num_timesteps=True,
        )
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
    finally:
        callback.pbar.close()
    
    # Save model
    model_path = f"{model_dir}/{algorithm.lower()}_final_{timestamp}"
    model.save(model_path)
    logger.info(f"[OK] Model saved to {model_path}.zip")
    
    # Save normalization stats
    if hasattr(env, 'save'):
        norm_path = f"{model_dir}/vec_normalize_{timestamp}.pkl"
        env.save(norm_path)
        logger.info(f"[OK] Normalization stats saved to {norm_path}")
    
    # Cleanup
    env.close()
    
    logger.info("=" * 70)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"Model: {model_path}.zip")
    logger.info(f"Logs: {log_dir}")
    logger.info("=" * 70)
    
    return model_path


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train RL agent for supply chain optimization")
    parser.add_argument('--algorithm', '-a', type=str, default='PPO',
                        choices=['PPO', 'SAC', 'TD3', 'A2C'],
                        help='RL algorithm to use (default: PPO)')
    parser.add_argument('--timesteps', '-t', type=int, default=1_600_000,
                        help='Total training timesteps (default: 1,600,000)')
    parser.add_argument('--envs', '-e', type=int, default=8,
                        help='Number of parallel environments (default: 8)')
    parser.add_argument('--seed', '-s', type=int, default=42,
                        help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    train(
        algorithm=args.algorithm,
        total_timesteps=args.timesteps,
        n_envs=args.envs,
        seed=args.seed,
    )
