"""Callback utilities for training."""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy


class TrainingCallback(BaseCallback):
    """Callback for logging training progress with progress bar support."""
    
    def __init__(self, pbar=None, log_freq: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.pbar = pbar
        self.log_freq = log_freq
        self.episode_count = 0
        self.rewards = []
        
    def _on_step(self) -> bool:
        if self.pbar is not None:
            self.pbar.update(1)
        
        # Check for completed episodes
        for info in self.locals.get("infos", []):
            if "episode" in info:
                reward = info["episode"]["r"]
                self.rewards.append(reward)
                self.episode_count += 1
                
                if self.episode_count % self.log_freq == 0 and self.verbose:
                    avg = np.mean(self.rewards[-100:]) if self.rewards else 0
                    if self.pbar:
                        self.pbar.write(f"Episode {self.episode_count}: reward={reward:.1f}, avg100={avg:.1f}")
        
        return True


class EarlyStoppingCallback(BaseCallback):
    """Stop training when performance plateaus."""
    
    def __init__(self, check_freq: int = 50000, patience: int = 10, min_delta: float = 0.01, verbose: int = 0):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.patience = patience
        self.min_delta = min_delta
        self.best_reward = -np.inf
        self.no_improvement = 0
    
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            mean_reward, _ = evaluate_policy(
                self.model, self.training_env, n_eval_episodes=10, deterministic=True
            )
            
            if mean_reward > self.best_reward + self.min_delta:
                self.best_reward = mean_reward
                self.no_improvement = 0
            else:
                self.no_improvement += 1
                if self.no_improvement >= self.patience:
                    print(f"\nEarly stopping at {self.num_timesteps} steps")
                    return False
        
        return True
