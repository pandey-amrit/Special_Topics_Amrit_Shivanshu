"""
Test trained RL model on the supply chain environment.
"""

import argparse
import numpy as np
from pathlib import Path

from stable_baselines3 import PPO, SAC, TD3, A2C
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from city_supply_chain_env import CitySupplyChainEnv


def load_model(model_path: str, algorithm: str = 'PPO'):
    """Load a trained model."""
    algo_map = {
        'PPO': PPO,
        'SAC': SAC,
        'TD3': TD3,
        'A2C': A2C,
    }
    
    algo = algorithm.upper()
    if algo not in algo_map:
        raise ValueError(f"Unknown algorithm: {algo}")
    
    return algo_map[algo].load(model_path)


def test_model(
    model_path: str,
    vec_norm_path: str = None,
    algorithm: str = 'PPO',
    n_episodes: int = 10,
    deterministic: bool = True,
):
    """
    Test a trained model for multiple episodes.
    
    Args:
        model_path: Path to saved model (.zip)
        vec_norm_path: Path to VecNormalize stats (.pkl)
        algorithm: Algorithm used (PPO, SAC, TD3, A2C)
        n_episodes: Number of test episodes
        deterministic: Use deterministic actions
    """
    print("=" * 70)
    print("TESTING TRAINED MODEL")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Algorithm: {algorithm}")
    print(f"Episodes: {n_episodes}")
    print()
    
    # Load model
    print("Loading model...")
    model = load_model(model_path, algorithm)
    print("[OK] Model loaded")
    
    # Create environment
    print("Creating test environment...")
    env = DummyVecEnv([lambda: CitySupplyChainEnv()])
    
    # Load normalization if available
    if vec_norm_path and Path(vec_norm_path).exists():
        env = VecNormalize.load(vec_norm_path, env)
        env.training = False
        env.norm_reward = False
        print("[OK] Loaded normalization stats")
    
    print("[OK] Environment ready")
    print()
    
    # Run test episodes
    print("=" * 70)
    print("RUNNING TEST EPISODES")
    print("=" * 70)
    
    results = {
        'rewards': [],
        'service_levels': [],
        'stockouts': [],
        'steps': [],
    }
    
    for ep in range(n_episodes):
        obs = env.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, info = env.step(action)
            total_reward += reward[0]
            steps += 1
            
            if done[0]:
                service_level = info[0].get('service_level', 0.0)
                stockouts = info[0].get('unmet_demand', 0.0)
                
                results['rewards'].append(total_reward)
                results['service_levels'].append(service_level)
                results['stockouts'].append(stockouts)
                results['steps'].append(steps)
                
                print(f"\nEpisode {ep + 1}/{n_episodes}:")
                print(f"  Reward:        {total_reward:>12.2f}")
                print(f"  Service Level: {service_level:>12.2%}")
                print(f"  Stockouts:     {stockouts:>12.0f}")
                print(f"  Steps:         {steps:>12d}")
                break
    
    env.close()
    
    # Print summary
    print()
    print("=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Episodes: {n_episodes}")
    print()
    print("Rewards:")
    print(f"  Mean: {np.mean(results['rewards']):>12.2f}")
    print(f"  Std:  {np.std(results['rewards']):>12.2f}")
    print(f"  Min:  {np.min(results['rewards']):>12.2f}")
    print(f"  Max:  {np.max(results['rewards']):>12.2f}")
    print()
    print("Service Level:")
    print(f"  Mean: {np.mean(results['service_levels']):>12.2%}")
    print(f"  Std:  {np.std(results['service_levels']):>12.2%}")
    print(f"  Min:  {np.min(results['service_levels']):>12.2%}")
    print(f"  Max:  {np.max(results['service_levels']):>12.2%}")
    print()
    print("Stockouts:")
    print(f"  Mean: {np.mean(results['stockouts']):>12.1f}")
    print(f"  Std:  {np.std(results['stockouts']):>12.1f}")
    print(f"  Min:  {np.min(results['stockouts']):>12.1f}")
    print(f"  Max:  {np.max(results['stockouts']):>12.1f}")
    print("=" * 70)
    
    return results


def find_latest_model(model_dir: str = "models", algorithm: str = None):
    """Find the latest trained model."""
    model_path = Path(model_dir)
    
    if algorithm:
        pattern = f"{algorithm.lower()}_final_*.zip"
    else:
        pattern = "*_final_*.zip"
    
    models = list(model_path.glob(pattern))
    
    if not models:
        # Try legacy PPO naming
        models = list(model_path.glob("ppo_final_*.zip"))
    
    if not models:
        raise FileNotFoundError(f"No models found in {model_dir}")
    
    # Sort by modification time
    latest = max(models, key=lambda p: p.stat().st_mtime)
    return str(latest)


def find_vec_normalize(model_path: str):
    """Find matching VecNormalize file for a model."""
    # Extract timestamp from model path
    model_name = Path(model_path).stem
    parts = model_name.split('_')
    
    if len(parts) >= 2:
        timestamp = '_'.join(parts[-2:])  # e.g., "20251203_074502"
        norm_path = Path(model_path).parent / f"vec_normalize_{timestamp}.pkl"
        if norm_path.exists():
            return str(norm_path)
    
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test trained RL model")
    parser.add_argument('--model', '-m', type=str, default=None,
                        help='Path to model file (default: latest in models/)')
    parser.add_argument('--algorithm', '-a', type=str, default='PPO',
                        choices=['PPO', 'SAC', 'TD3', 'A2C'],
                        help='Algorithm used (default: PPO)')
    parser.add_argument('--episodes', '-e', type=int, default=10,
                        help='Number of test episodes (default: 10)')
    parser.add_argument('--stochastic', action='store_true',
                        help='Use stochastic actions instead of deterministic')
    
    args = parser.parse_args()
    
    # Find model
    if args.model:
        model_path = args.model
    else:
        model_path = find_latest_model(algorithm=args.algorithm)
        print(f"Using latest model: {model_path}")
    
    # Find normalization
    vec_norm_path = find_vec_normalize(model_path)
    
    # Run test
    test_model(
        model_path=model_path,
        vec_norm_path=vec_norm_path,
        algorithm=args.algorithm,
        n_episodes=args.episodes,
        deterministic=not args.stochastic,
    )
