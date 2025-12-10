"""
Visualize training results from TensorBoard logs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing import event_accumulator

# Style settings
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11


def load_tensorboard_data(log_dir: Path):
    """Load data from TensorBoard event files."""
    print(f"Loading TensorBoard logs from: {log_dir}")
    
    # Find event files
    event_files = list(log_dir.glob("**/events.out.tfevents.*"))
    
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found in {log_dir}")
    
    print(f"Found {len(event_files)} event file(s)")
    
    # Load the most recent
    event_file = sorted(event_files)[-1]
    print(f"Loading: {event_file.name}")
    
    ea = event_accumulator.EventAccumulator(str(event_file.parent))
    ea.Reload()
    
    return ea


def extract_metrics(ea) -> dict:
    """Extract metrics from event accumulator."""
    metrics = {}
    
    for tag in ea.Tags()['scalars']:
        data = ea.Scalars(tag)
        metrics[tag] = {
            'steps': [s.step for s in data],
            'values': [s.value for s in data],
        }
    
    return metrics


def plot_training_metrics(log_dir: Path, output_path: str = "training_results.png"):
    """Create training visualization plots."""
    ea = load_tensorboard_data(log_dir)
    metrics = extract_metrics(ea)
    
    print(f"\nAvailable metrics: {len(metrics)}")
    for tag in metrics:
        print(f"  - {tag}")
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Training Results', fontsize=16, fontweight='bold')
    
    # 1. Episode Reward
    if 'rollout/ep_rew_mean' in metrics:
        ax = axes[0, 0]
        data = metrics['rollout/ep_rew_mean']
        ax.plot(data['steps'], data['values'], 'b-', alpha=0.5, linewidth=1)
        
        if len(data['values']) > 10:
            ma = pd.Series(data['values']).rolling(window=10, min_periods=1).mean()
            ax.plot(data['steps'], ma, 'r-', linewidth=2.5, label='MA-10')
            ax.legend()
        
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Mean Episode Reward')
        ax.set_title('Episode Rewards', fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # 2. Episode Length
    if 'rollout/ep_len_mean' in metrics:
        ax = axes[0, 1]
        data = metrics['rollout/ep_len_mean']
        ax.plot(data['steps'], data['values'], 'g-', linewidth=2)
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Mean Episode Length')
        ax.set_title('Episode Length', fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # 3. Learning Rate
    if 'train/learning_rate' in metrics:
        ax = axes[1, 0]
        data = metrics['train/learning_rate']
        ax.plot(data['steps'], data['values'], 'purple', linewidth=2)
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule', fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
    
    # 4. Loss
    if 'train/policy_gradient_loss' in metrics:
        ax = axes[1, 1]
        data = metrics['train/policy_gradient_loss']
        ax.plot(data['steps'], data['values'], 'orange', alpha=0.5, linewidth=1)
        
        if len(data['values']) > 10:
            ma = pd.Series(data['values']).rolling(window=10, min_periods=1).mean()
            ax.plot(data['steps'], ma, 'darkorange', linewidth=2.5, label='MA-10')
            ax.legend()
        
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Policy Loss')
        ax.set_title('Policy Gradient Loss', fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n[OK] Saved plot to: {output_path}")
    plt.close()


def print_summary(log_dir: Path):
    """Print training summary statistics."""
    ea = load_tensorboard_data(log_dir)
    
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    
    if 'rollout/ep_rew_mean' in ea.Tags()['scalars']:
        rewards = ea.Scalars('rollout/ep_rew_mean')
        values = [s.value for s in rewards]
        steps = [s.step for s in rewards]
        
        print(f"\nEpisode Rewards:")
        print(f"  Total updates:  {len(values)}")
        print(f"  Final timestep: {steps[-1]:,}")
        print(f"  Initial reward: {values[0]:.2f}")
        print(f"  Final reward:   {values[-1]:.2f}")
        print(f"  Best reward:    {max(values):.2f}")
        print(f"  Improvement:    {values[-1] - values[0]:+.2f}")
    
    if 'rollout/ep_len_mean' in ea.Tags()['scalars']:
        lengths = ea.Scalars('rollout/ep_len_mean')
        values = [s.value for s in lengths]
        print(f"\nEpisode Length:")
        print(f"  Mean: {np.mean(values):.1f} steps")
    
    print("=" * 70)


def find_latest_log(logs_dir: str = "logs"):
    """Find the latest training log directory."""
    logs_path = Path(logs_dir)
    
    # Look for tensorboard directories
    tb_dirs = list(logs_path.glob("**/PPO_*")) + \
              list(logs_path.glob("**/SAC_*")) + \
              list(logs_path.glob("**/TD3_*")) + \
              list(logs_path.glob("**/A2C_*"))
    
    if not tb_dirs:
        # Try legacy format
        tb_dirs = list(logs_path.glob("tensorboard_*"))
    
    if not tb_dirs:
        raise FileNotFoundError(f"No TensorBoard logs found in {logs_dir}")
    
    # Sort by modification time
    latest = max(tb_dirs, key=lambda p: p.stat().st_mtime)
    return latest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize training results")
    parser.add_argument('--log-dir', '-l', type=str, default=None,
                        help='TensorBoard log directory (default: latest in logs/)')
    parser.add_argument('--output', '-o', type=str, default='training_results.png',
                        help='Output image path (default: training_results.png)')
    
    args = parser.parse_args()
    
    # Find log directory
    if args.log_dir:
        log_dir = Path(args.log_dir)
    else:
        log_dir = find_latest_log()
        print(f"Using latest logs: {log_dir}")
    
    # Generate visualization
    plot_training_metrics(log_dir, args.output)
    print_summary(log_dir)
