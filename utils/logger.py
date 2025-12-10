# utils/logger.py

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)


@dataclass
class StepLog:
    t: int
    reward: float
    demand_served: float
    unmet_demand: float
    holding_cost: float
    stockout_penalty: float
    order_cost: float
    rejection_penalty: float
    distance_penalty: float


class EpisodeLogger:
    def __init__(self):
        self.steps: List[StepLog] = []

    def log_step(self, step: StepLog) -> None:
        self.steps.append(step)

    def summarize(self) -> Dict[str, float]:
        if not self.steps:
            return {}
        total_reward = sum(s.reward for s in self.steps)
        total_served = sum(s.demand_served for s in self.steps)
        total_unmet = sum(s.unmet_demand for s in self.steps)
        service_level = (
            total_served / (total_served + total_unmet) if (total_served + total_unmet) > 0 else 0.0
        )
        return {
            "episode_reward": total_reward,
            "demand_served": total_served,
            "unmet_demand": total_unmet,
            "service_level": service_level,
        }

    def to_csv(self, path: str) -> None:
        if not self.steps:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(self.steps[0]).keys()))
            writer.writeheader()
            for s in self.steps:
                writer.writerow(asdict(s))


# ============================================================================
# Enhanced Logging Infrastructure
# ============================================================================

def setup_logging(
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """
    Setup structured logging.
    
    Args:
        log_file: Path to log file (optional)
        level: Logging level
        format_string: Custom format string
    
    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Create formatter
    formatter = logging.Formatter(format_string, datefmt='%Y-%m-%d %H:%M:%S')
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Remove existing handlers
    root_logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    return root_logger


class WandBLogger:
    """Weights & Biases logger wrapper."""
    
    def __init__(
        self,
        project: str = "city-pharma-rl",
        name: Optional[str] = None,
        config: Optional[dict] = None,
        tags: Optional[list] = None,
        notes: Optional[str] = None,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.wandb = None
        
        if self.enabled:
            try:
                import wandb
                self.wandb = wandb
                
                self.run = wandb.init(
                    project=project,
                    name=name,
                    config=config,
                    tags=tags,
                    notes=notes,
                    reinit=True,
                )
                
                logging.info(f"✓ W&B initialized: {self.run.url}")
            except ImportError:
                logging.warning("wandb not installed. Install with: pip install wandb")
                self.enabled = False
            except Exception as e:
                logging.warning(f"Could not initialize W&B: {e}")
                self.enabled = False
    
    def log(self, data: dict, step: Optional[int] = None):
        """Log metrics to W&B."""
        if self.enabled and self.wandb is not None:
            self.wandb.log(data, step=step)
    
    def log_artifact(self, file_path: str, name: str, type: str = "model"):
        """Log artifact (model, dataset, etc.) to W&B."""
        if self.enabled and self.wandb is not None:
            artifact = self.wandb.Artifact(name, type=type)
            artifact.add_file(file_path)
            self.run.log_artifact(artifact)
    
    def watch(self, model, log_freq: int = 1000):
        """Watch model gradients and parameters."""
        if self.enabled and self.wandb is not None:
            self.wandb.watch(model, log_freq=log_freq)
    
    def finish(self):
        """Finish W&B run."""
        if self.enabled and self.wandb is not None:
            self.wandb.finish()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish()


class MetricsTracker:
    """Track and store training metrics."""
    
    def __init__(self):
        self.metrics = {}
    
    def add(self, name: str, value: float, step: int):
        """Add a metric value."""
        if name not in self.metrics:
            self.metrics[name] = {'steps': [], 'values': []}
        
        self.metrics[name]['steps'].append(step)
        self.metrics[name]['values'].append(value)
    
    def get(self, name: str) -> dict:
        """Get metric history."""
        return self.metrics.get(name, {'steps': [], 'values': []})
    
    def get_latest(self, name: str) -> Optional[float]:
        """Get latest value of a metric."""
        if name in self.metrics and len(self.metrics[name]['values']) > 0:
            return self.metrics[name]['values'][-1]
        return None
    
    def save_to_csv(self, output_dir: str):
        """Save metrics to CSV files."""
        import pandas as pd
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for name, data in self.metrics.items():
            df = pd.DataFrame({
                'step': data['steps'],
                'value': data['values']
            })
            
            # Create safe filename
            safe_name = name.replace('/', '_').replace('\\', '_')
            filepath = output_path / f"{safe_name}.csv"
            df.to_csv(filepath, index=False)
            
            logging.info(f"Saved {name} to {filepath}")
