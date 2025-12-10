"""Memory and performance utilities for RL training."""

import gc
import os
import logging
import psutil

logger = logging.getLogger(__name__)


class MemoryMonitor:
    """Monitor system memory usage during training."""
    
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.baseline = self.get_usage_mb()
    
    def get_usage_mb(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024
    
    def get_percent(self) -> float:
        """Get memory usage as percentage."""
        return self.process.memory_percent()
    
    def log_usage(self, label: str = ""):
        """Log current memory usage."""
        current = self.get_usage_mb()
        delta = current - self.baseline
        logger.info(f"Memory {label}: {current:.1f} MB (Δ{delta:+.1f} MB)")
    
    def is_high(self, threshold_mb: float = 4000) -> bool:
        """Check if memory exceeds threshold."""
        return self.get_usage_mb() > threshold_mb


def clear_memory():
    """Force garbage collection."""
    collected = gc.collect()
    logger.debug(f"GC collected {collected} objects")
    return collected


def optimize_for_training():
    """Apply performance optimizations for RL training."""
    # Adjust garbage collection
    gc.set_threshold(700, 10, 10)
    
    # PyTorch optimizations
    try:
        import torch
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            logger.info("GPU optimizations enabled (TF32)")
        
        torch.set_num_threads(max(1, os.cpu_count() // 2))
    except ImportError:
        pass
    
    logger.info("Performance optimizations applied")
