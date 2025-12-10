# Pharmaceutical Supply Chain RL

Reinforcement Learning system for pharmaceutical supply chain optimization using Stable-Baselines3.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train a model (PPO by default)
python train.py

# Train with different algorithm
python train.py --algorithm SAC
python train.py --algorithm TD3
python train.py --algorithm A2C

# Test trained model
python test.py --model models/ppo_final_*.zip

# Visualize training results
python visualize.py
```

## Supported Algorithms

| Algorithm | Best For | Training Speed |
|-----------|----------|----------------|
| **PPO** (default) | Stable training, good general performance | Fast |
| **SAC** | Sample efficiency, off-policy | Medium |
| **TD3** | Continuous actions, low noise | Medium |
| **A2C** | Simple tasks, fast iteration | Fastest |

## Project Structure

```
city_pharma_rl/
├── train.py                  # Training script (multi-algorithm)
├── test.py                   # Model testing script
├── visualize.py              # Training visualization
├── city_supply_chain_env.py  # Gymnasium environment
├── requirements.txt          # Dependencies
│
├── config/
│   └── config.yaml           # Training configuration
│
├── environment/              # Environment components
│   ├── city.py               # City and facility definitions
│   ├── logistics.py          # Transportation logic
│   ├── supply_network_v2.py  # Supply network management
│   └── env_config.py         # Environment configuration
│
├── training/                 # Training utilities
│   ├── env_utils.py          # Parallel environment creation
│   └── callbacks.py          # Training callbacks
│
├── utils/                    # Utility modules
│   ├── logger.py             # Episode logging
│   └── memory.py             # Memory monitoring
│
├── models/                   # Saved models
│   └── ppo_final_*.zip       # Trained models
│
└── logs/                     # Training logs
    └── tensorboard_*/        # TensorBoard logs
```

## Configuration

Edit `config/config.yaml`:

```yaml
training:
  total_timesteps: 1600000  # 200k per env × 8 envs
  n_envs: 8                 # Parallel environments
  seed: 42

ppo:
  learning_rate: 0.0001
  batch_size: 144
  n_epochs: 10
  gamma: 0.995
  target_kl: null           # Disable KL early stopping
```

## Training Options

```bash
# Basic training
python train.py

# Custom settings
python train.py --algorithm PPO --timesteps 500000 --n-envs 4

# All options
python train.py --help
```

## Monitoring

```bash
# TensorBoard
tensorboard --logdir logs/

# View training results
python visualize.py --log-dir logs/tensorboard_*/PPO_1/
```

## Expected Results

- **Training Time**: ~25-30 min (8 envs, GPU)
- **Service Level**: 75-85%
- **Memory Usage**: 4-6 GB RAM

## Environment

The `CitySupplyChainEnv` simulates a pharmaceutical supply chain with:

- **5 Districts** with hospitals, pharmacies, clinics
- **Central Warehouse** for inventory management
- **30-day Episodes** with hourly steps (720 steps)
- **Continuous Actions** for inventory ordering

### Observation Space
- Inventory levels across facilities
- Demand patterns and forecasts
- Time features (hour, day, weekend)

### Action Space
- Continuous ordering decisions for each facility

### Reward
- Positive: Demand fulfillment
- Negative: Stockouts, excess inventory, transportation costs

## Requirements

- Python 3.10+
- PyTorch 2.0+ (with CUDA for GPU)
- stable-baselines3
- gymnasium

## License

MIT
