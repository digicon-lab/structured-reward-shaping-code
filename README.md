# CARLA Deep Reinforcement Learning for Obstacle Avoidance

This repository contains the code snapshot associated with an accepted IFAC WC paper. It implements CARLA-based reinforcement learning experiments for autonomous driving and obstacle avoidance, with the main reward design implemented in `carla_env/carla_env.py`.

## Tested CARLA Versions

The code has been tested with CARLA 0.9.8 and CARLA 0.9.13. Other CARLA versions may require minor API adjustments.

CARLA 0.9.8 uses less memory in our experiments, but it has limitations when running multiple processes or multiple traffic-manager ports at the same time. For stable experiments, run one CARLA training process per server instance unless you have verified your multi-port setup.

## Supported Scenarios

The environment includes several driving scenarios:

1. Ghost-probe obstacle scenario.
2. Highway scenario with optional surrounding vehicles.
3. Following scenario.
4. Right-angle turning scenario.
5. Straight-road driving scenario.

Most scenarios include route-tracking and lane-related penalties. These terms can be adjusted or removed depending on the target experiment.

## Repository Structure

- `carla_env/`: CARLA environment, scenario setup, waypoint planner, and reward implementation.
- `agent/`: reinforcement-learning agents and neural-network modules.
- `utils/`: replay buffer, logging, video recording, and utility functions.
- `view/`: visualization and manual-control utilities.
- `train_carla_on_policy.py`: PPO training entry point.
- `train_carla_off_policy.py`: SAC, TD3, DDPG, and DDQN training entry point.
- `test_on_policy.py`: evaluation entry point for on-policy models.
- `test_off_policy.py`: evaluation entry point for off-policy models.
- `environment.yaml`: Conda environment specification.

## Main Reward Implementation

The main reward terms are implemented in:

```text
carla_env/carla_env.py
```

The environment computes route tracking, heading alignment, progress, speed, smoothness, correction direction, collision, and lane-invasion related terms before returning the final reward through `env.step(action)`.

## Installation

Install CARLA first. For CARLA 0.9.8, download the release from:

https://github.com/carla-simulator/carla/releases/tag/0.9.8/

Create the Python environment with:

```bash
conda env create -f environment.yaml
conda activate carla_rl
```

If the Conda environment does not fully match your platform, install the missing packages manually while keeping the package versions close to those listed in `environment.yaml`.

## CARLA Python API

Make sure the CARLA Python API can be imported before running the training scripts.

For a local CARLA egg file, add the egg path before `import carla`:

```python
import os
import sys
import glob

try:
    sys.path.append(glob.glob('/absolute/path/to/carla/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    print("Could not import the CARLA egg properly.")
```

## Training

Start the CARLA server first, then run one of the training scripts. Check `--port` and `--trafficManagerPort` before launching an experiment.

On-policy PPO training:

```bash
python train_carla_on_policy.py --scenarios highway --agent ppo
```

Off-policy training:

```bash
python train_carla_off_policy.py --scenarios highway_random --agent sac
```

Supported off-policy agents include `sac`, `td3`, `ddpg`, and `ddqn`. The on-policy script currently supports `ppo`.

## Resume and Pretrained Encoders

To load a pretrained encoder, set `--load_encoder` and provide the corresponding path:

```bash
python train_carla_on_policy.py --load_encoder True --encoder_path /path/to/encoder
```

The current code mainly supports loading encoder weights. Resuming all critic and actor weights may require extending the agent loading functions.

## Visualization and Logging

Pygame rendering is useful for scenario debugging:

```bash
python train_carla_on_policy.py --render
```

Rendering can slow training and may make CARLA unstable in long experiments, so it is usually disabled during final training runs.

Training logs can be viewed with TensorBoard:

```bash
tensorboard --logdir log/your_experiment_name
```

## Notes

- Reinforcement-learning results can vary across machines and random seeds. Reported results should preferably average multiple seeds.
- The initial `init_steps` are used as random-policy warm-up steps.
- Reward scaling and scenario-specific termination conditions should be checked whenever a new scenario is introduced.
- If CARLA reports `failed to connect to newly created map`, restart the CARLA server and run the experiment again.

## Acknowledgments

This codebase was adapted from:

https://github.com/facebookresearch/deep_bisim4control
