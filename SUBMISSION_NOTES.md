# IFAC WC Code Submission Notes

This folder contains a cleaned code snapshot for the accepted IFAC WC paper.

Main reward implementation:

- `carla_env/carla_env.py`

Main training and evaluation entry points:

- `train_carla_on_policy.py`
- `train_carla_off_policy.py`
- `test_on_policy.py`
- `test_off_policy.py`

Included source directories:

- `carla_env/`
- `agent/`
- `utils/`
- `view/`

Excluded from this submission snapshot:

- training logs
- TensorBoard files
- videos
- model checkpoints
- Python cache files

Please install CARLA and the Python dependencies described in `environment.yaml`
before running the training scripts.
