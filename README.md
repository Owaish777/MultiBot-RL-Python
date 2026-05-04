# MultiBot-RL-Python

A reinforcement learning project for warehouse and obstacle navigation using PPO and Stable Baselines 3.

## Project Overview

This repository contains environments, training scripts, renderers, and configuration files for training single-agent and multi-agent warehouse navigation policies.

Key features:
- Single-agent and multi-agent warehouse environments
- Obstacle-aware warehouse variants
- PPO training using Stable Baselines 3
- YAML-based configuration for easy hyperparameter tuning
- Built-in test/render script for visual evaluation

## Prerequisites

- Windows 10 or later
- Python 3.9.x (project `rl-env/pyvenv.cfg` uses Python 3.9.13)
- Git (optional, for cloning the repository)
- Recommended GPU support for PyTorch if training large models, but CPU only also works

## Setup Steps

1. Open the project root:

2. Create a virtual environment if one is not already present:
   ```powershell
   python -m venv rl-env
   ```

3. Activate the virtual environment:
   - PowerShell:
     ```powershell
     .\rl-env\Scripts\Activate.ps1
     ```
   - Command Prompt:
     ```cmd
     .\rl-env\Scripts\activate.bat
     ```

4. Upgrade pip and install dependencies:
   ```powershell
   python -m pip install --upgrade pip setuptools wheel
   python -m pip install -r requirements.txt
   ```

   > If your machine does not support CUDA 12.1, install the appropriate CPU or CUDA wheel for `torch`, `torchaudio`, and `torchvision` from the PyTorch website and skip the GPU-specific package versions in `requirements.txt`.

5. Verify the environment by importing the key packages:
   ```powershell
   python -c "import gymnasium, stable_baselines3, torch, yaml; print('OK')"
   ```

## Running Training

The main training script is `src/train/train.py`.

From the project root:
```powershell
python src/train/train.py
```

This script:
- loads the default config from `Models/Model/config.yaml`
-` creates a `DummyVecEnv` with 4 parallel environments`
- trains a PPO model
- saves the trained model under `Models/Model/ppo-model`
- logs training output to `logs/exp1/`

### Alternative training scripts

Other training entrypoints are available under `src/train/`:
- `src/train/warehouse_PPO_single_agent_train.py`
- `src/train/warehouse_PPO_multi_agent_train.py`
- `src/train/warehouse_obstacle_PPO_single_agent_train.py`
- `src/train/warehouse_obstacle_PPO_multi_agent_train.py`

Use these if you want to train specific environment variants.

## Running Evaluation / Render

To load a saved model and run it in the human-visible environment:
```powershell
python src/test/test.py
```

This script loads `Models/Model/ppo-model` and renders the environment with human interaction.

## Configuration

The training configuration lives in `Models/Model/config.yaml`.

Example settings include:
- `total_timesteps`
- `learning_rate`
- `n_steps`
- `batch_size`
- `n_epochs`
- `gamma`
- `gae_lambda`
- `clip_range`
- policy network architecture (`net_arch`)
- activation function (`activation_fn`)

Modify this file to tune the training behavior.

## Project Structure

Important folders:
- `src/environment/` - environment definitions and Gym interfaces
- `src/train/` - training scripts and helper utilities
- `src/test/` - evaluation and rendering scripts
- `Models/` - YAML config files and saved models
- `logs/` - TensorBoard and training logs
- `rl-env/` - optional virtual environment included in the repository

## Notes

- Always activate the virtual environment before running training or tests.
- If using the included `rl-env`, simply activate it before running commands.
- When installing dependencies, use the root `requirements.txt` file.
- The repository is configured for Python 3.9, but newer Python 3.9-compatible patch versions should work.

## Troubleshooting

- If `torch` installation fails, install a matching wheel from https://pytorch.org/
- If `gymnasium` import fails, confirm dependencies were installed with `pip install -r requirements.txt`
- If the render script does not display correctly, confirm that `pygame` is installed and the environment is active

---

Enjoy training your warehouse RL models!
