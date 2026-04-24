import os
import gymnasium as gym
import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from src.environment.environment import WarehouseEnv
from src.train.config_loader import load_config


class CustomMetricsCallback(BaseCallback):
    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])

        for info in infos:
            if "episode" in info: 

                if "collisions" in info:
                    self.logger.record("custom/collisions", info["collisions"])

                if "success" in info:
                    self.logger.record("custom/success_rate", info["success"])

        return True


def make_env():
    def _init():
        env = WarehouseEnv()
        env = Monitor(env)
        return env
    return _init


def save_model(model, config_path, name):
    config_dir = os.path.dirname(config_path)
    save_path = os.path.join(config_dir, name + "-model")
    model.save(save_path)
    print(f"Model saved at: {save_path}")


def build_policy_kwargs(ppo_config):
    policy_kwargs = {}

    # Handle net_arch
    if "net_arch" in ppo_config:
        policy_kwargs["net_arch"] = ppo_config.pop("net_arch")

    # Handle activation_fn (string → torch class)
    if "activation_fn" in ppo_config:
        act = ppo_config.pop("activation_fn").lower()
        if act == "tanh":
            policy_kwargs["activation_fn"] = nn.Tanh
        elif act == "relu":
            policy_kwargs["activation_fn"] = nn.ReLU
        elif act == "elu":
            policy_kwargs["activation_fn"] = nn.ELU

    return policy_kwargs

def train(config_path , config_name):
    # Env
    env = DummyVecEnv([make_env()])

    # Load config
    data = load_config(config_path)
    config = dict(data[config_name])

    # Extract required fields
    total_timesteps = config.pop("total_timesteps")

    # Optional fields
    config.pop("notes", None)

    # Build policy kwargs (IMPORTANT FIX)
    policy_kwargs = build_policy_kwargs(config)

    # Create model
    model = PPO(
        "MlpPolicy",
        env,
        tensorboard_log="./logs/exp1/",
        policy_kwargs=policy_kwargs,
        verbose=1,
        **config
    )

    callback = CustomMetricsCallback()
    # Train
    model.learn(total_timesteps=total_timesteps, callback=callback, tb_log_name="run_1")

    # Save
    save_model(model, config_path, config_name)

    print("Training complete!")

if __name__ == "__main__":

    config_path = "Models/Model/config.yaml"
    config_name = "ppo"

    train(config_path , config_name)