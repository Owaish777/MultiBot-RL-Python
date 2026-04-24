import yaml
import os
import torch.nn as nn

from stable_baselines3.common.callbacks import BaseCallback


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

def load_config(path):
    with open(path, "r") as file:
        config = yaml.safe_load(file)
    return config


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