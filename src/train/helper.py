import yaml
import os
import torch.nn as nn

from stable_baselines3.common.callbacks import BaseCallback


class CustomMetricsCallback(BaseCallback):
    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])

        for info in infos:
            if "episode" in info:  # only log at episode end
                
                for key, value in info.items():
                    # skip non-metric keys if needed
                    if key == "episode":
                        continue

                    # log everything else dynamically
                    try:
                        self.logger.record(f"custom/{key}", float(value))
                    except (TypeError, ValueError):
                        # skip non-numeric values (like dicts, lists, etc.)
                        pass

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


def build_schedule(cfg):
    # Case 1: constant value
    if isinstance(cfg, (int, float)):
        return float(cfg)

    sched_type = cfg.get("type", "constant")

    if sched_type == "constant":
        return float(cfg["value"])

    elif sched_type == "linear":
        initial = float(cfg["initial"])
        min_val = float(cfg.get("min", 0.0))

        def schedule(progress_remaining):
            return min_val + (initial - min_val) * progress_remaining

        return schedule

    elif sched_type == "exp":
        import math
        initial = float(cfg["initial"])
        decay = float(cfg.get("decay", 3.0))

        def schedule(progress_remaining):
            return initial * math.exp(-decay * (1 - progress_remaining))

        return schedule

    else:
        raise ValueError(f"Unknown schedule type: {sched_type}")