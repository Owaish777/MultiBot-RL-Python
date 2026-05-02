from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment.warehouse_obstacle_PPO_single_agent import WarehouseEnv
from src.train.helper import *


def make_env():
    def _init():
        env = WarehouseEnv()
        env = Monitor(env)
        return env
    return _init


def train(config_path , config_name, instance_count):
    # Env
    env = DummyVecEnv([make_env() for _ in range(instance_count)])

    # Load config
    data = load_config(config_path)
    config = dict(data[config_name])

    # Extract required fields
    total_timesteps = config.pop("total_timesteps")

    # Optional fields
    config.pop("notes", None)

    # Build policy kwargs (IMPORTANT FIX)
    policy_kwargs = build_policy_kwargs(config)

    # schedule injection
    if "learning_rate" in config:
        config["learning_rate"] = build_schedule(config["learning_rate"])

    # Create model
    model = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        tensorboard_log="./logs/warehouse obstacle PPO single agent/",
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

    config_path = "Models/Warehouse obstacle PPO single agent/config.yaml"
    config_name = "ppo"

    train(config_path, config_name, 8)