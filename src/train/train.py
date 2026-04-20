import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment.environment import WarehouseEnv


def make_env():
    def _init():
        env = WarehouseEnv()
        env = Monitor(env)  # logs rewards, episode length
        return env
    return _init


if __name__ == "__main__":
    # Vectorized env (required by SB3)
    env = DummyVecEnv([make_env()])

    # PPO model
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    # Train
    model.learn(total_timesteps=200_000)

    # Save model
    model.save("ppo_warehouse")

    print("Training complete!")