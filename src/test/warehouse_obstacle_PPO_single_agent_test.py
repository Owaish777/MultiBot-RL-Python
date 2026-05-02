import time
from stable_baselines3 import PPO
from src.environment.warehouse_obstacle_PPO_single_agent import WarehouseEnv

env = WarehouseEnv("human")

path = "Models/Warehouse obstacle PPO single agent/ppo-model"
model = PPO.load(path, device="cpu")

obs, _ = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)

    obs, reward, terminated, truncated, _ = env.step(action)

    env.render()

    if terminated or truncated:
        obs, _ = env.reset(option='test')
        time.sleep(0.5)