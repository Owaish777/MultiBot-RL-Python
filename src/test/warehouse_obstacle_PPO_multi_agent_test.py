import time
from stable_baselines3 import PPO
from src.environment.warehouse_obstacle_PPO_multi_agent import MultiAgentWarehouseEnv

num_agents = 2
env = MultiAgentWarehouseEnv(num_agents = num_agents ,render_mode = "human", testing=True)

path = "Models/Warehouse obstacle PPO multi agent/ppo-model"
model = PPO.load(path, device="cpu")

obs, _ = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)

    obs, reward, terminated, truncated, _ = env.step(action)

    env.render()

    if terminated or truncated:
        obs, _ = env.reset()
        time.sleep(0.5)