import numpy as np
from stable_baselines3 import PPO
from src.environment.warehouse_PPO_multi_agent_greedy import MultiAgentWarehouseEnv

num_agents = 3

env = MultiAgentWarehouseEnv(num_agents, 'human')

path = "Models/Warehouse PPO single agent/ppo-model"
model = PPO.load(path, device="cpu")

obs, _ = env.reset()

while True:
    actions = []

    for i in range(num_agents):
        action, _ = model.predict(obs[i], deterministic=True)
        actions.append(action)

    actions = np.array(actions)

    obs, reward, terminated, truncated, info = env.step(actions)

    env.render()
