import numpy as np
import random
import gymnasium as gym
from gymnasium import spaces
from src.render.warehouse_PPO_single_agent_renderer import Renderer


class WarehouseEnv(gym.Env):
    def __init__(self, render_mode=None):
        super(WarehouseEnv, self).__init__()

        # Environment bounds
        self.min_pos = -3.5
        self.max_pos = 3.5
        self.range = 7.0
        self.agent_size = 0.75
        self.goal_size = 0.75

        # Parameters
        self.speed = 0.1
        self.distance_reward_weight = 30.0
        self.step_penalty = 0.1
        self.goal_reward = 10.0
        self.wall_penalty = -10.0
        self.turn_penalty = -8.0
        self.max_steps = 200
 
        # Internal state
        self.agent_pos = None
        self.goal_pos = None
        self.current_step = 0

        # Action space: 4 directions
        self.action_space = spaces.Discrete(4)
        self.prev_action = None

        # Observation space: [rel_x, rel_y]
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        # Directions
        self.directions = {
            0: np.array([1, 0]),   # right
            1: np.array([0, -1]),  # down
            2: np.array([-1, 0]),  # left
            3: np.array([0, 1]),   # up
        }

        self.render_mode = render_mode
        self.renderer = None


    # Reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0

        # Spawn agent & goal (avoid overlap)
        while True:

            if self.agent_pos is None:
                self.agent_pos = np.array([
                    random.uniform(self.min_pos + self.agent_size, self.max_pos - self.agent_size),
                    random.uniform(self.min_pos + self.agent_size, self.max_pos - self.agent_size)
                ])

            self.goal_pos = np.array([
                random.uniform(self.min_pos + self.goal_size, self.max_pos - self.goal_size),
                random.uniform(self.min_pos + self.goal_size, self.max_pos - self.goal_size)
            ])

            if np.linalg.norm(self.agent_pos - self.goal_pos) > self.agent_size/2 + self.goal_size/2:
                break

        return self._get_obs(), {}


    # Observation
    def _get_obs(self):
        relative = self.goal_pos - self.agent_pos

        return np.array([
            relative[0] / self.range,
            relative[1] / self.range,
        ], dtype=np.float32)


    # Step
    def step(self, action):
        reward = 0.0
        terminated = False
        truncated = False
        reached_goal = False
        is_collided = False

        # Normalize scalar action input from arrays or NumPy scalars
        if isinstance(action, np.ndarray):
            action = int(action.item())
        elif isinstance(action, np.generic):
            action = int(action)

        # Get direction
        direction = self.directions[action]

        prev_distance = np.abs(self.goal_pos - self.agent_pos).sum()

        # Move
        self.agent_pos = self.agent_pos + direction * self.speed
        self.current_step += 1

        # Reward to get close to goal
        new_distance = np.abs(self.goal_pos - self.agent_pos).sum()
        delta = prev_distance - new_distance
        reward += (delta / self.range) * self.distance_reward_weight

        # Distance from alignment
        dx = abs(self.goal_pos[0] - self.agent_pos[0])
        dy = abs(self.goal_pos[1] - self.agent_pos[1])

        # Distance to closest axis (how far from being aligned)
        axis_distance = min(dx, dy)

        # Normalize (important!)
        norm_axis_distance = axis_distance / self.range  # keep reward scale stable

        # Turn penalty
        if self.prev_action is not None and action != self.prev_action:
            reward += self.turn_penalty * max(norm_axis_distance , 1e-2 )

        self.prev_action = action

        # Step penalty
        reward -= self.step_penalty

        # Goal reached
        euclidean_dist = np.linalg.norm(self.agent_pos - self.goal_pos)
        if euclidean_dist < self.agent_size/2 + self.goal_size/2:
            reward += self.goal_reward
            reached_goal = True
            terminated = True
        
        # Check wall collision
        elif (
            self.agent_pos[0] - self.agent_size < self.min_pos or
            self.agent_pos[0] + self.agent_size > self.max_pos or
            self.agent_pos[1] - self.agent_size < self.min_pos or
            self.agent_pos[1] + self.agent_size > self.max_pos
        ):
            reward += self.wall_penalty
            is_collided = True
            terminated = True

        # Step limit
        elif self.current_step >= self.max_steps:
            truncated = True

        info = {
            "Goal reached count": reached_goal,
            "Wall collision": is_collided,
            "terminated": int(terminated),
            "truncated": int(truncated),
        }

        return self._get_obs(), reward, terminated, truncated, info


    # Render
    def render(self, mode=None):
        render_mode = mode or self.render_mode
        
        if render_mode == 'human':
            if self.renderer is None:
                self.renderer = Renderer(self)
            self.renderer.render()
        elif render_mode == 'console' or render_mode is None:
            print(f"Agent: {self.agent_pos}, Goal: {self.goal_pos}")
        else:
            raise ValueError(f"Unsupported render mode: {render_mode}")

    # Close
    def close(self):
        if self.renderer:
            self.renderer.close()