import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.render.warehouse_PPO_multi_agent_greedy_renderer import Renderer


class MultiAgentWarehouseEnv(gym.Env):
    def __init__(self, num_agents=3, render_mode=None):
        super().__init__()

        self.num_agents = num_agents
        self.render_mode = render_mode

        # Bounds
        self.min_pos = -3.5
        self.max_pos = 3.5
        self.range = 7.0
        self.agent_size = 0.75
        self.goal_size = 0.75

        self.speed = 0.01

        self.agent_pos = None       # (N, 2)
        self.goal_pos = None        # (N, 2)
        self.assigned_goals = None  # (N, 2)

        self.action_space = spaces.MultiDiscrete([4] * num_agents)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(num_agents, 2),
            dtype=np.float32,
        )

        self.directions = {
            0: np.array([1, 0]),
            1: np.array([0, -1]),
            2: np.array([-1, 0]),
            3: np.array([0, 1]),
        }

        self.renderer = None

    # reset

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.agent_pos = []
        self.goal_pos = []

        for _ in range(self.num_agents):
            p = self._sample_point(
                size=self.agent_size,
                min_dist=self.agent_size * 2,
                others=self.agent_pos,
            )
            self.agent_pos.append(p)

        self.agent_pos = np.array(self.agent_pos, dtype=np.float32)

        for _ in range(self.num_agents):
            p = self._sample_point(
                size=self.goal_size,
                min_dist=self.goal_size * 2,
                others=list(self.goal_pos) + list(self.agent_pos),
            )
            self.goal_pos.append(p)

        self.goal_pos = np.array(self.goal_pos, dtype=np.float32)

        self._assign_goals()

        return self._get_obs(), {}

    # step

    def step(self, actions):
        # Move agents and clip to bounds
        for i in range(self.num_agents):
            direction = self.directions[int(actions[i])]
            self.agent_pos[i] = np.clip(
                self.agent_pos[i] + direction * self.speed,
                self.min_pos + self.agent_size,
                self.max_pos - self.agent_size,
            )

        # Check goal collisions and respawn reached goals
        reached_threshold = (self.agent_size + self.goal_size) / 2
        any_reached = False
        for i in range(self.num_agents):
            dist = np.linalg.norm(self.agent_pos[i] - self.assigned_goals[i])
            if dist < reached_threshold:
                new_goal = self._sample_goal_for_index(i)
                self.goal_pos[i] = new_goal
                any_reached = True

        if any_reached:
            self.assigned_goals = self.goal_pos.copy()

        obs = self._get_obs()
        reward = 0.0        # define task-specific reward here
        terminated = False
        truncated = False
        info = {}

        return obs, reward, terminated, truncated, info

    # render

    def render(self):
        if self.render_mode == "human":
            if self.renderer is None:
                self.renderer = Renderer(self)
            self.renderer.render()
        else:
            raise ValueError(f"Unsupported render mode: {self.render_mode!r}")

    def close(self):
        if self.renderer:
            self.renderer.close()

    def _get_obs(self):
        relative = self.assigned_goals - self.agent_pos
        return (relative / self.range).astype(np.float32)

    def _sample_point(self, size, min_dist, others=None):
        """Return a random point at least `min_dist` away from every point in `others`."""
        others = others or []
        for _ in range(1000):
            candidate = self.np_random.uniform(
                low=self.min_pos + size,
                high=self.max_pos - size,
                size=2,
            ).astype(np.float32)
            if all(np.linalg.norm(candidate - p) >= min_dist for p in others):
                return candidate
        raise RuntimeError("Failed to sample a valid position after 1000 attempts.")

    def _sample_goal_for_index(self, idx):
        """Resample the goal for agent `idx`, avoiding all other goals and agents."""
        other_goals = [g for j, g in enumerate(self.goal_pos) if j != idx]
        return self._sample_point(
            size=self.goal_size,
            min_dist=self.goal_size * 2,
            others=other_goals + list(self.agent_pos),
        )

    def _assign_goals(self):
        """
        For each goal, assign it to the nearest agent using Manhattan distance.
        Called only at reset() to establish initial assignments.
        Multiple goals can be assigned to the same agent.
        """
        self.assigned_goals = np.zeros_like(self.agent_pos)

        for goal_idx in range(self.num_agents):
            dists = [
                np.sum(np.abs(self.agent_pos[a] - self.goal_pos[goal_idx]))
                for a in range(self.num_agents)
            ]
            nearest_agent = int(np.argmin(dists))
            self.assigned_goals[nearest_agent] = self.goal_pos[goal_idx]