import numpy as np
import random
import gymnasium as gym
from gymnasium import spaces
from src.render.warehouse_obstacle_PPO_multi_agent_renderer import Renderer


class MultiAgentWarehouseEnv(gym.Env):
    def __init__(self, num_agents=2, render_mode=None ,testing=None):
        super().__init__()

        # Environment bounds
        self.min_pos = -3.5
        self.max_pos = 3.5
        self.range = 7.0
        self.agent_size = 0.75
        self.goal_size = 0.75

        # Parameters
        self.speed = 0.1
        self.distance_reward_weight = 200.0
        self.step_penalty = -0.08
        self.stop_penalty = -0.001
        self.goal_reward = 50.0
        self.wall_penalty = -100.0
        self.turn_penalty = -15.0
        self.agent_agent_collision_penatly = -50.0
        self.max_steps = 500
 
        # Internal state
        self.num_agents = num_agents
        self.agent_pos = np.zeros((self.num_agents, 2))
        self.goal_pos = np.zeros((self.num_agents, 2))
        self.active_agents = np.ones(self.num_agents, dtype=bool)
        self.current_step = 0

        # Action space: 4 directions + 1 no action
        self.action_space = spaces.MultiDiscrete([5] * self.num_agents)
        self.prev_action = np.full(self.num_agents, -1)

        # Observation space
        self.obs_dim = 10

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_agents, self.obs_dim),
            dtype=np.float32
        )

        # Directions
        self.directions = {
            0: np.array([1, 0]),   # right
            1: np.array([0, -1]),  # down
            2: np.array([-1, 0]),  # left
            3: np.array([0, 1]),   # up
            4: np.array([0,0]),    # stop 
        }

        # obstacle: [center_x, center_y, width, height]
        self.obstacles = np.array([
            [0.0, 2.3, 1.0, 2.4],
            [0.0, -2.3, 1.0, 2.4]
        ])

        self.spawn_regions = [
            [-2.0, 0.0, 3.0 , 7.0],
            [2.0, 0.0, 3.0, 7.0]
        ]

        self.render_mode = render_mode
        self.renderer = None
        self.testing = testing

        if(self.testing):
            multiplier = 0.1
            self.speed *= multiplier
            self.max_steps /= multiplier


    # Reset
    def reset(self, seed=None, option=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.prev_action = np.full(self.num_agents, -1)
        self.active_agents = np.ones(self.num_agents, dtype=bool)

        # Spawn agents (no overlap)
        self.agent_pos = np.zeros((self.num_agents, 2))

        for i in range(self.num_agents):
            while True:
                region = random.choice(self.spawn_regions)
                pos = self.sample_from_region(region, self.agent_size)

                valid = True
                for j in range(i):
                    dist = np.linalg.norm(pos - self.agent_pos[j])
                    if dist < self.agent_size:
                        valid = False
                        break

                if valid:
                    self.agent_pos[i] = pos
                    break



        # Spawn goals (no overlap with agents or goals)
        self.goal_pos = np.zeros((self.num_agents, 2))

        for i in range(self.num_agents):
            while True:
                region = random.choice(self.spawn_regions)
                pos = self.sample_from_region(region, self.goal_size)

                valid = True

                # Check goal-goal overlap
                for j in range(i):
                    if np.linalg.norm(pos - self.goal_pos[j]) < self.goal_size:
                        valid = False
                        break

                if not valid:
                    continue

                # Check agent-goal overlap
                for j in range(self.num_agents):
                    if np.linalg.norm(pos - self.agent_pos[j]) < (
                        self.agent_size/2 + self.goal_size/2
                    ):
                        valid = False
                        break

                if valid:
                    self.goal_pos[i] = pos
                    break


        # Compute distance matrix (num_agents x num_agents)
        dist_matrix = np.linalg.norm(
            self.agent_pos[:, None, :] - self.goal_pos[None, :, :],
            axis=2
        )

        assigned_agents = set()
        assigned_goals = set()

        new_goal_pos = np.zeros_like(self.goal_pos)

        for _ in range(self.num_agents):
            min_dist = float("inf")
            best_a, best_g = -1, -1

            for a in range(self.num_agents):
                if a in assigned_agents:
                    continue
                for g in range(self.num_agents):
                    if g in assigned_goals:
                        continue
                    if dist_matrix[a, g] < min_dist:
                        min_dist = dist_matrix[a, g]
                        best_a, best_g = a, g

            assigned_agents.add(best_a)
            assigned_goals.add(best_g)

            # Assign goal to agent index
            new_goal_pos[best_a] = self.goal_pos[best_g]

        # Reorder goals so agent i → goal i
        self.goal_pos = new_goal_pos

        return self._get_obs(), {}


    # Observation
    def _get_obs(self):
        obs = []

        for i in range(self.num_agents):
            if not self.active_agents[i]:
                obs.append([0] * self.obs_dim)
                continue

            agent = self.agent_pos[i]
            goal = self.goal_pos[i]

            relative = goal - agent
            same_region = 1.0 if self.is_same_region(agent, goal) else -1.0
            corridor_x = agent[0] / (self.range / 2) 
            corridor_y_abs = abs(agent[1]) / (self.range / 2)

            # nearest agent
            min_dist = self.range  # max possible
            nearest_vec = np.zeros(2)

            for j in range(self.num_agents):

                if i == j or not self.active_agents[j]:
                    continue

                diff = self.agent_pos[j] - agent
                dist = np.linalg.norm(diff)

                if dist < min_dist:
                    min_dist = dist
                    nearest_vec = diff


            obs_i = [
                agent[0] / (self.range/2),
                agent[1] / (self.range/2),
                relative[0] / self.range,
                relative[1] / self.range,
                same_region,
                corridor_x,
                corridor_y_abs,
                nearest_vec[0] / self.range,
                nearest_vec[1] / self.range,
                min_dist / self.range
            ]

            obs.append(obs_i)

        return np.array(obs, dtype=np.float32)


    # Step
    def step(self, actions):
        rewards = np.zeros(self.num_agents)
        terminated = False
        truncated = False
        goal_reached_count = 0
        wall_collision_count = 0


        # Normalize actions into a flat integer array
        if isinstance(actions, np.ndarray):
            actions = actions.astype(int).flatten()
        elif isinstance(actions, (list, tuple)):
            actions = np.array(actions, dtype=int)
        else:
            raise ValueError(f"Invalid action type: {type(actions)}")

        # Safety check
        assert len(actions) == self.num_agents, \
            f"Expected {self.num_agents} actions, got {len(actions)}"


        # Move
        prev_positions = self.agent_pos.copy()
        for i in range(self.num_agents):
            if not self.active_agents[i]:
                continue

            direction = self.directions[int(actions[i])]
            self.agent_pos[i] += direction * self.speed
        
        self.current_step += 1

        # Agent-Agent collision
        agent_agent_collision_count = self.handle_agent_agent_collision(rewards)


        # Compute rewards
        for i in range(self.num_agents):
            if not self.active_agents[i]:
                continue

            reward = 0

            agent = self.agent_pos[i]
            goal = self.goal_pos[i]
            action = actions[i]


            if self.is_same_region(agent, goal):
                prev_dist = np.abs(goal - prev_positions[i]).sum()
                new_dist = np.abs(goal - agent).sum()
                reward += (prev_dist - new_dist) / self.range * self.distance_reward_weight
            else:
                other_region_point = np.array([2 * np.sign(goal[0]), 0.0])
                prev_dist = np.abs(other_region_point - prev_positions[i]).sum()
                new_dist = np.abs(other_region_point - agent).sum()
                reward += (prev_dist - new_dist) / self.range * self.distance_reward_weight

            # Step penalty
            if action == 4:
                reward += self.stop_penalty
            else:
                reward += self.step_penalty

            # Turn penalty
            reward += self.add_turn_penalty(i, action)

            # Wall collision
            if self.check_collision(agent):
                reward += self.wall_penalty
                wall_collision_count += 1
                self.active_agents[i] = False

            # Goal
            elif np.linalg.norm(agent - goal) < (self.agent_size/2 + self.goal_size/2):
                reward += self.goal_reward
                goal_reached_count += 1
                self.active_agents[i] = False

            rewards[i] += reward

        if not np.any(self.active_agents):
            terminated = True

        elif self.current_step >= self.max_steps:
            truncated = True

        info = {
            "Goal reached count": goal_reached_count,
            "Agent Agent collision": agent_agent_collision_count,
            "Wall collision": wall_collision_count,
            "terminated": int(terminated),
            "truncated": int(truncated),
        }

        return self._get_obs(), rewards.mean(), terminated, truncated, info


    def circle_rect_collision(self, circle_pos, radius, rect):
        cx, cy = circle_pos
        rx, ry, rw, rh = rect

        # Rectangle bounds
        left   = rx - rw / 2
        right  = rx + rw / 2
        bottom = ry - rh / 2
        top    = ry + rh / 2

        # Closest point on rectangle to circle center
        closest_x = np.clip(cx, left, right)
        closest_y = np.clip(cy, bottom, top)

        # Distance to closest point
        dist = np.linalg.norm([cx - closest_x, cy - closest_y])

        return dist < radius


    def check_collision(self, pos):
        if (
            pos[0] - self.agent_size < self.min_pos or
            pos[0] + self.agent_size > self.max_pos or
            pos[1] - self.agent_size < self.min_pos or
            pos[1] + self.agent_size > self.max_pos
        ):
            return True

        for rect in self.obstacles:
            if self.circle_rect_collision(
                pos,
                self.agent_size / 2,
                rect
            ):
                return True

        return False
    

    def sample_from_region(self, region, margin):
        cx, cy, w, h = region

        x = self.np_random.uniform(cx - w/2 + margin, cx + w/2 - margin)
        y = self.np_random.uniform(cy - h/2 + margin, cy + h/2 - margin)

        return np.array([x, y])
    

    def get_region_index(self, pos):
        x, y = pos

        for i, (cx, cy, w, h) in enumerate(self.spawn_regions):
            if (
                cx - w/2 <= x <= cx + w/2 and
                cy - h/2 <= y <= cy + h/2
            ):
                return i

        return -1  # not in any region
    
    def is_same_region(self, agent_pos, goal_pos):
        return self.get_region_index(agent_pos) == self.get_region_index(goal_pos)
    

    def handle_agent_agent_collision(self, rewards):
        collision_count = 0
        collided = set()

        for i in range(self.num_agents):
            if not self.active_agents[i]:
                continue

            for j in range(i+1, self.num_agents):
                if not self.active_agents[j]:
                    continue

                dist = np.linalg.norm(self.agent_pos[i] - self.agent_pos[j])

                # Smooth proximity penalty
                # Only apply within a meaningful influence radius
                influence_radius = self.agent_size * 2
                if dist < influence_radius:
                    # Exponential decay: penalty is high when close, near-zero when far
                    proximity_penalty = self.agent_agent_collision_penatly * np.exp(
                        -dist / (self.agent_size * 1)  # controls decay steepness
                    )
                    rewards[i] += proximity_penalty
                    rewards[j] += proximity_penalty

                # Hard collision: deactivate agents
                if dist < self.agent_size:
                    collision_count += 1
                    collided.add(i)
                    collided.add(j)

        for idx in collided:
            self.active_agents[idx] = False

        return collision_count


    def add_turn_penalty(self, i, action):
        reward = 0

        prev_action = self.prev_action[i]
        agent_pos = self.agent_pos[i]
        goal_pos = self.goal_pos[i]

        # First step → no penalty
        if prev_action == -1:
            self.prev_action[i] = action
            return 0.0
        
        if action == 4:
            return 0.0
        
        turned = action != prev_action

        if not turned:
            self.prev_action[i] = action
            return 0.0


        # CASE 1: Same region
        if self.is_same_region(agent_pos , goal_pos):

            # Distance from alignment
            dx = abs(goal_pos[0] - agent_pos[0])
            dy = abs(goal_pos[1] - agent_pos[1])

            # Distance to closest axis (how far from being aligned)
            axis_distance = min(dx, dy)

            # Normalize
            norm_axis_distance = axis_distance / self.range  # keep reward scale stable

            reward = self.turn_penalty * max(norm_axis_distance , 1e-2 )

        # CASE 2: Different region
        else:
            # Distance from x-axis (Path to other region)
            dy = abs(agent_pos[1])
            norm_distance = dy / self.range 

            agent_x = agent_pos[0]

            turning_toward_corridor = (
                (agent_x < 0 and action == 0) or  # move right
                (agent_x > 0 and action == 2)     # move left
            )

            # Encourage correct turns near corridor
            if turning_toward_corridor and dy < (1.0 - self.agent_size):
                reward = 0.0
            else:
                reward = self.turn_penalty * max(norm_distance, 1e-2)

        
        self.prev_action[i] = action

        return reward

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