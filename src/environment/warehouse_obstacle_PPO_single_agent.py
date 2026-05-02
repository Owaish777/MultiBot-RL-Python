import numpy as np
import random
import gymnasium as gym
from gymnasium import spaces
from src.render.warehouse_obstacle_PPO_single_agent_renderer import Renderer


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
        self.step_penalty = -0.08
        self.goal_reward = 10.0
        self.wall_penalty = -30.0
        self.turn_penalty = -6.0
        self.max_steps = 200
 
        # Internal state
        self.agent_pos = None
        self.goal_pos = None
        self.current_step = 0

        # Action space: 4 directions
        self.action_space = spaces.Discrete(5)
        self.prev_action = None

        # Observation space: [agent_pos_x , agent_pos_y, rel_x, rel_y, same_region]
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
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

        self.render_mode = render_mode
        self.renderer = None

        # obstacle: [center_x, center_y, width, height]
        self.obstacles = np.array([
            [0.0, 2.3, 1.0, 2.4],
            [0.0, -2.3, 1.0, 2.4]
        ])

        self.spawn_regions = [
            [-2.0, 0.0, 3.0 , 7.0],
            [2.0, 0.0, 3.0, 7.0]
        ]


    # Reset
    def reset(self, seed=None, option=None):
        ''' Spawn the agent and goal in either left or right region. Spawn agent once and goal each time 
        the agent reaches the goal'''

        super().reset(seed=seed)

        self.current_step = 0

        # Spawn agent

        if option != 'test':
            agent_region = random.choice(self.spawn_regions)

            self.agent_pos = self.sample_from_region(
                agent_region, self.agent_size
            )

        # Spawn goal
        goal_region = random.choice(self.spawn_regions)
        while True:
            self.goal_pos = self.sample_from_region(
                goal_region, self.goal_size
            )

            if np.linalg.norm(self.agent_pos - self.goal_pos) > (
            self.agent_size/2 + self.goal_size/2
            ):
                break

        return self._get_obs(), {}


    # Observation
    def _get_obs(self):
        relative = self.goal_pos - self.agent_pos

        same_region = 1.0 if self.is_same_region(self.agent_pos , self.goal_pos) else -1.0

        # How far from the corridor opening
        corridor_dist = abs(self.agent_pos[0]) / (self.range / 2)

        return np.array([
            self.agent_pos[0] / (self.range/2),
            self.agent_pos[1] /  (self.range/2),
            relative[0] / self.range,
            relative[1] / self.range,
            same_region,
            corridor_dist,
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

        # Step penalty
        reward += self.step_penalty

        # Reward to get close to goal
        new_distance = np.abs(self.goal_pos - self.agent_pos).sum()
        delta = prev_distance - new_distance
        if self.is_same_region(self.agent_pos , self.goal_pos): reward += (delta / self.range) * self.distance_reward_weight

        reward += self.add_turn_penalty(action)

        euclidean_dist = np.linalg.norm(self.agent_pos - self.goal_pos)

        # Check wall collision
        is_collided = self.check_collision()
        if is_collided:
            reward += self.wall_penalty
            terminated = True   

        # Goal reached
        elif euclidean_dist < self.agent_size/2 + self.goal_size/2:
            reward += self.goal_reward
            reached_goal = True
            terminated = True

        # Step limit
        if self.current_step >= self.max_steps:
            truncated = True

        info = {
            "Goal reached count": reached_goal,
            "Wall collision": is_collided,
            "terminated": int(terminated),
            "truncated": int(truncated),
        }

        return self._get_obs(), reward, terminated, truncated, info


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


    def check_collision(self):
        if (
            self.agent_pos[0] - self.agent_size < self.min_pos or
            self.agent_pos[0] + self.agent_size > self.max_pos or
            self.agent_pos[1] - self.agent_size < self.min_pos or
            self.agent_pos[1] + self.agent_size > self.max_pos
        ):
            return True

        for rect in self.obstacles:
            if self.circle_rect_collision(
                self.agent_pos,
                self.agent_size / 2,
                rect
            ):
                return True

        return False
    

    def sample_from_region(self, region, margin):
        cx, cy, w, h = region

        x = random.uniform(cx - w/2 + margin, cx + w/2 - margin)
        y = random.uniform(cy - h/2 + margin, cy + h/2 - margin)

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
    
    
    def add_turn_penalty(self, action):
        reward = 0

        if(self.is_same_region(self.agent_pos , self.goal_pos)):
            # Distance from alignment
            dx = abs(self.goal_pos[0] - self.agent_pos[0])
            dy = abs(self.goal_pos[1] - self.agent_pos[1])

            # Distance to closest axis (how far from being aligned)
            axis_distance = min(dx, dy)

            # Normalize
            norm_axis_distance = axis_distance / self.range  # keep reward scale stable

            # Turn penalty
            if self.prev_action is not None and action != self.prev_action:
                reward = self.turn_penalty * max(norm_axis_distance , 1e-2 )

        else:
            # Distance from x-axis (Path to other region)
            dy = abs(self.agent_pos[1])
            norm_distance = dy / self.range

            if self.prev_action is not None and action != self.prev_action:
                agent_x = self.agent_pos[0]

                # Determine if this turn is toward the corridor (x=0)
                # Left region (x < 0): turning right (action 0) is productive
                # Right region (x > 0): turning left (action 2) is productive
                turning_toward_corridor = (
                    (agent_x < 0 and action == 0) or  # left region → turn right
                    (agent_x > 0 and action == 2)      # right region → turn left
                )

                if turning_toward_corridor and dy < 1.1 - self.agent_size:
                    reward = 0
                else:
                    reward = self.turn_penalty * max(norm_distance, 1e-2)

                

        
        self.prev_action = action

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