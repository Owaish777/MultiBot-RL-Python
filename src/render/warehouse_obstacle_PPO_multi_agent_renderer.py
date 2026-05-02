import pygame
import sys


class Renderer:
    def __init__(self, env, width=300):
        pygame.init()

        self.env = env
        self.width = width
        self.height = width

        self.screen = pygame.display.set_mode((width, width))
        pygame.display.set_caption("Warehouse PPO multi agent Environment")

        self.clock = pygame.time.Clock()

        # Colors
        self.bg_color = (255, 255, 255) # white
        self.agent_color = (255, 0, 0) # blue
        self.goal_color = (0, 255, 0) # green
        self.obstacle_color = (0, 0, 0) # black

        # Scale (world → screen)
        self.scale = width / (env.max_pos - env.min_pos)

    # Convert world → screen
    def world_to_screen_point(self, pos):
        x = (pos[0] - self.env.min_pos) * self.scale
        y = (pos[1] - self.env.min_pos) * self.scale

        # Flip Y (pygame origin is top-left)
        y = self.height - y

        return x, y

    def world_to_screen_size(self, s):
        return s * self.scale


    # Render
    def render(self):
        # Handle window events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                sys.exit()

        self.screen.fill(self.bg_color)
        
        self.draw_agents_goals()

        self.draw_obstacle()

        # Update display
        pygame.display.flip()

        # Control FPS
        self.clock.tick(60)


    def draw_agents_goals(self):
        agents = self.env.agent_pos        # (N, 2)
        goals = self.env.goal_pos    # (N, 2)
        active = self.env.active_agents

        agent_radius = self.world_to_screen_size(self.env.agent_size) / 2
        goal_radius = self.world_to_screen_size(self.env.goal_size) / 2

        for i in range(len(agents)):
            if not active[i]: continue

            agent = agents[i]
            goal = goals[i]

            agent_screen = self.world_to_screen_point(agent)
            goal_screen = self.world_to_screen_point(goal)

            # Draw goal
            pygame.draw.circle(self.screen, self.goal_color, goal_screen, goal_radius)

            # Draw agent
            pygame.draw.circle(self.screen, self.agent_color, agent_screen, agent_radius)

            pygame.draw.line(self.screen, (200, 200, 200), agent_screen, goal_screen, 1)

    def draw_obstacle(self):
         for rect in self.env.obstacles:
            rx, ry, rw, rh = rect

            screen_pos = self.world_to_screen_point([rx, ry])
            screen_w = self.world_to_screen_size(rw)
            screen_h = self.world_to_screen_size(rh)

            pygame.draw.rect(
                self.screen,
                self.obstacle_color,
                pygame.Rect(
                    screen_pos[0] - screen_w / 2,
                    screen_pos[1] - screen_h / 2,
                    screen_w,
                    screen_h
                )
            )

    # Close
    def close(self):
        pygame.quit()