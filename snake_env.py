import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import cv2


class Snake:
    """
    A class to represent the snake itself. It's responsible of its own body, direction and collision logic.
    """

    def __init__(self, grid_size):
        self.grid_size = grid_size
        self.reset()

    def reset(self):
        """
        Reset the snake to it's initial state.
        """
        self.length = 1
        self.body = [
            [self.grid_size // 2, self.grid_size // 2]
        ]  # Start the snake in the middle of the grid.

        self._direction_loop = [
            [-1, 0],
            [0, -1],
            [1, 0],
            [0, 1],  # this is in natural r,c order, but pygame uses c,r i think.
        ]
        self._direction_index = 0
        self.cur_direction = self._direction_loop[self._direction_index]

    def action_to_direction(self, action):
        if action == 1:  # left
            self._direction_index += 1
            self._direction_index %= len(self._direction_loop)
            self.cur_direction = self._direction_loop[self._direction_index]
        elif action == 2:  # right
            self._direction_index -= 1
            if self._direction_index < 0:
                self._direction_index += len(self._direction_loop)
            self._direction_index %= len(self._direction_loop)
            self.cur_direction = self._direction_loop[self._direction_index]

    def move(self, action):
        """
        Moves the snake one step in the direction of the action.
        """
        self.action_to_direction(action)

        current_head = self.body[0]
        new_head = [
            current_head[0] + self.cur_direction[0],
            current_head[1] + self.cur_direction[1],
        ]
        self.body.insert(0, new_head)

        return new_head

    def remove_tail(self):
        self.body.pop()

    def check_collision(self):
        """
        Checks if the snake has collided with a wall or itself.
        """
        head_row, head_col = self.body[0]

        wall_collision = not (
            0 <= head_row < self.grid_size and 0 <= head_col < self.grid_size
        )
        if wall_collision:
            return True

        self_collision = self.body[0] in self.body[1:]
        if self_collision:
            return True

        return False


class SnakeEnv(gym.Env):
    """
    The main environment for Snake
    """

    metadata = {"render_fps": 10}

    def __init__(self, grid_size=11, render_mode=None):
        super(SnakeEnv, self).__init__()
        self.grid_size = grid_size
        self.snake = Snake(self.grid_size)
        self.render_mode = render_mode

        self.cell_size = 20
        self.window_width = self.grid_size * self.cell_size
        self.window_height = self.grid_size * self.cell_size

        # 0: Straight, 1: Turn Left, 2: Turn Right
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.window_height, self.window_width, 3),
            dtype=np.uint8,
        )

        self.window = None
        self.clock = None

    def _place_food(self):
        """
        Places food on a random cell that is not occupied by the snake.
        """
        all_coords = set(
            (r, c) for r in range(self.grid_size) for c in range(self.grid_size)
        )
        snake_coords = set((i[0], i[1]) for i in self.snake.body)

        allowed_coords = all_coords - snake_coords

        if allowed_coords:
            self.food_pos = list(self.np_random.choice(list(allowed_coords)))

        else:
            self.food_pos = [-1, -1]

    def _get_obs(self):
        """
        Returns the current observation (the rendered grid in RBG)
        """
        # This will be overwritten later for vision cone.
        frame = pygame.surfarray.array3d(self._render_frame())

        return np.transpose(frame, (1, 0, 2))

    def reset(self, seed=None, options=None):
        self.snake.reset()
        self._place_food()

        observation = self._get_obs()
        info = {}  # to be filled with debug info, empty for now

        return observation, info

    def step(self, action):
        """
        The main loop step.
        Given an action, updates the state and returns the reward.
        """

        new_head = self.snake.move(action)
        ate_food = new_head == self.food_pos
        terminated = self.snake.check_collision()

        reward = 0
        if ate_food:
            reward = 10
            self.snake.length += 1
            self._place_food()
        elif terminated:
            reward = -10
        else:
            self.snake.remove_tail()
            # new_dist_to_food = np.linalg.norm(
            #     np.array(new_head) - np.array(self.food_pos)
            # )
            # if new_dist_to_food < prev_dist_to_food:
            #     reward = 0.1
            # else:
            #     reward = -0.1

        reward -= 0.1  # Time penalty
        observation = self._get_obs()
        info = {}

        return (
            observation,
            reward,
            terminated,
            False,
            info,
        )  # (obs, rew, terminated, truncated, info)

    def render(self):
        if self.render_mode == "human":
            if self.window is None:
                pygame.init()
                pygame.display.init()
                self.window = pygame.display.set_mode(
                    (self.grid_size * self.cell_size, self.grid_size * self.cell_size)
                )
            if self.clock is None:
                self.clock = pygame.time.Clock()

        canvas = self._render_frame()

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        return canvas

    def _render_frame(self):
        """Helper function to draw the current state of the game."""
        canvas = pygame.Surface(
            (self.grid_size * self.cell_size, self.grid_size * self.cell_size)
        )
        canvas.fill((0, 0, 0))  # Black background

        # Draw snake
        for part in self.snake.body:
            pygame.draw.rect(
                canvas,
                (0, 255, 0),  # Green
                pygame.Rect(
                    part[1] * self.cell_size,
                    part[0] * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                ),
            )

        # Draw food
        pygame.draw.rect(
            canvas,
            (255, 0, 0),  # Red
            pygame.Rect(
                self.food_pos[1] * self.cell_size,
                self.food_pos[0] * self.cell_size,
                self.cell_size,
                self.cell_size,
            ),
        )
        return canvas

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()


class VisionConeWrapper(gym.Wrapper):
    """
    This wrapper provides a limited vision cone observation and displays the vision cone in the game environment.
    """

    def __init__(self, env, cone_size=5):
        super().__init__(env)
        self.attention_map = None
        self.cone_size = cone_size
        self.half_cone = cone_size // 2
        self.last_cone_obs = None
        self.oob_color = np.array([50, 50, 50], dtype=np.uint8)

        self.cone_pixel_size = self.cone_size * self.env.cell_size
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.cone_pixel_size, self.cone_pixel_size, 3),
            dtype=np.uint8,
        )

        self.sidebar_width = self.cone_pixel_size + 20
        self.window_width = self.env.window_width + self.sidebar_width
        self.y_offset = 40
        self.window_height = self.env.window_height + self.y_offset
        self.window = None
        self.clock = None
        self.font = None

    def update_attention_map(self, attention_map):
        self.attention_map = attention_map

    def _get_cone_grid_bounds(self):
        """Calculates the top-left corner of the vision cone in GRID coordinates."""
        head_pos = self.env.snake.body[0]
        direction = self.env.snake.cur_direction

        head_r, head_c = head_pos

        if direction == [-1, 0]:  # up
            top_grid_r = head_r - self.cone_size 
            left_grid_c = head_c - self.half_cone
        elif direction == [0, -1]:  # left
            top_grid_r = head_r - self.half_cone
            left_grid_c = head_c - self.cone_size
        elif direction == [1, 0]:  # down
            top_grid_r = head_r + 1
            left_grid_c = head_c - self.half_cone
        elif direction == [0, 1]:  # right
            left_grid_c = head_c + 1
            top_grid_r = head_r - self.half_cone

        return top_grid_r, left_grid_c

    def observation(self, obs):
        head_pos = self.env.snake.body[0]
        grid_size = self.env.grid_size
        if not (0 <= head_pos[0] < grid_size and 0 <= head_pos[1] < grid_size):
            oob_obs = np.full(
                (self.cone_pixel_size, self.cone_pixel_size, 3),
                self.oob_color,
                dtype=np.uint8,
            )
            self.last_cone_obs = oob_obs
            return oob_obs

        pad_pixels = self.cone_pixel_size
        padded_shape = (obs.shape[0] + 2 * pad_pixels, obs.shape[1] + 2 * pad_pixels, 3)
        padded_obs = np.full(padded_shape, self.oob_color, dtype=np.uint8)
        padded_obs[
            pad_pixels : pad_pixels + obs.shape[0],
            pad_pixels : pad_pixels + obs.shape[1],
        ] = obs

        top_grid_r, left_grid_c = self._get_cone_grid_bounds()
        start_row = (top_grid_r * self.env.cell_size) + pad_pixels
        start_col = (left_grid_c * self.env.cell_size) + pad_pixels

        cone_canvas = padded_obs[
            start_row : start_row + self.cone_pixel_size,
            start_col : start_col + self.cone_pixel_size,
        ]
        
        dir_tuple = tuple(self.env.snake.cur_direction)
        if dir_tuple == (0, 1):
            rotated_cone = np.rot90(cone_canvas, k=1)
        elif dir_tuple == (0, -1):
            rotated_cone = np.rot90(cone_canvas, k=3)
        elif dir_tuple == (1, 0):
            rotated_cone = np.rot90(cone_canvas, k=2)
        else:
            rotated_cone = cone_canvas

        self.last_cone_obs = np.ascontiguousarray(rotated_cone)
        expected_shape = (self.cone_pixel_size, self.cone_pixel_size, 3)
        if self.last_cone_obs.shape != expected_shape:
            print("\n--- ERROR: Inconsistent observation shape detected! ---")
            print(
                f"Expected shape: {expected_shape}, but got: {self.last_cone_obs.shape}"
            )
            print(f"Snake Head Position: {self.env.snake.body[0]}")
            print(f"Snake Direction: {self.env.snake.cur_direction}")
            # Raise an error to stop execution and inspect
            raise ValueError(
                "Observation shape mismatch. Check the logs above for context."
            )
        return self.last_cone_obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.observation(obs), reward, terminated, truncated, info

    def render(self,mode = 'human'):
        """
        Renders the environment with the vision cone highlight.
        """
        if self.env.render_mode is None:
            return
        
        game_frame = self.env._render_frame()
        if self.window is None and mode == 'human':
            pygame.init()
            pygame.display.init()
            pygame.font.init()
            self.font = pygame.font.SysFont("Arial", 20)

            self.window = pygame.display.set_mode(
                (self.window_width, self.window_height)
            )
        if self.clock is None and mode == 'human':
            self.clock = pygame.time.Clock()
        
        if self.font is None:
            pygame.font.init()
            self.font = pygame.font.SysFont('Arial',20)


        full_canvas = pygame.Surface((self.window_width, self.window_height))
        full_canvas.fill((60, 60, 60))

        game_text = self.font.render("Game Window", True, (255, 255, 255))
        vision_text = self.font.render("Snake Vision", True, (255, 255, 255))
        game_text_rect = game_text.get_rect(
            center=(self.env.window_width // 2, self.y_offset // 2)
        )
        sidebar_center_x = self.env.window_width + self.sidebar_width // 2
        vision_text_rect = vision_text.get_rect(
            center=(sidebar_center_x, self.y_offset // 2)
        )

        full_canvas.blit(game_text, game_text_rect)
        full_canvas.blit(vision_text, vision_text_rect)

        full_canvas.blit(game_frame, (0, self.y_offset))

        top_grid_r, left_grid_c = self._get_cone_grid_bounds()

        highlight = pygame.Surface(
            (self.cone_pixel_size, self.cone_pixel_size), pygame.SRCALPHA
        )
        highlight.fill((255, 255, 255, 60))
        full_canvas.blit(
            highlight, (left_grid_c * self.env.cell_size, top_grid_r * self.env.cell_size + self.y_offset)
        )

        # We draw the agent's view on the sidebar
        if self.last_cone_obs is not None:
            obs_surface = pygame.surfarray.make_surface(
                self.last_cone_obs.transpose(1, 0, 2)
            )
            sidebar_x = self.env.window_width + 10

            if self.attention_map is not None:
                # if attention Map, we overlay it on snake view
                heatmap_norm = (self.attention_map * 255).astype(np.uint8)
                heatmap_col = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

                heatmap_surface = pygame.surfarray.make_surface(
                    heatmap_col.transpose(1, 0, 2)
                )

                heatmap_surface.set_alpha(100)
                obs_surface.blit(heatmap_surface, (0, 0))

            full_canvas.blit(obs_surface, (sidebar_x, 10 + self.y_offset))

        if mode == 'human':
            self.window.blit(full_canvas, full_canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
            return None
        elif mode == 'rgb_array':
            frame = pygame.surfarray.array3d(full_canvas)
            return np.transpose(frame,(1,0,2))

    def close(self):
        if self.window is not None:
            pygame.font.quit()
            pygame.display.quit()
            pygame.quit()
        self.env.close()
