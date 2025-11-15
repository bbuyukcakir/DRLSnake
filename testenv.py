import gymnasium as gym
from snake_env import SnakeEnv, VisionConeWrapper # Import the wrapper
import time

# Create the base environment
env = SnakeEnv(render_mode="human")
# Wrap it with our VisionConeWrapper
env = VisionConeWrapper(env)

# Reset the environment
obs, info = env.reset(seed=42)

for step in range(1000):
    env.render()
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print("Episode finished. Resetting environment.")
        obs, info = env.reset()
    time.sleep(0.1)

env.close()
print("Test finished.")