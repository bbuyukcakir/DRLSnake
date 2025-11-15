from collections import deque
import os


import numpy as np
from snake_env import SnakeEnv, VisionConeWrapper
from agent import DQNAgent
from itertools import count
from torch.utils.tensorboard import SummaryWriter

os.makedirs("models/att_dqn/", exist_ok=True)

if __name__ == "__main__":
    NUM_EPISODES = 10000
    writer = SummaryWriter(comment="_att_dqn_snake")
    INITIAL_LR = 1e-4
    FINAL_LR = 1e-5
    env = SnakeEnv(grid_size=11, render_mode='human')
    env = VisionConeWrapper(env, cone_size=7)

    agent = DQNAgent(
        env,
        learning_rate=INITIAL_LR,
        gamma=0.99,
        tau=0.005,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=30000,
        buffer_size=50000,
        batch_size=128,
        attention=True,
    )

    global_step = 0
    rewards_window = deque(maxlen=100)
    best_avg_score = -np.inf

    # Train
    for ep in range(NUM_EPISODES):
        frac = 1 - (ep - 1) / NUM_EPISODES
        agent.optimizer.param_groups[0]['lr'] = frac * INITIAL_LR + (1 - frac) * FINAL_LR
        agent.train()
        state, info = env.reset()
        hidden = agent.online_net.init_hidden(batch_size=1)
        hidden = (hidden[0].to(agent.device), hidden[1].to(agent.device))

        episode_reward = 0
        final_score = 0

        for t in count():
            global_step += 1
            env.render()
            # Choose action
            action, next_hidden = agent.choose_action(state, hidden)
            at_map = agent.online_net.get_attention_map(state)
            env.update_attention_map(at_map)

            # Take the action
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated  # Truncation not enabled for SnakeEnv

            agent.replay_buffer.push(
                state,
                action,
                reward,
                next_state,
                done,
                (hidden[0].detach(), hidden[1].detach()),
                (next_hidden[0].detach(), next_hidden[1].detach()),
            )
            state = next_state
            hidden = next_hidden

            loss = agent.learn()
            if loss is not None:
                writer.add_scalar("losses/td_loss", loss, global_step)
            agent.update_target()

            if done:
                final_score = env.unwrapped.snake.length - 1
                break

        rewards_window.append(final_score)
        writer.add_scalar("per_step/score", final_score, global_step)
        writer.add_scalar("per_step/reward", episode_reward, global_step)
        writer.add_scalar("per_step/episode_length", t + 1, global_step)
        writer.add_scalar("per_step/epsilon", agent.epsilon, global_step)

        writer.add_scalar("per_episode/score", final_score, ep + 1)
        writer.add_scalar("per_episode/reward", episode_reward, ep + 1)
        writer.add_scalar("per_episode/episode_length", t + 1, ep + 1)

        print(
            f"Episode {ep + 1} | Total reward: {episode_reward:.2f} | Epsilon: {agent.epsilon:.2f} | Total steps: {agent.steps_done} | {len(agent.replay_buffer)}"
        )

        if len(rewards_window) == rewards_window.maxlen:
            avg_score = np.mean(rewards_window)
            writer.add_scalar("per_episode/avg_score_100_episodes", avg_score, ep)
            if avg_score > best_avg_score:
                best_avg_score = avg_score
                agent.save("models/att_dqn/best_model.pth")

print("Training complete.")
writer.close()
env.close()
