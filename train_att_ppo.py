import numpy as np
from collections import deque
import os
from snake_env import SnakeEnv, VisionConeWrapper
from agent import PPOAgent
from torch.utils.tensorboard import SummaryWriter

os.makedirs("models/att_ppo/", exist_ok=True)
all_ep_scores = deque(maxlen=100)  # look at the mean reward of the last 100 episodes
best_avg_score = -np.inf
global_step = 0
cur_eps_completed = 0

if __name__ == "__main__":
    TOTAL_STEPS = 4_000_000
    ROLLOUT_LEN = 2048 * 2
    NUM_UPDDATES = TOTAL_STEPS // ROLLOUT_LEN
    INITIAL_LR = 1e-4
    FINAL_LR = 1e-5
    writer = SummaryWriter(comment="_att_ppo_snake")

    env = SnakeEnv(grid_size=11, render_mode=None)
    env = VisionConeWrapper(env, cone_size=7)

    agent = PPOAgent(
        env,
        learning_rate=INITIAL_LR,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.23,
        epochs_per_update=15,
        batch_size=128,
        attention=True,
    )
    agent.train()
    # agent.load('models/att_ppo/best_model.pth',resume_training=True)
    
    # On-policy Training Loop
    state, info = env.reset()
    hidden = agent.actor_critic_net.init_hidden(batch_size=1)
    hidden = (hidden[0].to(agent.device), hidden[1].to(agent.device))
    current_episode_reward = 0
    cur_ep_steps = 0
    for update in range(NUM_UPDDATES):
        # collect data
        scores_rollout = []
        rewards_rollout = []

        # lr scheduling
        frac = 1.0 - (update - 1.) / NUM_UPDDATES
        agent.optim.param_groups[0]['lr'] = frac * INITIAL_LR + (1. - frac) * FINAL_LR

        for step in range(ROLLOUT_LEN):
            global_step += 1
            cur_ep_steps += 1
            env.render()

            action, log_prob, value, next_hidden = agent.get_action_value(state, hidden)
            at_map = agent.actor_critic_net.get_attention_map(state)
            env.update_attention_map(at_map)

            next_state, reward, terminated, truncated, _ = env.step(action)
            current_episode_reward += reward
            done = terminated or truncated

            agent.store_transition(state, action, log_prob, value, reward, done, hidden)
            state = next_state
            hidden = next_hidden

            if done:
                cur_eps_completed += 1
                final_score = (
                    env.unwrapped.snake.length - 1
                )  # using snake length as reward
                writer.add_scalar("per_step/score", final_score, global_step)
                writer.add_scalar(
                    "per_step/reward", current_episode_reward, global_step
                )
                writer.add_scalar("per_step/episode_length", cur_ep_steps, global_step)

                writer.add_scalar("per_episode/score", final_score, cur_eps_completed)
                writer.add_scalar(
                    "per_episode/reward", current_episode_reward, cur_eps_completed
                )
                writer.add_scalar(
                    "per_episode/episode_length", cur_ep_steps, cur_eps_completed
                )

                scores_rollout.append(final_score)
                rewards_rollout.append(current_episode_reward)
                all_ep_scores.append(final_score)

                if len(all_ep_scores) == all_ep_scores.maxlen:
                    current_avg_score = np.mean(all_ep_scores)
                    writer.add_scalar(
                        "per_episode/avg_score_100_episodes",
                        current_avg_score,
                        cur_eps_completed,
                    )
                    if current_avg_score > best_avg_score:
                        best_avg_score = current_avg_score
                        agent.save("models/att_ppo/best_model.pth")
                        
                current_episode_reward = 0
                cur_ep_steps = 0
                state, info = env.reset()
                hidden = agent.actor_critic_net.init_hidden(batch_size=1)
                hidden = (hidden[0].to(agent.device), hidden[1].to(agent.device))

        policy_loss, value_loss, entropy_loss = agent.update(state, hidden)

        writer.add_scalar("losses/policy_loss", policy_loss, update)
        writer.add_scalar("losses/value_loss", value_loss, update)
        writer.add_scalar("losses/entropy_loss", entropy_loss, update)

        if len(scores_rollout) > 0:
            avg_score = np.mean(scores_rollout)
            avg_reward = np.mean(rewards_rollout)
            print(
                f"Update {update + 1}/{NUM_UPDDATES} | Avg Score: {avg_score:.2f} | Avg Reward: {avg_reward:.2f}"
            )

        

    print("Training Complete")
    writer.close()
    env.close()
