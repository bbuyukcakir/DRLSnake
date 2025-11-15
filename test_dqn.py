import numpy as np
import time
import argparse
import imageio
from snake_env import SnakeEnv, VisionConeWrapper
from agent import DQNAgent

def evaluate_agent(agent, env, num_episodes, attention=False, gif_path=None):
    """
    Runs evaluation episodes, finds the best one, and optionally records it as a GIF in a single pass.
    """
    scores = []
    best_score = -np.inf
    best_frames = []  # This will store the frames of the best episode found so far
    agent.eval()

    for i in range(num_episodes):
        current_frames = [] 
        state, info = env.reset(seed=i)
        hidden = agent.online_net.init_hidden(batch_size=1)
        hidden = (hidden[0].to(agent.device), hidden[1].to(agent.device))
        old_snake_len = env.unwrapped.snake.length -1
        step = 0        
        done = False
        stuck = False
        while not done:
            if attention:
                # Update the attention map for rendering
                attention_map = agent.online_net.get_attention_map(state)
                env.update_attention_map(attention_map)

            # If we are generating a GIF, render and capture the frame
            if gif_path:
                frame = env.render(mode='rgb_array')
                current_frames.append(frame)
            else:
                # Otherwise, just render to the screen for viewing
                env.render(mode='human')
                time.sleep(0.05)

            # Choose and perform the action (agent is in eval mode, so it's deterministic)
            action, next_hidden = agent.choose_action(state, hidden)
            next_state, _, terminated, truncated, _ = env.step(action)
            if old_snake_len == env.unwrapped.snake.length -1:
                step += 1
            else:
                old_snake_len = env.unwrapped.snake.length -1 
                step = 0
            
            if step > 300:
                done = True
                stuck = True
            else:
                done = terminated or truncated
            state = next_state
            hidden = next_hidden

        final_score = env.unwrapped.snake.length - 1 if not stuck else 0
        scores.append(final_score)
        print(f"Episode {i+1}/{num_episodes} | Final Score: {final_score}")

        if gif_path:
            imageio.mimsave(gif_path + f'_ep_{i}_{final_score}.gif', current_frames, fps=15)
        # If the current episode is the best one we've seen, replace the saved frames.
        if final_score > best_score:
            best_score = final_score
            if gif_path:
                best_frames = current_frames
            
    # Save the GIF of the best episode after all episodes are done
    if gif_path and best_frames:
        print(f"\nSaving GIF of the best episode (Score: {best_score}) to {gif_path}...")
        imageio.mimsave(gif_path + f'_best_{best_score}.gif', best_frames, fps=15)
        print("GIF saved successfully.")
            
    return scores

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and Generate GIFs for DQN Snake Agents")
    parser.add_argument("--vanilla_model", type=str, required=True, help="Path to the vanilla DQN model")
    parser.add_argument("--attention_model", type=str, required=True, help="Path to the Attention DQN model")
    parser.add_argument("--episodes", type=int, default=50, help="Number of episodes to run for evaluation")
    parser.add_argument("--vanilla_gif", type=str, default=None, help="Output path for the vanilla agent GIF (e.g., 'vanilla_dqn.gif')")
    parser.add_argument("--attention_gif", type=str, default=None, help="Output path for the attention agent GIF (e.g., 'attention_dqn.gif')")
    args = parser.parse_args()

    env = SnakeEnv(grid_size=11, render_mode="human")
    env = VisionConeWrapper(env, cone_size=7)

    print("\n--- Evaluating Vanilla DQN ---")
    vanilla_agent = DQNAgent(env, attention=False)
    vanilla_agent.load(args.vanilla_model)
    vanilla_scores = evaluate_agent(vanilla_agent, env, args.episodes, attention=False, gif_path=args.vanilla_gif)
    
    print("\n--- Evaluating Attention DQN ---")
    attention_agent = DQNAgent(env, attention=True)
    attention_agent.load(args.attention_model)
    attention_scores = evaluate_agent(attention_agent, env, args.episodes, attention=True, gif_path=args.attention_gif)

    print("\n" + "="*40)
    print("           Evaluation Complete")
    print("="*40)
    print("Vanilla DQN Agent:")
    print(f"  Mean Score: {np.mean(vanilla_scores):.2f} +/- {np.std(vanilla_scores):.2f}")
    print("\nAttention DQN Agent:")
    print(f"  Mean Score: {np.mean(attention_scores):.2f} +/- {np.std(attention_scores):.2f}")
    print("="*40)
    
    env.close()


