# Attentive & Explainable DRL for Snake

This project explores the performance of Deep Reinforcement Learning (DRL) agents in a custom, partially observable Snake environment. It compares off-policy (DQN) and on-policy (PPO) algorithms and investigates the impact of an integrated attention mechanism (CBAM) on performance. The end goal is to create a baseline project that can be extended with Explainable AI (XAI) techniques.

## The Environment

The project features a custom, pixel-based Snake environment built from scratch using Gymnasium and Pygame.

A key feature is its **partially observable** nature. The agent does not see the full game grid. Instead, its perception is limited to a small, forward-facing "vision cone." This wrapper returns a fixed-size pixel patch that is always rotated so that "forward" is "up" from the agent's perspective, making the task a Partially Observable Markov Decision Process (POMDP).

## Agent Architectures

To handle the POMDP nature of the task, all agents use a recurrent architecture featuring a CNN "eye" to process visual input and an LSTM "memory" to integrate information over time. Four distinct agents were implemented and compared:

* **DQN:** A value-based, off-policy agent using a Replay Buffer and a target network.
* **Attention DQN:** The DQN architecture augmented with a Convolutional Block Attention Module (CBAM) inserted after the convolutional layers.
* **PPO:** A policy-gradient, on-policy agent optimized for stability using techniques like Generalized Advantage Estimation (GAE) and a linear learning rate schedule.
* **Attention PPO:** The PPO Actor-Critic architecture augmented with a CBAM module.

## Key Research Questions

This project set out to answer two primary questions:

1.  How do off-policy (DQN) and on-policy (PPO) algorithms compare on this task in terms of sample efficiency and final asymptotic performance?
2.  What is the impact of adding an attention mechanism (CBAM) to each agent's architecture?

## Final Results

All agents were trained for 5 million environment steps. Final performance was evaluated over 50 test episodes. The evaluation terminates an episode and assigns a score of 0 if the agent does not eat food for 300 consecutive steps, penalizing "lazy" or suboptimal policies.

| **Agent** | **Algorithm** | **Mean Score** | **Std. Dev.** |
| :--- | :--- | :--- | :--- |
| Vanilla DQN | Off-Policy | 16.05 | 6.65 |
| **Attention DQN** | Off-Policy | **22.18** | 8.86 |
| Vanilla PPO | On-Policy | 14.76 | 11.54 |
| **Attention PPO** | On-Policy | **22.31** | 10.67 |

## Conclusions

The results provide a clear and compelling story.

1.  **Attention is the Dominant Factor:** The single biggest driver of performance was the inclusion of the CBAM attention module. For both DQN and PPO, adding attention boosted the final mean score from the 14-16 range to over 22, an improvement of ~40-50%.
2.  **Peak Performance is Algorithm-Agnostic:** With the help of attention, both the on-policy PPO and off-policy DQN agents were able to achieve a similar, high level of performance. This suggests that the architectural enhancement was more critical for finding an optimal policy than the choice of learning algorithm itself.
3.  **Attention Increased Sample Efficiency:** The CBAM helped both methods reach a better performance faster, even in this simplistic environment without much noise, which presents a valuable avenue to explore going forward.

| **DQN Training Curves** | **PPO Training Curves** |
| :--- | :--- |
|![](src/dqncurves.png) | ![](src/ppocurves.png) |


## Agent Performance Showcase

Here are the best-performing runs from each of the four trained agents. The evaluation environment penalizes agents for inaction (not eating for 300 steps) to discourage suboptimal "wiggling" policies.

| **Vanilla DQN** (Mean: 16.05) | **Attention DQN** (Mean: 22.18) |
| :--- | :--- |
| ![](src/dqn_best_30.gif) | ![](src/att_dqn_best_41.gif) |

| **Vanilla PPO** (Mean: 14.76) | **Attention PPO** (Mean: 22.31) |
| :--- | :--- |
| ![](src/ppo_best_34.gif) | ![](src/att_ppo_best_38.gif) |

## Future Research Directions

This project serves as a strong foundation for future research in DRL and XAI:

* **Implement Proprioceptive Map:** Enhance the agent's observation by adding a fourth "body awareness" channel to the input. This `7x7x1` map, centered and rotated on the snake's head, would explicitly inform the agent of its own body's nearby position.
* **Vision Transformer (ViT):** Implement a ViT as an alternative attention mechanism to compare against CBAM.
* **Explainable AI (SHAP):** Integrate SHAP to get more detailed, feature-level attributions for the agent's actions.
* **Model-Based RL:** Explore adding a learned "world model" and a planning algorithm like MCTS to allow the agent to "think ahead" during gameplay.
* **Evolutionary RL:** Investigate hybrid optimization methods by combining PPO with a Genetic Algorithm to enhance global exploration.
* **Prototype-Based Reasoning:** Implement a network that makes decisions by comparing the current state to a learned library of archetypal situations ("prototypes").
* **Energy-Based Models (EBMs):** Re-frame the learned Q-function as an energy landscape to generate powerful counterfactual explanations.