import torch
import torch.nn as nn
import torch.nn.functional as F
import collections
import random
import numpy as np
from torch.distributions.categorical import Categorical
from attention import CBAM


class DQNAgent:
    def __init__(
        self,
        env,
        learning_rate=1e-4,
        gamma=0.9,
        tau=0.005,
        epsilon_start=1.0,
        epsilon_end=0.005,
        epsilon_decay=10000,
        buffer_size=100000,
        batch_size=64,
        attention=False,
    ):
        self.env = env
        self.num_actions = env.action_space.n
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.is_train = True

        # Epsilon-greedy
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        inp_shape = env.observation_space.shape
        torch_in_shape = (inp_shape[2], inp_shape[0], inp_shape[1])

        if attention:
            self.online_net = AttentionDQNNetwork(torch_in_shape, self.num_actions).to(
                self.device
            )
            self.target_net = AttentionDQNNetwork(torch_in_shape, self.num_actions).to(
                self.device
            )
        else:
            self.online_net = DQNNetwork(torch_in_shape, self.num_actions).to(
                self.device
            )
            self.target_net = DQNNetwork(torch_in_shape, self.num_actions).to(
                self.device
            )  # The target net for stability.
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(
            self.online_net.parameters(), lr=learning_rate, amsgrad=True
        )
        self.replay_buffer = ReplayBuffer(buffer_size)

    def eval(self):
        self.is_train = False
        self.online_net.eval()

    def train(self):
        self.is_train = True
        self.online_net.train()

    def choose_action(self, state, hidden_state):
        """
        Chooses action with epsilon-greedy policy.
        """
        if self.is_train:
            self.epsilon = self.epsilon_end + (
                self.epsilon_start - self.epsilon_end
            ) * np.exp(-1.0 * self.steps_done / self.epsilon_decay)
            self.steps_done += 1

        # Exploration
        if random.random() < self.epsilon and self.is_train:
            action = self.env.action_space.sample()
            with torch.no_grad():
                state_tensor = (
                    torch.from_numpy(state)
                    .float()
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(self.device)
                )
                _, new_hidden_state = self.online_net(state_tensor, hidden_state)
            return action, new_hidden_state
        # Exploitation
        else:
            with torch.no_grad():
                state_tensor = (
                    torch.from_numpy(state)
                    .float()
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(self.device)
                )
                q_values, new_hidden_state = self.online_net(state_tensor, hidden_state)
                action = q_values.argmax().item()
            return action, new_hidden_state

    def learn(self):
        """
        Samples a batch from the replay buffer and performs one step of opimization.
        """
        if len(self.replay_buffer) < self.batch_size:
            return

        info = self.replay_buffer.sample(self.batch_size)
        assert len(info) == 7
        states, actions, rewards, next_states, dones = [
            i.to(self.device) for i in info[:5]
        ]
        hiddens = (info[5][0].to(self.device), info[5][1].to(self.device))
        next_hiddens = (info[6][0].to(self.device), info[6][1].to(self.device))

        q_values, _ = self.online_net(states, hiddens)
        current_q_values = q_values.gather(1, actions.unsqueeze(1))

        with torch.no_grad():
            next_q_values, _ = self.target_net(next_states, next_hiddens)
            max_next_q_values = next_q_values.max(1)[0]

        expected_q_values = rewards + (
            self.gamma * max_next_q_values * (1 - dones)
        )  # target = reward if done, else bellman
        loss = F.smooth_l1_loss(current_q_values, expected_q_values.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.online_net.parameters(), 100)
        self.optimizer.step()

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

        return loss.item()

    def update_target(self):
        target_net_stdict = self.target_net.state_dict()
        online_net_stdict = self.online_net.state_dict()
        for key in online_net_stdict:
            target_net_stdict[key] = online_net_stdict[
                key
            ] * self.tau + target_net_stdict[key] * (1 - self.tau)  # Soft update
        self.target_net.load_state_dict(target_net_stdict)

    def save(self, path):
        """
        Save the state dictionaries of both the online_net and the optimizer.
        """
        torch.save(
            {
                "online_net_stdict": self.online_net.state_dict(),
                "target_net_stdict": self.target_net.state_dict(),
                "optim_stdict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps_done": self.steps_done,
            },
            path,
        )

    def load(self, path, resume_training=False):
        """
        Loads the state dictionaries for the online and target networks.
        """
        checkpoint = torch.load(path, map_location=self.device,weights_only=False)
        self.online_net.load_state_dict(checkpoint["online_net_stdict"])

        if resume_training:
            self.target_net.load_state_dict(checkpoint["target_net_stdict"])
            self.optimizer.load_state_dict(checkpoint["optim_stdict"])
            self.epsilon = checkpoint["epsilon"]
            self.steps_done = checkpoint["steps_done"]
            self.online_net.train()
            self.target_net.eval()
            self.is_train = True
            print("Model and training state loaded to resume training.")
        else:
            self.target_net.load_state_dict(self.online_net.state_dict())
            self.target_net.eval()
            self.online_net.eval()
            self.is_train = False
            print("Model loaded for evaluation.")


class DQNNetwork(nn.Module):
    """
    Baseline DQN agent, using CNN to process visual and LSTM to provide memory.
    """

    def __init__(self, input_shape, num_actions=3):
        super(DQNNetwork, self).__init__()
        self.eyes = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
        )

        def get_conv_out_size(shape):
            with torch.no_grad():
                _in = torch.zeros(1, *shape)
                _out = self.eyes(_in)
                return int(np.prod(_out.size()))

        self.flattened_size = get_conv_out_size(input_shape)

        # Memory is needed because POMDP: we're working with a vision cone.
        self.memory = nn.LSTM(
            input_size=self.flattened_size, hidden_size=512, batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),  # Q values for each action given state.
        )

    def forward(self, x, hidden_state):
        x = self.eyes(x)
        x = x.reshape(x.size(0), -1).unsqueeze(1)  # batch_size, seq_len, features

        l_out, hidden_state = self.memory(x, hidden_state)
        x = l_out[:, -1, :]  # only the output of the final step.
        x = self.fc(x)

        return x, hidden_state

    def init_hidden(self, batch_size):
        return (torch.zeros(1, batch_size, 512), torch.zeros(1, batch_size, 512))


class AttentionDQNNetwork(DQNNetwork):
    def __init__(self, input_shape, num_actions=3):
        super(AttentionDQNNetwork, self).__init__(input_shape, num_actions)
        self.cbam = CBAM(in_channels=64)

    def forward(self, x, hidden_state):
        x = self.eyes(x)
        x = self.cbam(x)
        x = x.reshape(x.size(0), -1).unsqueeze(1)
        l_out, hidden_state = self.memory(x, hidden_state)
        x = l_out[:, -1, :]
        x = self.fc(x)

        return x, hidden_state

    def get_attention_map(self, state):
        with torch.no_grad():
            state = (
                torch.from_numpy(state)
                .float()
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.eyes[0].weight.device)
            )
            feat = self.eyes(state)
            feat = feat * self.cbam.channel_att(feat)
            map = self.cbam.spatial_att(feat)
            map = F.interpolate(
                map, size=state.shape[2:], mode="bilinear", align_corners=False
            )

            return map.cpu().numpy()[0, 0]


class ReplayBuffer:
    """
    Replay buffer for the DQN, also handles LSTM hidden states.
    """

    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, hidden, next_hidden):
        """
        Adds an experience to the buffer, converting tensors to NumPy arrays for storage.
        """
        # Convert hidden and cell states to NumPy arrays to prevent memory leaks
        h, c = hidden
        h_np = h.squeeze().cpu().numpy()
        c_np = c.squeeze().cpu().numpy()

        next_h, next_c = next_hidden
        next_h_np = next_h.squeeze().cpu().numpy()
        next_c_np = next_c.squeeze().cpu().numpy()

        self.buffer.append(
            (
                state,
                action,
                reward,
                next_state,
                done,
                (h_np, c_np),
                (next_h_np, next_c_np),
            )
        )

    # def push(self, state, action, reward, next_state, done, hidden, next_hidden):
    #     self.buffer.append(
    #         (state, action, reward, next_state, done, hidden, next_hidden)
    #     )

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        state, action, reward, next_state, done, hidden, next_hidden = zip(*batch)

        state = (
            torch.from_numpy(np.array(state)).float().permute(0, 3, 1, 2)
        )  # batch, H, W, C -> batch, C, H, W
        next_state = torch.from_numpy(np.array(next_state)).float().permute(0, 3, 1, 2)

        action = torch.tensor(action, dtype=torch.int64)
        reward = torch.tensor(reward, dtype=torch.float32)
        done = torch.tensor(done, dtype=torch.float32)

        hidden_h_np, hidden_c_np = zip(*hidden)
        hidden_batch = (
            torch.from_numpy(np.array(hidden_h_np)).float().unsqueeze(0),
            torch.from_numpy(np.array(hidden_c_np)).float().unsqueeze(0),
        )

        next_hidden_h_np, next_hidden_c_np = zip(*next_hidden)
        next_hidden_batch = (
            torch.from_numpy(np.array(next_hidden_h_np)).float().unsqueeze(0),
            torch.from_numpy(np.array(next_hidden_c_np)).float().unsqueeze(0),
        )

        return state, action, reward, next_state, done, hidden_batch, next_hidden_batch

    def __len__(self):
        return len(self.buffer)


class ActorCriticNetwork(nn.Module):
    """
    The actor-critic network for PPO, sharing the body of CNN + LSTM with two separate heads
    to calculate the action probabilities given state and the value.
    """

    def __init__(self, input_shape, num_actions=3):
        super(ActorCriticNetwork, self).__init__()
        self.eyes = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
        )

        def get_conv_out_size(shape):
            with torch.no_grad():
                _in = torch.zeros(1, *shape)
                _out = self.eyes(_in)
                return int(np.prod(_out.size()))

        self.flattened_size = get_conv_out_size(input_shape)

        self.memory = nn.LSTM(
            input_size=self.flattened_size, hidden_size=512, batch_first=True
        )

        self.actor_head = nn.Sequential(nn.Linear(512, num_actions))
        self.critic_head = nn.Sequential(nn.Linear(512, 1))

    def forward(self, x, hidden_state):
        x = self.eyes(x)
        x = x.reshape(x.size(0), -1).unsqueeze(1)

        l_out, hidden_state = self.memory(
            x, hidden_state
        )  # batch_size, seq_len, features
        x = l_out[:, -1, :]

        action_logits = self.actor_head(x)
        state_value = self.critic_head(x)

        return action_logits, state_value, hidden_state

    def init_hidden(self, batch_size):
        return (torch.zeros(1, batch_size, 512), torch.zeros(1, batch_size, 512))


class AttentionActorCriticNetwork(ActorCriticNetwork):
    def __init__(self, input_shape, num_actions=3):
        super(AttentionActorCriticNetwork, self).__init__(input_shape, num_actions)
        self.cbam = CBAM(in_channels=64)

    def forward(self, x, hidden_state):
        x = self.eyes(x)
        x = self.cbam(x)

        x = x.reshape(x.size(0), -1).unsqueeze(1)

        l_out, hidden_state = self.memory(x, hidden_state)
        x = l_out[:, -1, :]
        action_probs = self.actor_head(x)
        state_value = self.critic_head(x)

        return action_probs, state_value, hidden_state

    def get_attention_map(self, state):
        with torch.no_grad():
            state = (
                torch.from_numpy(state)
                .float()
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.eyes[0].weight.device)
            )
            feat = self.eyes(state)
            feat = feat * self.cbam.channel_att(feat)
            map = self.cbam.spatial_att(feat)
            map = F.interpolate(
                map, size=state.shape[2:], mode="bilinear", align_corners=False
            )

            return map.squeeze().cpu().numpy()


class PPOAgent:
    def __init__(
        self,
        env,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        epochs_per_update=10,
        batch_size=64,
        attention=False,
    ):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        print(f"Using device {self.device}")
        self.attention_map = None
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_epsilon
        self.epochs_per_update = epochs_per_update
        self.batch_size = batch_size
        self.is_train = True

        inp_shape = env.observation_space.shape
        torch_in_shape = (inp_shape[2], inp_shape[0], inp_shape[1])
        num_actions = env.action_space.n
        if attention:
            self.actor_critic_net = AttentionActorCriticNetwork(
                torch_in_shape, num_actions
            ).to(self.device)
        else:
            self.actor_critic_net = ActorCriticNetwork(torch_in_shape, num_actions).to(
                self.device
            )

        self.optim = torch.optim.AdamW(
            self.actor_critic_net.parameters(), lr=learning_rate, amsgrad=True
        )

        # On-policy rollout storage

        self.storage = {
            "states": [],
            "actions": [],
            "log_probs": [],
            "values": [],
            "rewards": [],
            "dones": [],
            "hiddens": [],
        }

    def eval(self):
        self.is_train = False
        self.actor_critic_net.eval()

    def train(self):
        self.is_train = True
        self.actor_critic_net.train()

    def store_transition(self, state, action, log_prob, value, reward, done, hidden):
        self.storage["states"].append(state)
        self.storage["actions"].append(action)
        self.storage["log_probs"].append(log_prob.item())
        self.storage["values"].append(value.item())
        self.storage["rewards"].append(reward)
        self.storage["dones"].append(done)
        self.storage["hiddens"].append(hidden)

    def clear_storage(self):
        for key in self.storage:
            self.storage[key].clear()

    def get_action_value(self, state, hidden_state):
        with torch.no_grad():
            state_tensor = (
                torch.from_numpy(state)
                .float()
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
            logits, value, next_hidden = self.actor_critic_net(
                state_tensor, hidden_state
            )

            dist = Categorical(logits = logits)
            if self.is_train:
                action = dist.sample()  # Stochastic policy if training
            else:
                action = torch.argmax(
                    logits, dim=-1
                )  # Choose the most probable action if eval
            log_prob = dist.log_prob(action)

        return action.item(), log_prob, value, next_hidden

    def calculate_advantage_return(self, last_next_state, last_hidden_state):
        """
        Here we calculate the advantages and the returns for the rollout using GAE.
        This function works backwards in time on the rollout.
        """
        with torch.no_grad():
            last_next_state = (
                torch.from_numpy(last_next_state)
                .float()
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
            # This is the bootstrapping thing. The name still doesn't make any sense though.
            _, last_value, _ = self.actor_critic_net(last_next_state, last_hidden_state)
            advantages = torch.zeros_like(torch.tensor(self.storage["rewards"]),dtype=torch.float32).to(
                self.device
            )
            next_advantage = 0.0

            for t in reversed(range(len(self.storage["rewards"]))):
                if t == len(self.storage["rewards"]) - 1:
                    next_non_terminal = 1.0 - self.storage["dones"][t]
                    next_value = last_value
                else:
                    next_non_terminal = 1.0 - self.storage["dones"][t + 1]
                    next_value = self.storage["values"][t + 1]
                reward_t = self.storage["rewards"][t]
                value_t = self.storage["values"][t]
                delta = (
                    reward_t + self.gamma * next_value * next_non_terminal - value_t
                )  # essentially `\delta_t = r_t + \gamma*V(s_t) - V(s_t)`

                # And the advantage at t is the delta + discounted advantage from the next step.
                # A_t = delta_t + gamma * lambda * A_t+1
                advantages[t] = next_advantage = (
                    delta
                    + self.gamma * self.gae_lambda * next_non_terminal * next_advantage
                )

            returns = advantages + torch.tensor(self.storage["values"]).to(self.device)

            return advantages, returns

    def update(self, last_next_state, last_hidden_state):
        advantages, returns = self.calculate_advantage_return(
            last_next_state, last_hidden_state
        )
        # Advantage normalization for more stable training
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        states = (
            torch.from_numpy(np.array(self.storage["states"]))
            .float()
            .permute(0, 3, 1, 2)
            .to(self.device)
        )
        actions = torch.tensor(self.storage["actions"]).to(self.device)
        log_prob_old = torch.tensor(self.storage["log_probs"]).to(self.device)
        values_old = torch.tensor(self.storage['values']).to(self.device)

        all_policy_losses, all_value_losses, all_entropy_losses = [], [], []

        for _ in range(self.epochs_per_update):
            hidden = self.actor_critic_net.init_hidden(batch_size=self.batch_size)
            hidden = (hidden[0].to(self.device), hidden[1].to(self.device))
            for start in range(0, len(self.storage["rewards"]), self.batch_size):
                end = start + self.batch_size
                b_states = states[start:end]
                b_actions = actions[start:end]
                b_log_prob_old = log_prob_old[start:end]
                b_advantages = advantages[start:end]
                b_returns = returns[start:end]
                b_values_old = values_old[start:end]

                new_logits, new_values, new_hidden = self.actor_critic_net(
                    b_states, hidden
                )
                hidden = (new_hidden[0].detach(), new_hidden[1].detach())
                dist = Categorical(logits=new_logits)
                new_log_probs = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - b_log_prob_old)
                term1 = ratio * b_advantages
                term2 = (
                    torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
                    * b_advantages
                )
                policy_loss = -torch.min(term1, term2).mean()

                # Value Clipping for even more stability.
                new_values = new_values.squeeze()
                value_loss_unclipped = F.mse_loss(new_values, b_returns)
                values_clipped = b_values_old + torch.clamp(new_values - b_values_old, -self.clip_eps, self.clip_eps)
                value_loss = F.mse_loss(values_clipped, b_returns)
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss)
                loss = policy_loss + value_loss - 0.005 * entropy

                all_policy_losses.append(policy_loss.item())
                all_value_losses.append(value_loss.item())
                all_entropy_losses.append(entropy.item())

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic_net.parameters(), 0.5)
                self.optim.step()
        self.clear_storage()

        return (
            np.mean(all_policy_losses),
            np.mean(all_value_losses),
            np.mean(all_entropy_losses),
        )

    def save(self, path):
        torch.save(
            {
                "actor_critic_stdict": self.actor_critic_net.state_dict(),
                "optimizer_stdict": self.optim.state_dict(),
            },
            path,
        )

    def load(self, path, resume_training=False):
        ckpt = torch.load(path, map_location=self.device,weights_only=False)
        self.actor_critic_net.load_state_dict(ckpt["actor_critic_stdict"])

        if resume_training:
            self.optim.load_state_dict(ckpt["optimizer_stdict"])
            self.train()
            print("Model and training state loaded to resume training.")
        else:
            self.eval()
