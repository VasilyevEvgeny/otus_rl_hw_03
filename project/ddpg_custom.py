import os
import random
import warnings
from collections import deque
from dataclasses import dataclass

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


@dataclass
class Config:
    env_name: str = "CarRacing-v3"
    seed: int = 42
    total_timesteps: int = 500_000
    max_steps: int = 1000
    gamma: float = 0.99
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    tau: float = 5e-3
    batch_size: int = 64
    buffer_size: int = 10_000
    train_freq: int = 16
    learning_starts: int = 5000
    noise_std: float = 0.2
    noise_decay: float = 0.9999
    noise_min: float = 0.02
    action_repeat: int = 2
    frame_stack: int = 4
    img_h: int = 84
    img_w: int = 96
    rolling_window: int = 100
    results_dir: str = "results"


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    cropped = frame[:84, :, :]
    gray = np.dot(cropped[..., :3], [0.2989, 0.5870, 0.1140])
    return gray.astype(np.uint8)


class FrameStack:
    def __init__(self, n: int):
        self.n = n
        self.frames: deque[np.ndarray] = deque(maxlen=n)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        processed = preprocess_frame(frame)
        for _ in range(self.n):
            self.frames.append(processed)
        return self._get()

    def step(self, frame: np.ndarray) -> np.ndarray:
        processed = preprocess_frame(frame)
        self.frames.append(processed)
        return self._get()

    def _get(self) -> np.ndarray:
        return np.stack(self.frames, axis=0).astype(np.float32) / 255.0


def env_step_repeat(env, action, n_repeat, stacker):
    total_reward = 0.0
    done = False
    for _ in range(n_repeat):
        obs, reward, terminated, truncated, _ = env.step(action)
        state = stacker.step(obs)
        total_reward += reward
        done = terminated or truncated
        if done:
            break
    return state, total_reward, done


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: deque[tuple] = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


def layer_init(layer, std=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class CNNFeatures(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(in_channels, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            layer_init(nn.Linear(64 * 7 * 8, 512)),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class Actor(nn.Module):
    def __init__(self, in_channels: int, action_dim: int):
        super().__init__()
        self.features = CNNFeatures(in_channels)
        self.head = layer_init(nn.Linear(512, action_dim), std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        raw = self.head(feat)
        steering = torch.tanh(raw[:, 0:1])
        gas = torch.sigmoid(raw[:, 1:2])
        brake = torch.sigmoid(raw[:, 2:3])
        return torch.cat([steering, gas, brake], dim=1)


class Critic(nn.Module):
    def __init__(self, in_channels: int, action_dim: int):
        super().__init__()
        self.features = CNNFeatures(in_channels)
        self.q_head = nn.Sequential(
            layer_init(nn.Linear(512 + action_dim, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        feat = self.features(state)
        x = torch.cat([feat, action], dim=1)
        return self.q_head(x)


class DDPGAgent:
    def __init__(self, in_channels: int, action_dim: int, cfg: Config):
        self.cfg = cfg
        self.device = torch.device("cpu")

        self.actor = Actor(in_channels, action_dim).to(self.device)
        self.actor_target = Actor(in_channels, action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(in_channels, action_dim).to(self.device)
        self.critic_target = Critic(in_channels, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.noise_std = cfg.noise_std
        self.step_count = 0

    def act(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_t = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy()[0]

        if not deterministic:
            noise = np.random.normal(0, self.noise_std, size=action.shape)
            action = action + noise

        action[0] = np.clip(action[0], -1.0, 1.0)
        action[1] = np.clip(action[1], 0.0, 1.0)
        action[2] = np.clip(action[2], 0.0, 1.0)
        return action

    def learn(self):
        if len(self.buffer) < self.cfg.batch_size:
            return
        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.cfg.batch_size
        )
        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).to(self.device)
        rewards_t = torch.from_numpy(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        dones_t = torch.from_numpy(dones).unsqueeze(1).to(self.device)

        with torch.no_grad():
            next_actions = self.actor_target(next_states_t)
            target_q = self.critic_target(next_states_t, next_actions)
            target = rewards_t + self.cfg.gamma * target_q * (1.0 - dones_t)

        current_q = self.critic(states_t, actions_t)
        critic_loss = nn.functional.mse_loss(current_q, target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        predicted_actions = self.actor(states_t)
        actor_loss = -self.critic(states_t, predicted_actions).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

    def _soft_update(self, source: nn.Module, target: nn.Module):
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(self.cfg.tau * sp.data + (1.0 - self.cfg.tau) * tp.data)

    def step(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)
        self.step_count += 1
        if self.step_count > self.cfg.learning_starts and \
                self.step_count % self.cfg.train_freq == 0:
            self.learn()

    def decay_noise(self):
        self.noise_std = max(self.cfg.noise_min,
                             self.noise_std * self.cfg.noise_decay)

    def save(self, path: str):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)


def train(cfg: Config):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = gym.make(cfg.env_name, continuous=True)
    action_dim = env.action_space.shape[0]

    agent = DDPGAgent(cfg.frame_stack, action_dim, cfg)
    stacker = FrameStack(cfg.frame_stack)

    episode_rewards: list[float] = []
    total_steps = 0

    pbar = tqdm(total=cfg.total_timesteps, desc="DDPG Custom")

    while total_steps < cfg.total_timesteps:
        obs, _ = env.reset(seed=cfg.seed + len(episode_rewards))
        state = stacker.reset(obs)
        total_reward = 0.0

        for _ in range(cfg.max_steps):
            action = agent.act(state)
            next_state, reward, done = env_step_repeat(
                env, action, cfg.action_repeat, stacker
            )

            agent.step(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            total_steps += 1
            pbar.update(1)

            if done or total_steps >= cfg.total_timesteps:
                break

        agent.decay_noise()
        episode_rewards.append(total_reward)

        avg = np.mean(episode_rewards[-cfg.rolling_window:])
        pbar.set_postfix(ep=len(episode_rewards), reward=f"{total_reward:.1f}",
                         avg=f"{avg:.1f}")

    pbar.close()
    env.close()

    os.makedirs(cfg.results_dir, exist_ok=True)
    agent.save(os.path.join(cfg.results_dir, "ddpg_custom.pth"))

    return episode_rewards


def plot_results(episode_rewards, cfg: Config):
    os.makedirs(cfg.results_dir, exist_ok=True)
    episodes = range(1, len(episode_rewards) + 1)

    rolling_avg = []
    for i in range(len(episode_rewards)):
        window = episode_rewards[max(0, i - cfg.rolling_window + 1):i + 1]
        rolling_avg.append(np.mean(window))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(episodes, episode_rewards, alpha=0.3, label="Episode reward")
    ax.plot(episodes, rolling_avg, color="red", linewidth=2,
            label=f"Rolling avg ({cfg.rolling_window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title("DDPG Custom — CarRacing: Reward per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.results_dir, "ddpg_custom_reward_per_episode.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(episodes, rolling_avg, color="red", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Mean Reward (last {cfg.rolling_window} episodes)")
    ax.set_title("DDPG Custom — CarRacing: Rolling Average Reward")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.results_dir, "ddpg_custom_rolling_avg_reward.png"), dpi=150)
    plt.close(fig)

    np.save(os.path.join(cfg.results_dir, "ddpg_custom_rewards.npy"),
            np.array(episode_rewards))

    print(f"DDPG Custom plots saved to {cfg.results_dir}/")


if __name__ == "__main__":
    cfg = Config()
    episode_rewards = train(cfg)
    plot_results(episode_rewards, cfg)
