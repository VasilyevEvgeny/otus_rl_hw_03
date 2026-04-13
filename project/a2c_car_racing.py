import os
import warnings
from dataclasses import dataclass

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import A2C
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecFrameStack,
    VecTransposeImage,
)


@dataclass
class Config:
    env_name: str = "CarRacing-v3"
    seed: int = 42
    total_timesteps: int = 7_200_000
    n_envs: int = 8
    n_steps: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 7e-4
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_advantage: bool = True
    action_repeat: int = 2
    frame_stack: int = 4
    rolling_window: int = 100
    results_dir: str = "results"


class GrayScaleObservation(gym.ObservationWrapper):

    def __init__(self, env):
        super().__init__(env)
        obs_shape = self.observation_space.shape[:2] + (1,)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=obs_shape, dtype=np.uint8
        )

    def observation(self, obs):
        gray = np.dot(obs[..., :3], [0.2989, 0.5870, 0.1140])
        return gray[:, :, np.newaxis].astype(np.uint8)


class CropObservation(gym.ObservationWrapper):

    def __init__(self, env):
        super().__init__(env)
        old = self.observation_space
        new_shape = (84,) + old.shape[1:]
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=new_shape, dtype=np.uint8
        )

    def observation(self, obs):
        return obs[:84]


class RewardLoggerCallback(BaseCallback):
    def __init__(self, total_timesteps: int, rolling_window: int = 100):
        super().__init__()
        self.episode_rewards: list[float] = []
        self.pbar = None
        self.total_timesteps = total_timesteps
        self.rolling_window = rolling_window

    def _on_training_start(self):
        from tqdm import tqdm
        self.pbar = tqdm(total=self.total_timesteps, desc="A2C Training")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                r = info["episode"]["r"]
                self.episode_rewards.append(r)
                n = len(self.episode_rewards)
                avg = np.mean(self.episode_rewards[-self.rolling_window:])
                if self.pbar is not None:
                    self.pbar.set_postfix(ep=n, reward=f"{r:.1f}", avg=f"{avg:.1f}")
        if self.pbar is not None:
            self.pbar.n = self.num_timesteps
            self.pbar.refresh()
        return True

    def _on_training_end(self):
        if self.pbar is not None:
            self.pbar.close()


def make_env(env_name: str, seed: int, idx: int, action_repeat: int):
    def _init():
        env = gym.make(env_name, continuous=True, render_mode="rgb_array")
        env = CropObservation(env)
        env = GrayScaleObservation(env)
        if action_repeat > 1:
            env = MaxAndSkipEnv(env, skip=action_repeat)
        env = Monitor(env)
        env.reset(seed=seed + idx)
        return env
    return _init


def linear_schedule(initial_lr: float):
    def schedule(progress_remaining: float) -> float:
        return progress_remaining * initial_lr
    return schedule


def train(cfg: Config):
    env = SubprocVecEnv([
        make_env(cfg.env_name, cfg.seed, i, cfg.action_repeat)
        for i in range(cfg.n_envs)
    ])
    env = VecFrameStack(env, n_stack=cfg.frame_stack)
    env = VecTransposeImage(env)

    model = A2C(
        "CnnPolicy",
        env,
        n_steps=cfg.n_steps,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        learning_rate=linear_schedule(cfg.lr),
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        normalize_advantage=cfg.normalize_advantage,
        seed=cfg.seed,
        verbose=0,
    )

    callback = RewardLoggerCallback(cfg.total_timesteps, cfg.rolling_window)
    model.learn(total_timesteps=cfg.total_timesteps, callback=callback,
                log_interval=None)

    os.makedirs(cfg.results_dir, exist_ok=True)
    model.save(os.path.join(cfg.results_dir, "a2c_car_racing"))

    env.close()
    return callback.episode_rewards


def evaluate(cfg: Config, n_episodes: int = 20):
    model = A2C.load(os.path.join(cfg.results_dir, "a2c_car_racing"))

    raw_env = gym.make(cfg.env_name, continuous=True, render_mode="rgb_array")
    raw_env = CropObservation(raw_env)
    raw_env = GrayScaleObservation(raw_env)
    raw_env = Monitor(raw_env)
    from stable_baselines3.common.vec_env import DummyVecEnv
    env = DummyVecEnv([lambda: raw_env])
    env = VecFrameStack(env, n_stack=cfg.frame_stack)
    env = VecTransposeImage(env)

    rewards = []
    for _ in range(n_episodes):
        obs = env.reset()
        total = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total += reward[0]
        rewards.append(total)

    env.close()

    print(f"\nA2C Evaluation over {n_episodes} episodes:")
    print(f"  Mean reward : {np.mean(rewards):.1f}")
    print(f"  Std reward  : {np.std(rewards):.1f}")
    print(f"  Min / Max   : {np.min(rewards):.1f} / {np.max(rewards):.1f}")
    return rewards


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
    ax.set_title("A2C — CarRacing: Reward per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.results_dir, "a2c_reward_per_episode.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(episodes, rolling_avg, color="red", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Mean Reward (last {cfg.rolling_window} episodes)")
    ax.set_title("A2C — CarRacing: Rolling Average Reward")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.results_dir, "a2c_rolling_avg_reward.png"), dpi=150)
    plt.close(fig)

    print(f"A2C plots saved to {cfg.results_dir}/")


if __name__ == "__main__":
    cfg = Config()
    episode_rewards = train(cfg)
    plot_results(episode_rewards, cfg)
    evaluate(cfg)
