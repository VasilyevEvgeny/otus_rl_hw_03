import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rolling_average(rewards, window=100):
    avg = []
    for i in range(len(rewards)):
        w = rewards[max(0, i - window + 1):i + 1]
        avg.append(np.mean(w))
    return avg


def main():
    results_dir = "results"
    custom_path = os.path.join(results_dir, "ddpg_custom_rewards.npy")
    sb3_path = os.path.join(results_dir, "ddpg_sb3_rewards.npy")

    if not os.path.exists(custom_path):
        print(f"Error: {custom_path} not found. Run ddpg_custom.py first.")
        sys.exit(1)
    if not os.path.exists(sb3_path):
        print(f"Error: {sb3_path} not found. Run ddpg_car_racing.py first.")
        sys.exit(1)

    custom_rewards = np.load(custom_path)
    sb3_rewards = np.load(sb3_path)

    custom_avg = rolling_average(custom_rewards)
    sb3_avg = rolling_average(sb3_rewards)

    print(f"DDPG Custom:  {len(custom_rewards)} episodes, "
          f"final avg = {custom_avg[-1]:.1f}")
    print(f"DDPG SB3:     {len(sb3_rewards)} episodes, "
          f"final avg = {sb3_avg[-1]:.1f}")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(1, len(custom_avg) + 1), custom_avg,
            color="blue", linewidth=2, label="DDPG Custom")
    ax.plot(range(1, len(sb3_avg) + 1), sb3_avg,
            color="orange", linewidth=2, label="DDPG Stable Baselines3")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Rolling Average Reward (100 episodes)")
    ax.set_title("DDPG Comparison: Custom vs Stable Baselines3")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "ddpg_comparison.png"), dpi=150)
    plt.close(fig)

    print(f"Comparison plot saved to {results_dir}/ddpg_comparison.png")


if __name__ == "__main__":
    main()
