# A2C & DDPG — Car Racing

Policy-based agents (A2C, DDPG) for the [CarRacing-v3](https://gymnasium.farama.org/environments/box2d/car_racing/) environment from Gymnasium.

A2C built with [Stable Baselines3](https://stable-baselines3.readthedocs.io/). DDPG presented in two variants: SB3 and self-written implementation.

## Results

### A2C (SB3) — Rolling Average Reward

A2C with 8 parallel environments reached **rolling avg ~500-600** over 14,000 episodes (7.2M timesteps). The agent confidently completes most of the track.

![A2C Reward per episode](project/results/a2c_reward_per_episode.png)

![A2C Rolling average reward](project/results/a2c_rolling_avg_reward.png)

### DDPG (SB3) — Rolling Average Reward

SB3 DDPG plateaued at **avg ~-80** over 1,000 episodes (500k timesteps). The agent failed to learn to follow the track.

![DDPG SB3 Reward per episode](project/results/ddpg_reward_per_episode.png)

![DDPG SB3 Rolling average reward](project/results/ddpg_rolling_avg_reward.png)

### DDPG (Custom) — Rolling Average Reward

Custom DDPG showed a similar result: **avg ~-78**, slightly better than SB3 in early episodes, but equally unable to learn.

![DDPG Custom Reward per episode](project/results/ddpg_custom_reward_per_episode.png)

![DDPG Custom Rolling average reward](project/results/ddpg_custom_rolling_avg_reward.png)

### DDPG Comparison: Custom vs SB3

Both DDPG implementations showed comparable results (~-80), confirming that the issue lies in the algorithm itself, not the implementation.

![DDPG Comparison](project/results/ddpg_comparison.png)

### Agent demos (A2C)

| Episode 1 | Episode 2 |
|:---------:|:---------:|
| ![ep1](project/results/gifs/a2c/episode_1.gif) | ![ep2](project/results/gifs/a2c/episode_2.gif) |

| Episode 3 | Episode 4 |
|:---------:|:---------:|
| ![ep3](project/results/gifs/a2c/episode_3.gif) | ![ep4](project/results/gifs/a2c/episode_4.gif) |

## Analysis: A2C vs DDPG

### Summary

| Algorithm     | Best Rolling Avg | Final Rolling Avg | Episodes |
|---------------|------------------|-------------------|----------|
| A2C (SB3)     | ~600             | ~500              | ~14 000  |
| DDPG (SB3)    | ~-38             | ~-80              | ~1 000   |
| DDPG (Custom) | ~-8              | ~-78              | ~1 000   |

### Why DDPG performs significantly worse than A2C on CarRacing

**1. Single environment vs 8 parallel**

A2C uses `SubprocVecEnv` with 8 parallel environments, collecting 8x more diverse experience in the same wall-clock time. DDPG operates with a single environment: each transition is gathered sequentially, which is critical for pixel-based tasks that require large amounts of data.

**2. Replay buffer with images is a CPU bottleneck**

DDPG stores each frame stack (4 x 84 x 96 = 32 KB) in the replay buffer. With buffer_size=10,000, this is ~300 MB. Sampling from this buffer and passing 64 images through a CNN at each update is an extremely slow operation on CPU. To maintain reasonable speed, train_freq was set to 16 (update every 16 steps), which degrades learning quality.

**3. Double CNN workload**

DDPG updates 4 networks: actor, critic, target actor, target critic — each with its own CNN. A2C updates a single shared network. On CPU, this means ~4x more computation per update.

**4. DDPG was designed for a different class of tasks**

DDPG was developed for low-dimensional continuous control (MuJoCo, robotics), where the state is a vector of 10-30 numbers. For pixel-based environments with high-dimensional input (4 x 84 x 96), DDPG is inefficient without a GPU and large replay buffers (100k+). A2C, as an on-policy method, does not store data and works directly with the current policy.

**5. Comparison of two DDPG implementations**

Custom and SB3 versions of DDPG showed nearly identical results (~-78 vs ~-80), confirming that the issue is not implementation quality but fundamental limitations of the algorithm for this task on CPU.

## Project structure

```
project/
  a2c_car_racing.py    - A2C training (SB3 + vectorized envs + reward plots)
  ddpg_car_racing.py   - DDPG training, SB3 version (reward plots)
  ddpg_custom.py       - DDPG training, self-written implementation (reward plots)
  compare_ddpg.py      - Comparison plot of both DDPG versions
  visualize.py         - Visualization script (GIF animations with telemetry)
  pyproject.toml       - Python dependencies
```

## Quick start

### 1. Build and enter the container

```bash
make shell
```

This runs `make build`, `make up`, and `make attach` in sequence.

### 2. Train agents

**A2C:**
```bash
uv run python a2c_car_racing.py
```

**DDPG (SB3):**
```bash
uv run python ddpg_car_racing.py
```

**DDPG (custom):**
```bash
uv run python ddpg_custom.py
```

**Compare both DDPG versions:**
```bash
uv run python compare_ddpg.py
```

### 3. Visualize the trained agent

```bash
uv run python visualize.py --algo a2c
uv run python visualize.py --algo a2c --candidates 20 --episodes 4
```

## Make targets

| Target        | Description                              |
|---------------|------------------------------------------|
| `make build`  | Build the Docker image                   |
| `make up`     | Start the container in background        |
| `make down`   | Stop and remove the container            |
| `make attach` | Attach to the running container          |
| `make shell`  | Build, start, and attach (all-in-one)    |

## Algorithms

### A2C (Advantage Actor-Critic)

On-policy algorithm with CnnPolicy, 8 parallel environments (SubprocVecEnv), and observation preprocessing (grayscale, crop, action repeat, frame stacking).

| Parameter           | Value      | Description                             |
|---------------------|------------|-----------------------------------------|
| Total timesteps     | 7,200,000  | Total env interactions                  |
| N envs              | 8          | Parallel vectorized environments        |
| N steps             | 256        | Rollout length per env                  |
| Learning rate       | 7e-4       | Linear decay to 0                       |
| Gamma               | 0.99       | Discount factor                         |
| GAE lambda          | 0.95       | Generalized Advantage Estimation        |
| Entropy coef        | 0.001      | Entropy bonus for exploration           |
| Normalize advantage | True       | Advantage normalization                 |
| Action repeat       | 2          | Each action repeated for 2 frames       |
| Frame stack         | 4          | Stacked grayscale frames                |

### DDPG — Stable Baselines3

Off-policy algorithm with CnnPolicy, replay buffer, Ornstein-Uhlenbeck exploration noise.

| Parameter           | Value      | Description                             |
|---------------------|------------|-----------------------------------------|
| Total timesteps     | 500,000    | Total env interactions                  |
| Learning rate       | 1e-4       | Optimizer learning rate                 |
| Gamma               | 0.99       | Discount factor                         |
| Tau                 | 5e-3       | Soft target update rate                 |
| Batch size          | 64         | Replay buffer sample size               |
| Buffer size         | 10,000     | Replay buffer capacity                  |
| Train freq          | 16         | Update every N env steps                |
| Noise std           | 0.2        | OU exploration noise                    |
| Action repeat       | 2          | Each action repeated for 2 frames       |
| Frame stack         | 4          | Stacked grayscale frames                |

### DDPG — Custom implementation

Self-written DDPG with separate actor/critic CNNs, replay buffer, and soft target updates.

| Parameter           | Value      | Description                             |
|---------------------|------------|-----------------------------------------|
| Total timesteps     | 500,000    | Total env interactions                  |
| LR (actor)          | 1e-4       | Actor learning rate                     |
| LR (critic)         | 3e-4       | Critic learning rate                    |
| Gamma               | 0.99       | Discount factor                         |
| Tau                 | 5e-3       | Soft target update rate                 |
| Batch size          | 64         | Replay buffer sample size               |
| Buffer size         | 10,000     | Replay buffer capacity                  |
| Train freq          | 16         | Update every N env steps                |
| Noise std           | 0.2        | Gaussian noise with decay               |
| Action repeat       | 2          | Each action repeated for 2 frames       |
| Frame stack         | 4          | Stacked grayscale frames                |

## Observation preprocessing

All agents use the same preprocessing pipeline:

1. **Crop** — remove bottom info bar (96x96 -> 84x96)
2. **Grayscale** — convert RGB to single channel
3. **Action repeat** — each action is repeated for 2 environment frames (MaxAndSkipEnv)
4. **Frame stack** — stack last 4 frames into a (4, 84, 96) tensor for temporal context
