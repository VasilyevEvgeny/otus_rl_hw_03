import argparse
import gc
import os
import warnings

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import A2C, DDPG
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage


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


PANEL_H = 190


def _get_font(size: int):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size
        )
    except (OSError, IOError):
        return ImageFont.load_default()


def annotate_frame(frame: np.ndarray, step: int, reward: float,
                   action: np.ndarray, car_info: dict | None = None,
                   base_env=None) -> np.ndarray:
    h, w = frame.shape[:2]
    img = Image.fromarray(frame)

    crop_h = h - 50
    img = img.crop((0, 0, w, crop_h))

    if base_env is not None:
        _draw_tile_borders(img, base_env, h)

    canvas = Image.new("RGB", (w, crop_h + PANEL_H), (25, 25, 30))
    canvas.paste(img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    font_lg = _get_font(28)
    font_sm = _get_font(17)

    tiles_visited = car_info.get("tiles_visited", 0) if car_info else 0
    tiles_total = car_info.get("tiles_total", 0) if car_info else 0

    for dx, dy, c in [(2, 2, (0, 0, 0)), (0, 0, (255, 255, 255))]:
        draw.text((12 + dx, 8 + dy), f"Step: {step}", fill=c, font=font_lg)
    for dx, dy, c in [(2, 2, (0, 0, 0)), (0, 0, (255, 255, 0))]:
        draw.text((12 + dx, 40 + dy), f"Reward: {reward:+.1f}", fill=c, font=font_lg)
    for dx, dy, c in [(2, 2, (0, 0, 0)), (0, 0, (100, 255, 100))]:
        draw.text((12 + dx, 72 + dy),
                  f"Tiles: {tiles_visited}/{tiles_total}", fill=c, font=font_lg)

    ty = crop_h + 8
    col1 = 14
    col2 = w // 2
    row_h = 28
    header_color = (180, 200, 255)
    label_color = (200, 200, 200)
    value_color = (255, 255, 255)
    sep_color = (60, 60, 70)

    draw.text((col1, ty), "Parameter", fill=header_color, font=font_sm)
    draw.text((col2, ty), "Value", fill=header_color, font=font_sm)
    ty += row_h
    draw.line([(col1, ty), (w - col1, ty)], fill=sep_color, width=2)
    ty += 4

    speed = car_info.get("speed", 0.0) if car_info else 0.0
    wheels = car_info.get("wheels", [0, 0, 0, 0]) if car_info else [0, 0, 0, 0]
    steer_angle = car_info.get("steer_angle", 0.0) if car_info else 0.0
    angular_vel = car_info.get("angular_vel", 0.0) if car_info else 0.0
    steer_cmd = action[0] if action is not None else 0.0
    gas_cmd = action[1] if action is not None else 0.0
    brake_cmd = action[2] if action is not None else 0.0

    rows = [
        ("Speed",            f"{speed:.1f} km/h"),
        ("Wheels (FL FR RL RR)",
         f"{wheels[0]:.0f}  {wheels[1]:.0f}  {wheels[2]:.0f}  {wheels[3]:.0f} rad/s"),
        ("Steering",         f"{steer_angle:+.2f} rad"),
        ("Angular velocity",  f"{angular_vel:+.2f} rad/s"),
        ("Steer / gas / brake",
         f"{steer_cmd:+.2f} / {gas_cmd:.2f} / {brake_cmd:.2f}"),
    ]

    for label, value in rows:
        draw.text((col1, ty), label, fill=label_color, font=font_sm)
        draw.text((col2, ty), value, fill=value_color, font=font_sm)
        ty += row_h

    return np.array(canvas)


FILL_UNVISITED = np.array([200, 200, 200], dtype=np.float64)
FILL_VISITED = np.array([80, 80, 80], dtype=np.float64)
BORDER_COLOR = (50, 50, 55)

_WINDOW_W, _WINDOW_H = 1000, 800
_ZOOM_CONST = 2.7
_SCALE_CONST = 6.0


_saved_curb_colors: dict[int, tuple] = {}


def _draw_tile_borders(img, base_env, frame_h_full):
    import pygame.math

    car = base_env.car
    if car is None:
        return

    angle = -car.hull.angle
    t = getattr(base_env, 't', 1.0)
    zoom = 0.1 * _SCALE_CONST * max(1 - t, 0) + _ZOOM_CONST * _SCALE_CONST * min(t, 1)

    scroll_x = -car.hull.position[0] * zoom
    scroll_y = -car.hull.position[1] * zoom
    trans_vec = pygame.math.Vector2((scroll_x, scroll_y)).rotate_rad(angle)
    tx = _WINDOW_W / 2 + trans_vec[0]
    ty = _WINDOW_H / 4 + trans_vec[1]

    frame_w, frame_h = img.size
    scale_x = frame_w / _WINDOW_W
    scale_y = frame_h_full / _WINDOW_H

    draw = ImageDraw.Draw(img)
    n_road = len(base_env.road)

    for j in range(len(base_env.road_poly)):
        poly_world, _ = base_env.road_poly[j]
        pixels = []
        for wx, wy in poly_world:
            v = pygame.math.Vector2((wx, wy)).rotate_rad(angle)
            px = v[0] * zoom + tx
            py = v[1] * zoom + ty
            py = _WINDOW_H - py
            px *= scale_x
            py *= scale_y
            pixels.append((px, py))

        xs = [p[0] for p in pixels]
        ys = [p[1] for p in pixels]
        if max(xs) < -20 or min(xs) > frame_w + 20:
            continue
        if max(ys) < -20 or min(ys) > frame_h + 20:
            continue

        if j < n_road:
            draw.polygon(pixels, outline=BORDER_COLOR)
        elif j in _saved_curb_colors:
            color = _saved_curb_colors[j]
            draw.polygon(pixels, fill=color, outline=color)


def _recolor_tiles(base_env):
    global _saved_curb_colors
    n_road = len(base_env.road)

    if not _saved_curb_colors:
        for j in range(n_road, len(base_env.road_poly)):
            _, color = base_env.road_poly[j]
            if isinstance(color, tuple):
                ct = color
            else:
                ct = (int(color[0]), int(color[1]), int(color[2]))
            if ct == (255, 255, 255) or ct == (255, 0, 0):
                _saved_curb_colors[j] = ct

    for tile in base_env.road:
        color = FILL_VISITED if tile.road_visited else FILL_UNVISITED
        tile.color[:] = color

    for j in range(len(base_env.road_poly)):
        poly, _ = base_env.road_poly[j]
        if j < n_road:
            base_env.road_poly[j] = (poly, base_env.road[j].color.copy())
        elif j in _saved_curb_colors:
            base_env.road_poly[j] = (poly, _saved_curb_colors[j])



def _get_car_info(env) -> dict:
    try:
        base_env = env.envs[0].unwrapped
        car = base_env.car
        if car is None:
            return {}

        speed = np.sqrt(
            car.hull.linearVelocity[0] ** 2 + car.hull.linearVelocity[1] ** 2
        )

        tiles_visited = sum(1 for t in base_env.road if t.road_visited)
        tiles_total = len(base_env.road)

        _recolor_tiles(base_env)

        return {
            "speed": speed * 3.6,
            "wheels": [w.omega for w in car.wheels],
            "steer_angle": car.wheels[0].joint.angle,
            "angular_vel": car.hull.angularVelocity,
            "tiles_visited": tiles_visited,
            "tiles_total": tiles_total,
        }
    except Exception:
        return {}


def run_episode_and_save(env, model, gif_path: str, fps: int = 10, seed=None):
    if seed is not None:
        env.env_method("reset", seed=seed)
    obs = env.reset()
    images: list[Image.Image] = []
    total_reward = 0.0
    done = False
    step = 0
    last_action = np.zeros(3)

    base_env = env.envs[0].unwrapped
    _saved_curb_colors.clear()

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        cur_action = action[0] if action.ndim > 1 else action
        car_info = _get_car_info(env)
        frame = env.env_method("render")[0]
        if frame is not None:
            annotated = annotate_frame(frame, step, total_reward,
                                       cur_action, car_info, base_env)
            images.append(Image.fromarray(annotated))
        obs, reward, done, info = env.step(action)
        total_reward += reward[0]
        step += 1

    car_info = _get_car_info(env)
    frame = env.env_method("render")[0]
    if frame is not None:
        annotated = annotate_frame(frame, step, total_reward,
                                   last_action, car_info, base_env)
        images.append(Image.fromarray(annotated))

    n_images = len(images)
    if images:
        duration = int(1000 / fps)
        images[0].save(
            gif_path,
            save_all=True,
            append_images=images[1:],
            duration=duration,
            loop=0,
        )
    del images
    gc.collect()

    return total_reward, n_images


def make_a2c_env(action_repeat: int = 2):
    env = gym.make("CarRacing-v3", continuous=True, render_mode="rgb_array")
    env = CropObservation(env)
    env = GrayScaleObservation(env)
    if action_repeat > 1:
        env = MaxAndSkipEnv(env, skip=action_repeat)
    env = Monitor(env)
    return env


def make_ddpg_env(action_repeat: int = 2):
    env = gym.make("CarRacing-v3", continuous=True, render_mode="rgb_array")
    env = CropObservation(env)
    env = GrayScaleObservation(env)
    if action_repeat > 1:
        env = MaxAndSkipEnv(env, skip=action_repeat)
    env = Monitor(env)
    return env


def main():
    parser = argparse.ArgumentParser(description="Visualize trained CarRacing agent")
    parser.add_argument("--algo", choices=["a2c", "ddpg"], required=True,
                        help="algorithm to visualize")
    parser.add_argument("--model", default=None,
                        help="path to model (auto-detected if omitted)")
    parser.add_argument("--episodes", type=int, default=4,
                        help="number of episodes to save as GIFs")
    parser.add_argument("--candidates", type=int, default=0,
                        help="run N episodes, save only the best --episodes (0 = off)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    if args.model is None:
        args.model = f"results/{args.algo}_car_racing"

    if args.algo == "a2c":
        model = A2C.load(args.model)
        env = DummyVecEnv([lambda: make_a2c_env(action_repeat=2)])
    else:
        model = DDPG.load(args.model)
        env = DummyVecEnv([lambda: make_ddpg_env()])

    env = VecFrameStack(env, n_stack=4)
    env = VecTransposeImage(env)

    gif_dir = f"results/gifs/{args.algo}"
    os.makedirs(gif_dir, exist_ok=True)

    n_run = max(args.candidates, args.episodes)

    if args.candidates > 0:
        tmp_dir = os.path.join(gif_dir, "_tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        results = []

        for ep in range(1, n_run + 1):
            seed = args.seed + ep
            tmp_path = os.path.join(tmp_dir, f"candidate_{ep}.gif")
            reward, n_frames = run_episode_and_save(
                env, model, tmp_path, fps=args.fps, seed=seed
            )
            results.append((reward, tmp_path, seed))
            print(f"[{args.algo.upper()}] Episode {ep}: reward = {reward:.1f}, "
                  f"frames = {n_frames}")

        env.close()

        results.sort(key=lambda x: x[0], reverse=True)
        for i, (reward, tmp_path, seed) in enumerate(results[:args.episodes], 1):
            final_path = os.path.join(gif_dir, f"episode_{i}.gif")
            os.rename(tmp_path, final_path)
            print(f"  Saved #{i}: reward = {reward:.1f}, seed = {seed} -> {final_path}")

        for _, tmp_path, _ in results[args.episodes:]:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        if os.path.exists(tmp_dir):
            os.rmdir(tmp_dir)
    else:
        for ep in range(1, n_run + 1):
            seed = args.seed + ep
            gif_path = os.path.join(gif_dir, f"episode_{ep}.gif")
            reward, n_frames = run_episode_and_save(
                env, model, gif_path, fps=args.fps, seed=seed
            )
            print(f"[{args.algo.upper()}] Episode {ep}: reward = {reward:.1f}, "
                  f"frames = {n_frames} -> {gif_path}")

        env.close()

    print("Done.")


if __name__ == "__main__":
    main()
