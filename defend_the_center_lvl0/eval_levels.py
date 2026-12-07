"""Test a trained model, with no further training, on Level 0 and the
changed levels. Prints a table and saves it as a CSV file.

Usage:
  python eval_levels.py runs/ppo_seed0/best_model.zip
  python eval_levels.py runs/ppo_seed0/best_model.zip --episodes 20 --all

--all also tests Levels 2-4 (slower).
"""

import argparse
import csv

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from doom_common import (
    FRAME_SKIP,
    FRAME_STACK,
    HARDER_LEVELS,
    LEVEL1,
    TRAIN_LEVEL,
    env_fn,
)

EVAL_SEED = 20_000  # different from training and training-time evaluation


def evaluate(model, env_id, episodes):
  """Plays `episodes` episodes deterministically; returns per-episode stats."""
  env = VecFrameStack(
      DummyVecEnv([env_fn(env_id, seed=EVAL_SEED)]), n_stack=FRAME_STACK
  )
  obs = env.reset()
  rewards, frames, kills = [], [], []
  ep_reward, ep_steps = 0.0, 0
  while len(rewards) < episodes:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    ep_reward += reward[0]
    ep_steps += 1
    if done[0]:
      rewards.append(ep_reward)
      frames.append(ep_steps * FRAME_SKIP)  # LevDoom's metric: frames alive
      kills.append(info[0].get("kills", np.nan))
      ep_reward, ep_steps = 0.0, 0
  env.close()
  return np.array(rewards), np.array(frames), np.array(kills)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("model_path")
  parser.add_argument("--episodes", type=int, default=10)
  parser.add_argument("--all", action="store_true", help="also test Levels 2-4")
  parser.add_argument("--out", default=None, help="CSV path for the results")
  args = parser.parse_args()

  model = PPO.load(args.model_path, device="auto")

  levels = [(TRAIN_LEVEL, "default", "train")]
  levels += [(env_id, name, label) for env_id, (name, label) in LEVEL1.items()]
  if args.all:
    levels += [(env_id, env_id.split("Level")[1].split("-")[0], "harder")
               for env_id in HARDER_LEVELS]

  rows = []
  header = f"{'level':<34}{'type':<10}{'frames alive':>14}{'kills':>8}{'reward':>9}"
  print(header)
  print("-" * len(header))
  for env_id, name, label in levels:
    rewards, frames, kills = evaluate(model, env_id, args.episodes)
    row = dict(
        level=env_id,
        change=name,
        type=label,
        frames_mean=frames.mean(),
        frames_std=frames.std(),
        kills_mean=np.nanmean(kills),
        reward_mean=rewards.mean(),
        episodes=args.episodes,
    )
    rows.append(row)
    print(f"{env_id:<34}{label:<10}"
          f"{row['frames_mean']:>8.0f} ±{row['frames_std']:<5.0f}"
          f"{row['kills_mean']:>8.1f}{row['reward_mean']:>9.2f}")

  out = args.out or args.model_path.replace(".zip", "_levels.csv")
  with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
  print(f"\nSaved results to {out}")


if __name__ == "__main__":
  main()
