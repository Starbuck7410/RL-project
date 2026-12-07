"""Train the PPO baseline on Defend the Center, Level 0 only.

Usage:
  python train_dtc.py --seed 0
  python train_dtc.py --seed 1 --steps 500000   (shorter test run)

Saves to runs/ppo_seed<N>/:
  best_model.zip   best model by deterministic evaluation on Level 0
  final_model.zip  model at the end of training
"""

import argparse
import os

import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecFrameStack,
    VecMonitor,
    VecTransposeImage,
)

from doom_common import FRAME_STACK, TRAIN_LEVEL, CustomViZDoomCNN, env_fn

NUM_ENVS = 8
# Proposal budget: 10M game frames = 2.5M agent steps at frame-skip 4
DEFAULT_STEPS = 2_500_000


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
  parser.add_argument("--device", default="cuda")
  args = parser.parse_args()

  if args.device == "cuda" and not th.cuda.is_available():
    raise RuntimeError("CUDA not available. Use --device cpu to run on CPU.")

  out_dir = f"runs/ppo_seed{args.seed}"
  os.makedirs(out_dir, exist_ok=True)

  # 8 games in separate processes, each with its own random seed
  train_env = SubprocVecEnv(
      [env_fn(TRAIN_LEVEL, seed=args.seed * 100 + i) for i in range(NUM_ENVS)]
  )
  train_env = VecMonitor(train_env)  # records episode rewards for the log
  train_env = VecFrameStack(train_env, n_stack=FRAME_STACK)

  # Evaluation games use different seeds from training
  eval_env = DummyVecEnv([env_fn(TRAIN_LEVEL, seed=10_000 + args.seed)])
  eval_env = VecTransposeImage(
      VecFrameStack(VecMonitor(eval_env), n_stack=FRAME_STACK)
  )

  model = PPO(
      "CnnPolicy",
      train_env,
      policy_kwargs=dict(
          features_extractor_class=CustomViZDoomCNN,
          features_extractor_kwargs=dict(features_dim=256),
          net_arch=dict(pi=[128], vf=[128]),
      ),
      n_steps=256,  # per env: 8 x 256 = 2048 steps per update
      batch_size=256,
      ent_coef=0.001,
      seed=args.seed,
      device=args.device,
      verbose=1,
  )

  # Every 25,000 steps: play 10 episodes the way the evaluation script does
  # (always the most likely action) and keep the best model.
  eval_callback = EvalCallback(
      eval_env,
      best_model_save_path=out_dir,
      eval_freq=25_000 // NUM_ENVS,
      n_eval_episodes=10,
      deterministic=True,
  )

  model.learn(total_timesteps=args.steps, callback=eval_callback)
  model.save(f"{out_dir}/final_model")
  train_env.close()
  eval_env.close()
  print(f"Done. Models saved in {out_dir}/")


if __name__ == "__main__":
  main()
