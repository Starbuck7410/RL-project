"""Watch a trained agent play any level in a window (press q or Ctrl+C to stop).

Usage:
  python watch.py runs/ppo_seed0/best_model.zip
  python watch.py runs/ppo_seed0/best_model.zip --level DefendTheCenterLevel1_6-v0
"""

import argparse
import time

import cv2
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from doom_common import FRAME_SKIP, FRAME_STACK, TRAIN_LEVEL, env_fn


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("model_path")
  parser.add_argument("--level", default=TRAIN_LEVEL)
  args = parser.parse_args()

  model = PPO.load(args.model_path, device="auto")
  # Same setup the agent was trained and evaluated with
  env = VecFrameStack(DummyVecEnv([env_fn(args.level, seed=0)]), n_stack=FRAME_STACK)
  game = env.envs[0].unwrapped.game  # the underlying ViZDoom game

  obs = env.reset()
  ep_reward, ep_steps = 0.0, 0
  try:
    while True:
      action, _ = model.predict(obs, deterministic=True)
      obs, reward, done, info = env.step(action)
      ep_reward += reward[0]
      ep_steps += 1
      if done[0]:
        print(f"Episode: {ep_steps * FRAME_SKIP} frames alive, "
              f"{info[0].get('kills', 0):.0f} kills, reward {ep_reward:.2f}")
        ep_reward, ep_steps = 0.0, 0

      # Show the full-colour 320x240 game screen, enlarged 3x
      state = game.get_state()
      if state is not None:
        frame = state.screen_buffer.transpose(1, 2, 0)[:, :, ::-1]  # RGB to BGR
        frame = cv2.resize(frame, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.imshow(f"Agent on {args.level}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
          break
      time.sleep(FRAME_SKIP / 35)  # Doom runs at 35 tics per second
  except KeyboardInterrupt:
    pass
  finally:
    env.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
