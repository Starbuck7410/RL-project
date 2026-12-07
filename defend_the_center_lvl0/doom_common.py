"""Shared setup for training, evaluating and watching agents on LevDoom.

Everything that shapes what the agent sees lives here, so train_dtc.py,
eval_levels.py and watch.py always build exactly the same game.
"""

import gymnasium as gym
import levdoom  # noqa: F401  (registers the LevDoom levels with Gymnasium)
import torch as th
import torch.nn as nn
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# Each agent decision is repeated for 4 game tics (LevDoom's default).
FRAME_SKIP = 4
FRAME_STACK = 4

TRAIN_LEVEL = "DefendTheCenterLevel0-v0"

# Level-1 test levels: one change each, with the label used in the proposal
LEVEL1 = {
    "DefendTheCenterLevel1_1-v0": ("gore", "visual"),
    "DefendTheCenterLevel1_2-v0": ("mossy_bricks", "visual"),
    "DefendTheCenterLevel1_3-v0": ("stone_wall", "visual"),
    "DefendTheCenterLevel1_4-v0": ("fuzzy_enemies", "visual"),
    "DefendTheCenterLevel1_5-v0": ("resized_enemies", "mixed"),
    "DefendTheCenterLevel1_6-v0": ("fast_enemies", "gameplay"),
    "DefendTheCenterLevel1_7-v0": ("flying_enemies", "gameplay"),
}

# Harder levels (2-4): several changes combined
HARDER_LEVELS = [
    "DefendTheCenterLevel2_1-v0",
    "DefendTheCenterLevel2_2-v0",
    "DefendTheCenterLevel2_3-v0",
    "DefendTheCenterLevel2_4-v0",
    "DefendTheCenterLevel3_1-v0",
    "DefendTheCenterLevel3_2-v0",
    "DefendTheCenterLevel3_3-v0",
    "DefendTheCenterLevel4-v0",
]

# Actions in Defend the Center (the agent cannot walk, only turn and shoot):
# 0 nothing, 1 shoot, 2 turn right, 3 turn right + shoot,
# 4 turn left, 5 turn left + shoot


def make_env(env_id: str, seed: int = 0) -> gym.Env:
  """One LevDoom game: rewards added, screen shrunk to 84x84 grayscale."""
  # render=False is essential: LevDoom's default (True) switches to a slow
  # 1600x1200 screen and frame-skip 1.
  env = gym.make(env_id, render=False, frame_skip=FRAME_SKIP, seed=seed)

  # LevDoom's raw game always returns reward 0. Its "easy" reward wrappers add
  # +1 per kill, -0.01 when health drops and -0.01 when ammo is used.
  for wrapper in env.unwrapped.reward_wrappers_easy():
    env = wrapper.wrapper_class(env, **wrapper.kwargs)

  env = ResizeObservation(env, (84, 84))
  env = GrayscaleObservation(env, keep_dim=True)
  return env


def env_fn(env_id: str, seed: int):
  """Returns a function that builds the env (needed for vectorized envs)."""
  return lambda: make_env(env_id, seed)


class CustomViZDoomCNN(BaseFeaturesExtractor):
  """CNN feature extractor for stacked grayscale frames (4 x 84 x 84)."""

  def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
    super().__init__(observation_space, features_dim)
    n_input_channels = observation_space.shape[0]
    self.cnn = nn.Sequential(
        nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
        nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=0),
        nn.ReLU(),
        nn.Flatten(),
    )
    with th.no_grad():
      sample_input = th.as_tensor(observation_space.sample()[None]).float()
      n_flatten = self.cnn(sample_input).shape[1]
    self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

  def forward(self, observations: th.Tensor) -> th.Tensor:
    return self.linear(self.cnn(observations))
