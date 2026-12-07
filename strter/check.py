import time
import gymnasium as gym
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
import torch as th
import torch.nn as nn
from vizdoom import gymnasium_wrapper  # Registers VizdoomBasic-v1
 
 
# Must match the exact CNN architecture definition used during training
class CustomViZDoomCNN(BaseFeaturesExtractor):
 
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
    self.linear = nn.Sequential(
        nn.Linear(n_flatten, features_dim),
        nn.ReLU(),
    )
 
  def forward(self, observations: th.Tensor) -> th.Tensor:
    return self.linear(self.cnn(observations))
 
 
class ImageOnlyWrapper(gym.ObservationWrapper):
 
  def __init__(self, env):
    super().__init__(env)
    self.observation_space = env.observation_space["screen"]
 
  def observation(self, obs):
    return obs["screen"]
 
 
FRAME_SKIP = 4  # must match train.py
 
 
def build_cnn_env(render_mode=None):
  env = gym.make(
      "VizdoomBasic-v1", render_mode=render_mode, frame_skip=FRAME_SKIP
  )
  env = ImageOnlyWrapper(env)
  env = ResizeObservation(env, (84, 84))
  env = GrayscaleObservation(env, keep_dim=True)
  return env
 
 
if __name__ == "__main__":
  # device="auto" maps the CUDA-trained weights safely onto your laptop's CPU/GPU
  model = PPO.load("vizdoom_cnn_ppo", device="auto")
 
  eval_env = DummyVecEnv([lambda: build_cnn_env(render_mode="human")])
  eval_env = VecFrameStack(eval_env, n_stack=4)
 
  obs = eval_env.reset()
  episode_reward = 0.0
  try:
    while True:
      action, _ = model.predict(obs, deterministic=False)
      obs, rewards, dones, info = eval_env.step(action)
      episode_reward += rewards[0]
      if dones[0]:
        print(f"Episode reward: {episode_reward:.0f}")
        episode_reward = 0.0
      time.sleep(0.1)  # each step is 4 game tics, so this is about real speed
  except KeyboardInterrupt:
    print("Stopping playback.")
  finally:
    eval_env.close()