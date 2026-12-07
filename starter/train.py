import gymnasium as gym
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecMonitor
import torch as th
import torch.nn as nn
from vizdoom import gymnasium_wrapper  # Registers ViZDoom envs


# Verify CUDA 12 is active before starting
def verify_cuda():
  if not th.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. Check your NVIDIA driver and PyTorch CUDA 12"
        " installation."
    )
  print(f"Using GPU: {th.cuda.get_device_name(0)}")
  print(f"PyTorch CUDA runtime version: {th.version.cuda}")


class CustomViZDoomCNN(BaseFeaturesExtractor):
  """Custom CNN feature extractor for stacked grayscale ViZDoom frames."""

  def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
    super().__init__(observation_space, features_dim)
    n_input_channels = observation_space.shape[0]

    self.cnn = nn.Sequential(
        nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0), # gives 32x20x20
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0), # gives 64x9x9
        nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=0), # gives 128x7x7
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


# Each agent decision is repeated for 4 game tics. This makes episodes 4x
# shorter in steps, so rewards (like a kill) are much easier to learn from.
# check.py must use the same value.
FRAME_SKIP = 4

# Actions in VizdoomBasic-v1: 0 = do nothing, 1 = shoot, 2 = right, 3 = left
NUM_ENVS = 8  # parallel copies of the game: more varied data per update


def build_cnn_env(render_mode=None):
  env = gym.make(
      "VizdoomBasic-v1", render_mode=render_mode, frame_skip=FRAME_SKIP
  )
  env = ImageOnlyWrapper(env)
  env = ResizeObservation(env, (84, 84))
  env = GrayscaleObservation(env, keep_dim=True)
  return env


if __name__ == "__main__":
  verify_cuda()

  train_env = DummyVecEnv(
      [lambda: build_cnn_env(render_mode=None) for _ in range(NUM_ENVS)]
  )
  # VecMonitor records episode rewards, so training prints ep_rew_mean
  train_env = VecMonitor(train_env)
  train_env = VecFrameStack(train_env, n_stack=4)

  policy_kwargs = dict(
      features_extractor_class=CustomViZDoomCNN,
      features_extractor_kwargs=dict(features_dim=256),
      net_arch=dict(pi=[128], vf=[128]),
  )

  # Explicitly pin the policy and rollout updates to CUDA
  model = PPO(
      "CnnPolicy",
      train_env,
      policy_kwargs=policy_kwargs,
      n_steps=256,  # per env, so 8 x 256 = 2048 steps per update
      batch_size=256,
      ent_coef=0.01,  # keeps exploring, so it doesn't settle on "never shoot"
      device="cuda",
      verbose=1,
  )

  print(f"Model device: {model.device}")
  # Watch ep_rew_mean in the log: it should climb from about -150 to +70 or more
  model.learn(total_timesteps=400_000)
  model.save("vizdoom_cnn_ppo")