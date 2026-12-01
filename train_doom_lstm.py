import argparse
import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch as th
import torch.nn as nn
import vizdoom as vzd


def verify_cuda():
  if not th.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. Check your NVIDIA driver and PyTorch CUDA"
        " installation."
    )
  print(f"Using GPU: {th.cuda.get_device_name(0)}")
  print(f"PyTorch CUDA runtime version: {th.version.cuda}")


def rgb_to_hsv_uint8(rgb: np.ndarray) -> np.ndarray:
  """Vectorized RGB [0..255] -> full-range HSV [0..255] uint8 conversion."""
  rgb_f = rgb.astype(np.float32) / 255.0
  r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]

  cmax = np.max(rgb_f, axis=-1)
  cmin = np.min(rgb_f, axis=-1)
  delta = cmax - cmin

  h = np.zeros_like(cmax)
  mask = delta > 1e-6

  r_mask = mask & (cmax == r)
  g_mask = mask & (cmax == g)
  b_mask = mask & (cmax == b)

  h[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0
  h[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
  h[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
  h = (h / 6.0) % 1.0

  s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
  v = cmax

  hsv = np.stack([h * 255.0, s * 255.0, v * 255.0], axis=-1)
  return np.clip(hsv, 0, 255).astype(np.uint8)


class DoomMultiModalExtractor(BaseFeaturesExtractor):
  """Fuses a CNN over 120x160 HSV frames with an MLP over normalized HUD stats."""

  def __init__(
      self,
      observation_space: spaces.Dict,
      cnn_dim: int = 384,
      stats_dim: int = 64,
  ):
    super().__init__(observation_space, features_dim=cnn_dim + stats_dim)

    # SB3 VecTransposeImage automatically converts image space to (C, H, W)
    img_shape = observation_space["image"].shape
    n_input_channels = img_shape[0]
    n_stats = observation_space["stats"].shape[0]

    self.cnn = nn.Sequential(
        nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
        nn.ReLU(),
        nn.Flatten(),
    )

    with th.no_grad():
      sample_img = th.as_tensor(observation_space["image"].sample()[None]).float()
      n_flatten = self.cnn(sample_img).shape[1]

    self.cnn_linear = nn.Sequential(
        nn.Linear(n_flatten, cnn_dim),
        nn.ReLU(),
    )

    self.stats_mlp = nn.Sequential(
        nn.Linear(n_stats, 64),
        nn.ReLU(),
        nn.Linear(64, stats_dim),
        nn.ReLU(),
    )

  def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
    img = observations["image"].float() / 255.0
    img_features = self.cnn_linear(self.cnn(img))
    stats_features = self.stats_mlp(observations["stats"].float())
    return th.cat([img_features, stats_features], dim=1)


class DoomCampaignEnv(gym.Env):
  """Multimodal Gymnasium environment for Doom E1M1 / Freedoom MAP01."""

  metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 35}

  def __init__(
      self,
      wad_path: str = "DOOM.WAD",
      map_name: str = "E1M1",
      render_mode: str | None = None,
      frame_skip: int = 2,
      max_steps: int = 9000,
      tile_size: float = 128.0,
      obs_height: int = 120,
      obs_width: int = 160,
  ):
    super().__init__()
    if not os.path.exists(wad_path):
      raise FileNotFoundError(
          f"Could not find '{wad_path}'. Provide a valid WAD path or pass"
          " --bundled to use Freedoom MAP01."
      )

    self.render_mode = render_mode
    self.frame_skip = frame_skip
    self.max_steps = max_steps
    self.tile_size = tile_size
    self.obs_height = obs_height
    self.obs_width = obs_width

    self.game = vzd.DoomGame()
    self.game.set_doom_game_path(wad_path)
    self.game.set_doom_map(map_name)
    self.game.set_doom_skill(2)

    # Render at 320x240 (exact 2x multiple of 160x120 for clean area downsampling)
    self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    self.game.set_screen_format(vzd.ScreenFormat.RGB24)
    self.game.set_render_hud(True)
    self.game.set_render_crosshair(True)
    self.game.set_window_visible(render_mode == "human")
    self.game.set_mode(vzd.Mode.PLAYER)

    self.buttons = [
        vzd.Button.MOVE_FORWARD,
        vzd.Button.MOVE_BACKWARD,
        vzd.Button.TURN_LEFT,
        vzd.Button.TURN_RIGHT,
        vzd.Button.MOVE_LEFT,
        vzd.Button.MOVE_RIGHT,
        vzd.Button.ATTACK,
        vzd.Button.USE,
        vzd.Button.SPEED,
    ]
    for btn in self.buttons:
      self.game.add_available_button(btn)

    # Order: [FWD, BACK, TURN_L, TURN_R, STRAFE_L, STRAFE_R, ATTACK, USE, RUN]
    self.action_list = [
        [1, 0, 0, 0, 0, 0, 0, 0, 1],  # 0: Run forward
        [0, 1, 0, 0, 0, 0, 0, 0, 0],  # 1: Move backward
        [0, 0, 1, 0, 0, 0, 0, 0, 0],  # 2: Turn left
        [0, 0, 0, 1, 0, 0, 0, 0, 0],  # 3: Turn right
        [1, 0, 1, 0, 0, 0, 0, 0, 1],  # 4: Run forward + turn left
        [1, 0, 0, 1, 0, 0, 0, 0, 1],  # 5: Run forward + turn right
        [0, 0, 0, 0, 1, 0, 0, 0, 1],  # 6: Strafe left
        [0, 0, 0, 0, 0, 1, 0, 0, 1],  # 7: Strafe right
        [0, 0, 0, 0, 1, 0, 1, 0, 1],  # 8: Strafe left and shoot
        [0, 0, 0, 0, 0, 1, 1, 0, 1],  # 9: Strafe right and shoot
        [0, 0, 0, 0, 0, 0, 1, 0, 0],  # 10: Shoot
        [1, 0, 0, 0, 0, 0, 1, 0, 1],  # 11: Run forward + shoot
        [1, 0, 0, 0, 0, 0, 0, 1, 0],  # 12: Move forward + USE (doors / exit)
    ]
    self.action_space = spaces.Discrete(len(self.action_list))

    self.tracked_vars = [
        vzd.GameVariable.KILLCOUNT,
        vzd.GameVariable.ITEMCOUNT,
        vzd.GameVariable.SECRETCOUNT,
        vzd.GameVariable.HEALTH,
        vzd.GameVariable.ARMOR,
        vzd.GameVariable.AMMO2,  # Bullets
        vzd.GameVariable.AMMO3,  # Shells
        vzd.GameVariable.SELECTED_WEAPON,
        vzd.GameVariable.SELECTED_WEAPON_AMMO,
        vzd.GameVariable.ATTACK_READY,
        vzd.GameVariable.DAMAGECOUNT,
        vzd.GameVariable.POSITION_X,
        vzd.GameVariable.POSITION_Y,
    ]
    for var in self.tracked_vars:
      self.game.add_available_game_variable(var)

    self.game.init()

    self.observation_space = spaces.Dict({
        "image": spaces.Box(
            low=0,
            high=255,
            shape=(self.obs_height, self.obs_width, 3),
            dtype=np.uint8,
        ),
        "stats": spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(7,),
            dtype=np.float32,
        ),
    })

    self._reset_tracking()

  def _reset_tracking(self):
    self.step_count = 0
    self.visited_tiles = set()
    self.steps_since_use = 999
    self.door_bonus_cooldown = 0
    self.prev_stats = {}

  def _read_stats(self) -> dict:
    return {
        "kills": self.game.get_game_variable(vzd.GameVariable.KILLCOUNT),
        "items": self.game.get_game_variable(vzd.GameVariable.ITEMCOUNT),
        "secrets": self.game.get_game_variable(vzd.GameVariable.SECRETCOUNT),
        "health": max(0.0, self.game.get_game_variable(vzd.GameVariable.HEALTH)),
        "armor": max(0.0, self.game.get_game_variable(vzd.GameVariable.ARMOR)),
        "bullets": max(0.0, self.game.get_game_variable(vzd.GameVariable.AMMO2)),
        "shells": max(0.0, self.game.get_game_variable(vzd.GameVariable.AMMO3)),
        "weapon": max(
            0.0, self.game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON)
        ),
        "weapon_ammo": max(
            0.0,
            self.game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO),
        ),
        "attack_ready": float(
            self.game.get_game_variable(vzd.GameVariable.ATTACK_READY)
        ),
        "damage_dealt": self.game.get_game_variable(
            vzd.GameVariable.DAMAGECOUNT
        ),
        "x": self.game.get_game_variable(vzd.GameVariable.POSITION_X),
        "y": self.game.get_game_variable(vzd.GameVariable.POSITION_Y),
    }

  def _build_stats_vector(self, stats: dict) -> np.ndarray:
    return np.array(
        [
            stats["health"] / 100.0,
            stats["armor"] / 100.0,
            stats["weapon"] / 7.0,
            stats["weapon_ammo"] / 50.0,
            stats["bullets"] / 100.0,
            stats["shells"] / 50.0,
            stats["attack_ready"],
        ],
        dtype=np.float32,
    )

  def _get_tile(self, x: float, y: float) -> tuple[int, int]:
    return (int(x // self.tile_size), int(y // self.tile_size))

  def _get_obs(self, stats: dict | None = None) -> dict[str, np.ndarray]:
    state = self.game.get_state()
    if state is None or state.screen_buffer is None:
      hsv_frame = np.zeros(
          (self.obs_height, self.obs_width, 3), dtype=np.uint8
      )
    else:
      # Exact 2x area downsampling from (240, 320, 3) -> (120, 160, 3)
      raw = state.screen_buffer
      downsampled = (
          raw.reshape(self.obs_height, 2, self.obs_width, 2, 3)
          .mean(axis=(1, 3))
          .astype(np.uint8)
      )
      hsv_frame = rgb_to_hsv_uint8(downsampled)

    if stats is None:
      stats = self._read_stats()

    return {
        "image": hsv_frame,
        "stats": self._build_stats_vector(stats),
    }

  def reset(self, *, seed=None, options=None):
    super().reset(seed=seed)
    if seed is not None:
      self.game.set_seed(seed)

    self.game.new_episode()
    self._reset_tracking()

    self.prev_stats = self._read_stats()
    start_tile = self._get_tile(self.prev_stats["x"], self.prev_stats["y"])
    self.visited_tiles.add(start_tile)

    return self._get_obs(self.prev_stats), {}

  def step(self, action: int):
    self.step_count += 1
    chosen_buttons = self.action_list[action]
    used_door_action = chosen_buttons[7] == 1

    self.game.make_action(chosen_buttons, self.frame_skip)

    terminated = self.game.is_episode_finished()
    truncated = self.step_count >= self.max_steps

    if terminated:
      terminal_stats = {
          "health": 0.0,
          "armor": 0.0,
          "weapon": 0.0,
          "weapon_ammo": 0.0,
          "bullets": 0.0,
          "shells": 0.0,
          "attack_ready": 0.0,
      }
      if self.game.is_player_dead():
        return self._get_obs(terminal_stats), -1.0, True, False, {"outcome": "died"}
      return self._get_obs(terminal_stats), 5.0, True, False, {"outcome": "level_cleared"}
    curr = self._read_stats()
    # Halved per-step time penalty to match frame_skip=2 (2x decision rate)
    reward = -0.005

    # 1. Enemies killed & damage dealt
    delta_kills = max(0.0, curr["kills"] - self.prev_stats["kills"])
    delta_damage_dealt = max(
        0.0, curr["damage_dealt"] - self.prev_stats["damage_dealt"]
    )
    reward += 100.0 * delta_kills
    reward += 0.5 * delta_damage_dealt

    # 2. Damage taken (-1.0 per point of health or armor lost)
    prev_pool = self.prev_stats["health"] + self.prev_stats["armor"]
    curr_pool = curr["health"] + curr["armor"]
    damage_taken = max(0.0, prev_pool - curr_pool)
    reward += -1.0 * damage_taken

    # 3. Items, pickups, and secrets taken
    delta_items = max(0.0, curr["items"] - self.prev_stats["items"])
    delta_secrets = max(0.0, curr["secrets"] - self.prev_stats["secrets"])
    health_gained = max(0.0, curr["health"] - self.prev_stats["health"])
    armor_gained = max(0.0, curr["armor"] - self.prev_stats["armor"])
    ammo_gained = max(
        0.0,
        (curr["bullets"] - self.prev_stats["bullets"])
        + (curr["shells"] - self.prev_stats["shells"]),
    )

    reward += 15.0 * delta_items
    reward += 150.0 * delta_secrets
    reward += 0.5 * health_gained
    reward += 0.5 * armor_gained
    reward += 2.0 * ammo_gained

    # 4. Spatial exploration & door-opening bonus (scaled for frame_skip=2)
    if used_door_action:
      self.steps_since_use = 0
    else:
      self.steps_since_use += 1

    if self.door_bonus_cooldown > 0:
      self.door_bonus_cooldown -= 1

    curr_tile = self._get_tile(curr["x"], curr["y"])
    if curr_tile not in self.visited_tiles:
      self.visited_tiles.add(curr_tile)
      reward += 2.0

      if self.steps_since_use <= 30 and self.door_bonus_cooldown == 0:
        reward += 10.0
        self.door_bonus_cooldown = 50

    info = {
        "kills": curr["kills"],
        "tiles_explored": len(self.visited_tiles),
        "health": curr["health"],
        "armor": curr["armor"],
    }
    self.prev_stats = curr
    return self._get_obs(curr), float(reward * 0.01), terminated, truncated, info

  def close(self):
    self.game.close()


def make_env(wad_path: str, map_name: str, render_mode: str | None = None):
  def _init():
    return DoomCampaignEnv(
        wad_path=wad_path,
        map_name=map_name,
        render_mode=render_mode,
        frame_skip=2,
        max_steps=2000,  # Was 9000 (~8.5 min) -> now ~1.9 min so episodes reset frequently
    )

  return _init


def train(
    wad_path: str,
    map_name: str,
    total_timesteps: int = 1_500_000,
    n_envs: int = 4,
):
  verify_cuda()

  # Note: No VecFrameStack needed—RecurrentPPO's LSTM handles temporal memory
  if n_envs > 1:
    train_env = SubprocVecEnv(
        [make_env(wad_path, map_name, render_mode=None) for _ in range(n_envs)]
    )
  else:
    train_env = DummyVecEnv([make_env(wad_path, map_name, render_mode=None)])

  policy_kwargs = dict(
      features_extractor_class=DoomMultiModalExtractor,
      features_extractor_kwargs=dict(cnn_dim=384, stats_dim=64),
      lstm_hidden_size=256,
      n_lstm_layers=1,
      shared_lstm=False,
      enable_critic_lstm=True,
      net_arch=dict(pi=[128], vf=[128]),
  )

  checkpoint_cb = CheckpointCallback(
      save_freq=max(50_000 // n_envs, 1),
      save_path="./doom_lstm_checkpoints/",
      name_prefix=f"rppo_{map_name.lower()}",
  )

  model = RecurrentPPO(
      "MultiInputLstmPolicy",
      train_env,
      learning_rate=3e-4,
      n_steps=1024,        # ~58s per env per rollout instead of ~29s
      batch_size=256,
      n_epochs=4,
      gamma=0.99,
      gae_lambda=0.95,
      ent_coef=0.01,       # Lets entropy drop below -2.37 once kills/tiles are found
      vf_coef=0.25,        # Prevents critic updates from dominating the shared CNN
      max_grad_norm=0.5,
      policy_kwargs=policy_kwargs,
      device="cuda",
      verbose=1,
  )

  print(
      f"Training RecurrentPPO on {map_name} using {model.device} ({n_envs}"
      " parallel envs)..."
  )
  model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)
  model.save(f"vizdoom_{map_name.lower()}_rppo")
  train_env.close()


def play(
    wad_path: str,
    map_name: str,
    model_path: str,
    episodes: int = 3,
):
  eval_env = DummyVecEnv([make_env(wad_path, map_name, render_mode="human")])
  model = RecurrentPPO.load(model_path, env=eval_env, device="cuda")

  for ep in range(1, episodes + 1):
    obs = eval_env.reset()
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    done = False
    ep_reward = 0.0

    while not done:
      action, lstm_states = model.predict(
          obs,
          state=lstm_states,
          episode_start=episode_starts,
          deterministic=False,
      )
      obs, reward, dones, infos = eval_env.step(action)
      episode_starts = dones
      ep_reward += float(reward[0])
      done = bool(dones[0])

    print(
        f"Episode {ep} finished | Total Reward: {ep_reward:.1f} | Info:"
        f" {infos[0]}"
    )

  eval_env.close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--wad",
      type=str,
      default="DOOM.WAD",
      help="Path to DOOM.WAD, doom1.wad, or freedoom1.wad",
  )
  parser.add_argument(
      "--map",
      type=str,
      default="E1M1",
      help="Map name (e.g., E1M1 for Doom 1 WADs, MAP01 for freedoom2.wad)",
  )
  parser.add_argument(
      "--bundled",
      action="store_true",
      help="Use ViZDoom's bundled freedoom2.wad on MAP01 out of the box",
  )
  parser.add_argument("--mode", choices=["train", "play"], default="train")
  parser.add_argument("--steps", type=int, default=1_500_000)
  parser.add_argument("--envs", type=int, default=4)
  parser.add_argument("--model", type=str, default=None)
  args = parser.parse_args()

  if args.bundled:
    wad_path = os.path.join(os.path.dirname(vzd.__file__), "freedoom2.wad")
    map_name = "MAP01"
  else:
    wad_path = args.wad
    map_name = args.map

  model_path = args.model or f"vizdoom_{map_name.lower()}_rppo.zip"

  if args.mode == "train":
    train(
        wad_path=wad_path,
        map_name=map_name,
        total_timesteps=args.steps,
        n_envs=args.envs,
    )
  else:
    play(wad_path=wad_path, map_name=map_name, model_path=model_path)