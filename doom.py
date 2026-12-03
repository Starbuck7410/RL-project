from collections.abc import Sequence
import faulthandler
import os
import struct
import time

faulthandler.enable()

# Set BEFORE importing vizdoom or torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("SDL_VIDEODRIVER", "x11")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

# Import vizdoom BEFORE torch to prevent C++ / OpenMP / GL symbol clashes
import vizdoom as vzd
import argparse
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch as th
import torch.nn as nn

SECRET_MAPS = {"E1M9", "E2M9", "E3M9", "E4M9", "MAP31", "MAP32"}


def discover_wad_maps(wad_path: str, include_secrets: bool = True) -> list[str]:
  """Reads the WAD lump directory and returns all playable map names in order."""
  if not os.path.exists(wad_path):
    raise FileNotFoundError(
        f"Could not find '{wad_path}'. Provide a valid WAD path or pass"
        " --bundled to use Freedoom."
    )

  with open(wad_path, "rb") as f:
    header = f.read(12)
    if len(header) < 12:
      raise ValueError(f"Invalid or truncated WAD file: {wad_path}")
    magic, num_lumps, dir_offset = struct.unpack("<4sii", header)
    if magic not in (b"IWAD", b"PWAD"):
      raise ValueError(f"File is not a valid IWAD/PWAD: {wad_path}")

    f.seek(dir_offset)
    dir_bytes = f.read(num_lumps * 16)

  lump_names = []
  for i in range(0, len(dir_bytes), 16):
    _, _, raw_name = struct.unpack("<ii8s", dir_bytes[i : i + 16])
    name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper()
    lump_names.append(name)

  # Every playable Doom / Doom II map marker is immediately followed by THINGS
  maps = []
  for idx in range(len(lump_names) - 1):
    if lump_names[idx + 1] == "THINGS":
      map_name = lump_names[idx]
      if include_secrets or map_name not in SECRET_MAPS:
        maps.append(map_name)

  if not maps:
    raise ValueError(f"No playable maps found inside '{wad_path}'.")
  return maps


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
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=0),
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=0),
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
  """Multimodal Gymnasium environment supporting single or multi-level Doom training."""

  metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 35}

  def __init__(
      self,
      wad_path: str = "DOOM.WAD",
      maps: Sequence[str] | str = "E1M1",
      map_mode: str = "random",
      render_mode: str | None = None,
      frame_skip: int = 2,
      max_steps: int = 2000,
      tile_size: float = 128.0,
      obs_height: int = 120,
      obs_width: int = 160,
  ):
    super().__init__()
    available_maps = discover_wad_maps(wad_path, include_secrets=True)

    if isinstance(maps, str):
      requested_maps = [maps.upper()]
    else:
      requested_maps = [m.upper() for m in maps]

    if not requested_maps:
      raise ValueError("At least one map must be provided.")

    invalid = [m for m in requested_maps if m not in available_maps]
    if invalid:
      raise ValueError(
          f"Map(s) {invalid} not found in '{wad_path}'. Available maps:"
          f" {available_maps}"
      )

    if map_mode not in ("random", "round_robin"):
      raise ValueError("map_mode must be 'random' or 'round_robin'.")

    self.maps = requested_maps
    self.map_mode = map_mode
    self.current_map = self.maps[0]
    self._map_index = 0

    self.render_mode = render_mode
    self.frame_skip = frame_skip
    self.max_steps = max_steps
    self.tile_size = tile_size
    self.obs_height = obs_height
    self.obs_width = obs_width

    self.game = vzd.DoomGame()
    self.game.set_doom_game_path(wad_path)
    self.game.set_doom_map(self.current_map)
    self.game.set_doom_skill(2)

    # Render at 320x240 (exact 2x multiple of 160x120 for clean area downsampling)
    self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    self.game.set_screen_format(vzd.ScreenFormat.RGB24)
    self.game.set_render_hud(True)
    self.game.set_render_crosshair(True)
    self.game.set_window_visible(render_mode == "human")
    self.game.set_mode(vzd.Mode.PLAYER)
    if render_mode == "human":
      self.game.add_game_args("-nosound +vid_renderer 0")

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

  def _select_next_map(self) -> str:
    if len(self.maps) == 1:
      return self.maps[0]
    if self.map_mode == "round_robin":
      chosen = self.maps[self._map_index % len(self.maps)]
      self._map_index += 1
      return chosen
    return str(self.np_random.choice(self.maps))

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

    self.current_map = self._select_next_map()
    self.game.set_doom_map(self.current_map)
    self.game.new_episode()
    self._reset_tracking()

    self.prev_stats = self._read_stats()
    start_tile = self._get_tile(self.prev_stats["x"], self.prev_stats["y"])
    self.visited_tiles.add(start_tile)

    return self._get_obs(self.prev_stats), {"map": self.current_map}

  def step(self, action: int):
    self.step_count += 1
    chosen_buttons = self.action_list[action]
    used_door_action = chosen_buttons[7] == 1

    if self.render_mode == "human":
      for _ in range(self.frame_skip):
        t0 = time.perf_counter()
        self.game.make_action(chosen_buttons, 1)
        if self.game.is_episode_finished():
          break
        remaining = (1.0 / 35.0) - (time.perf_counter() - t0)
        if remaining > 0:
          time.sleep(remaining)
    else:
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
        return (
            self._get_obs(terminal_stats),
            -1.0,
            True,
            False,
            {"outcome": "died", "map": self.current_map},
        )
      return (
          self._get_obs(terminal_stats),
          5.0,
          True,
          False,
          {"outcome": "level_cleared", "map": self.current_map},
      )

    curr = self._read_stats()
    reward = -0.01

    # 1. Enemies killed & damage dealt
    delta_kills = max(0.0, curr["kills"] - self.prev_stats["kills"])
    delta_damage_dealt = max(
        0.0, curr["damage_dealt"] - self.prev_stats["damage_dealt"]
    )
    reward += 100.0 * delta_kills
    reward += 5.0 * delta_damage_dealt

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

    # 4. Spatial exploration & door-opening bonus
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

      if self.steps_since_use >= 30 and self.door_bonus_cooldown == 0:
        reward += 50.0
        self.door_bonus_cooldown = 100
      else:
        reward -= 10.0

    info = {
        "map": self.current_map,
        "kills": curr["kills"],
        "tiles_explored": len(self.visited_tiles),
        "health": curr["health"],
        "armor": curr["armor"],
    }
    self.prev_stats = curr
    return self._get_obs(curr), float(reward * 0.02), terminated, truncated, info

  def close(self):
    self.game.close()


def make_env(
    wad_path: str,
    maps: Sequence[str],
    render_mode: str | None = None,
    map_mode: str = "random",
    max_steps: int = 2000,
    seed: int | None = None,
):
  def _init():
    env = DoomCampaignEnv(
        wad_path=wad_path,
        maps=maps,
        map_mode=map_mode,
        render_mode=render_mode,
        frame_skip=2,
        max_steps=max_steps,
    )
    if seed is not None:
      env.reset(seed=seed)
    return env

  return _init


def get_run_tag(maps: Sequence[str], is_all_maps: bool) -> str:
  if is_all_maps:
    return "all_maps"
  if len(maps) == 1:
    return maps[0].lower()
  return f"{len(maps)}maps_{maps[0].lower()}_to_{maps[-1].lower()}"


def train(
    wad_path: str,
    maps: Sequence[str],
    run_tag: str,
    total_timesteps: int = 1_500_000,
    n_envs: int = 4,
    max_steps: int = 2000,
    base_seed: int = 42,
):
  verify_cuda()

  env_fns = [
      make_env(
          wad_path=wad_path,
          maps=maps,
          render_mode=None,
          map_mode="random",
          max_steps=max_steps,
          seed=base_seed + rank,
      )
      for rank in range(n_envs)
  ]
  train_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

  policy_kwargs = dict(
      features_extractor_class=DoomMultiModalExtractor,
      features_extractor_kwargs=dict(cnn_dim=384, stats_dim=64),
      lstm_hidden_size=256,
      n_lstm_layers=2,
      shared_lstm=False,
      enable_critic_lstm=True,
      net_arch=dict(pi=[128], vf=[128]),
  )

  checkpoint_cb = CheckpointCallback(
      save_freq=max(50_000 // n_envs, 1),
      save_path="./doom_lstm_checkpoints/",
      name_prefix=f"rppo_{run_tag}",
  )

  model = RecurrentPPO(
      "MultiInputLstmPolicy",
      train_env,
      learning_rate=3e-4,
      n_steps=1024,
      batch_size=256,
      n_epochs=4,
      gamma=0.99,
      gae_lambda=0.95,
      ent_coef=0.01,
      vf_coef=0.25,
      max_grad_norm=0.5,
      policy_kwargs=policy_kwargs,
      device="cuda",
      verbose=1,
  )

  print(
      f"Training RecurrentPPO on {len(maps)} map(s): {list(maps)} | "
      f"Device: {model.device} ({n_envs} parallel envs)..."
  )
  model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)
  save_name = f"vizdoom_{run_tag}_rppo"
  model.save(save_name)
  print(f"Saved model to {save_name}.zip")
  train_env.close()


def play(
    wad_path: str,
    maps: Sequence[str],
    model_path: str,
    episodes: int | None = None,
    max_steps: int = 2000,
):
  th.set_num_threads(1)
  n_episodes = episodes if episodes is not None else max(len(maps), 3)

  raw_env = DummyVecEnv([
      make_env(
          wad_path=wad_path,
          maps=maps,
          render_mode="human",
          map_mode="round_robin",
          max_steps=max_steps,
      )
  ])

  custom_objects = {
      "policy_kwargs": dict(
          features_extractor_class=DoomMultiModalExtractor,
          features_extractor_kwargs=dict(cnn_dim=384, stats_dim=64),
          lstm_hidden_size=256,
          n_lstm_layers=1,
          shared_lstm=False,
          enable_critic_lstm=True,
          net_arch=dict(pi=[128], vf=[128]),
      ),
      "lr_schedule": lambda _: 3e-4,
      "clip_range": lambda _: 0.2,
  }

  model = RecurrentPPO.load(
      model_path,
      env=raw_env,
      device="cpu",
      custom_objects=custom_objects,
  )
  eval_env = model.get_env()

  for ep in range(1, n_episodes + 1):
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

    ep_info = infos[0]
    print(
        f"Episode {ep} ({ep_info.get('map', '?')}) finished | "
        f"Total Reward: {ep_reward:.2f} | Info: {ep_info}"
    )

  eval_env.close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--wad",
      type=str,
      default="DOOM.WAD",
      help="Path to DOOM.WAD, doom1.wad, freedoom1.wad, or freedoom2.wad",
  )
  parser.add_argument(
      "--map",
      type=str,
      default=None,
      help="Single map name (e.g., E1M1 or MAP01)",
  )
  parser.add_argument(
      "--maps",
      nargs="+",
      default=None,
      help="Subset of maps, space- or comma-separated (e.g., --maps E1M1 E1M2 E1M3)",
  )
  parser.add_argument(
      "--all-maps",
      action="store_true",
      help="Auto-discover and use every map in the WAD",
  )
  parser.add_argument(
      "--no-secrets",
      action="store_true",
      help="Exclude secret levels (E1M9..E4M9, MAP31, MAP32) when using --all-maps",
  )
  parser.add_argument(
      "--bundled",
      action="store_true",
      help="Use ViZDoom's bundled freedoom2.wad out of the box",
  )
  parser.add_argument("--mode", choices=["train", "play"], default="train")
  parser.add_argument("--steps", type=int, default=1_500_000)
  parser.add_argument("--max-steps", type=int, default=3000)
  parser.add_argument("--envs", type=int, default=4)
  parser.add_argument("--episodes", type=int, default=None)
  parser.add_argument("--model", type=str, default=None)

  args = parser.parse_args()

  if args.bundled:
    wad_path = os.path.join(os.path.dirname(vzd.__file__), "freedoom2.wad")
    default_map = "MAP01"
  else:
    wad_path = args.wad
    default_map = "E1M1"

  if args.all_maps:
    target_maps = discover_wad_maps(
        wad_path, include_secrets=not args.no_secrets
    )
  elif args.maps:
    # Support both "--maps E1M1 E1M2" and "--maps E1M1,E1M2"
    target_maps = [
        m.strip().upper()
        for item in args.maps
        for m in item.split(",")
        if m.strip()
    ]
  elif args.map:
    target_maps = [args.map.upper()]
  else:
    target_maps = [default_map]

  run_tag = get_run_tag(target_maps, is_all_maps=args.all_maps)
  model_path = args.model or f"vizdoom_{run_tag}_rppo.zip"

  if args.mode == "train":
    train(
        wad_path=wad_path,
        maps=target_maps,
        run_tag=run_tag,
        total_timesteps=args.steps,
        n_envs=args.envs,
        max_steps=args.max_steps,
    )
  else:
    play(
        wad_path=wad_path,
        maps=target_maps,
        model_path=model_path,
        episodes=args.episodes,
        max_steps=args.max_steps,
    )