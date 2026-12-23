from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from enum import Enum, Flag, IntEnum
import gzip
from importlib import resources
import json
import operator
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Union

import numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from ._env_supermariobrosnes_turbo_emu import (
    _RetroVecEnv as _CoreRetroVecEnv,
    extra_info_descriptors as _native_extra_info_descriptors,
)
from .action_tables import (
    ActionTable,
    load_action_tables,
    resolve_custom_action,
)
from .roms import game_data_path, resolve_required_rom_path


VISIBLE_WIDTH = 240
VISIBLE_HEIGHT = 224
NES_BUTTONS = ("B", None, "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A")
BUTTON_TO_INDEX = {name: index for index, name in enumerate(NES_BUTTONS) if name is not None}
ACTION_TABLES, ACTION_SETS, ACTION_BUTTONS = load_action_tables(NES_BUTTONS)
ACTION_MEANINGS = ACTION_SETS["basic"]
CORE_ACTION_MEANINGS = tuple(ACTION_BUTTONS)
MASK_BIT_WEIGHTS = (1 << np.arange(len(NES_BUTTONS), dtype=np.uint16)).astype(np.uint16)
STABLE_RETRO_BUTTON_COMBOS = ((0, 16, 32), (0, 64, 128), (0, 1, 256, 257))
DEFAULT_STABLE_RETRO_GAME = "SuperMarioBros-Nes-v0"
GZIP_MAGIC = b"\x1f\x8b"
_STATE_UNSET = object()
INFO_KEYS = (
    "x_pos",
    "coins",
    "levelHi",
    "levelLo",
    "lives",
    "score",
    "scrolling",
    "time",
    "xscrollHi",
    "xscrollLo",
)
_EXTRA_INFO_DESCRIPTORS = tuple(
    {
        "id": int(identifier),
        "name": str(name),
        "width": int(width),
        "dtype": np.dtype(dtype),
        "enum_name": enum_name,
    }
    for identifier, name, width, dtype, enum_name in _native_extra_info_descriptors()
)
EXTRA_INFO_KEYS = tuple(descriptor["name"] for descriptor in _EXTRA_INFO_DESCRIPTORS)
AVAILABLE_INFO_KEYS = INFO_KEYS + EXTRA_INFO_KEYS
_EXTRA_INFO_BY_NAME = {
    descriptor["name"]: descriptor for descriptor in _EXTRA_INFO_DESCRIPTORS
}
_BASE_INFO_ARRAYS = (
    ("x_pos", "_x_pos"),
    ("coins", "_coins"),
    ("levelHi", "_level_hi"),
    ("levelLo", "_level_lo"),
    ("lives", "_lives"),
    ("score", "_score"),
    ("scrolling", "_scrolling"),
    ("time", "_time"),
    ("xscrollHi", "_xscroll_hi"),
    ("xscrollLo", "_xscroll_lo"),
)
StateSpec = Union[str, Path, bytes, bytearray, memoryview]


class Actions(Enum):
    """Small Stable Retro action-mode stand-in for SMB-only compatibility."""

    ALL = 0
    FILTERED = 1
    DISCRETE = 2
    MULTI_DISCRETE = 3


class AreaType(IntEnum):
    UNKNOWN = -1
    WATER = 0
    GROUND = 1
    UNDERGROUND = 2
    CASTLE = 3


class PlayerMotion(IntEnum):
    UNKNOWN = -1
    GROUND = 0
    JUMPING_OR_SWIMMING = 1
    FALLING = 2
    CLIMBING = 3


class PlayerPower(IntEnum):
    UNKNOWN = -1
    SMALL = 0
    BIG = 1
    FIRE = 2


class Direction(IntEnum):
    LEFT = -1
    NONE = 0
    RIGHT = 1


class GameMode(IntEnum):
    UNKNOWN = -1
    TITLE = 0
    GAMEPLAY = 1
    VICTORY = 2
    GAME_OVER = 3


class PlayerTask(IntEnum):
    UNKNOWN = -1
    ENTRANCE_TIMER_SETUP = 0
    VINE_AUTO_CLIMB = 1
    VERTICAL_PIPE_ENTRY = 2
    SIDE_PIPE_ENTRY = 3
    FLAGPOLE_SLIDE = 4
    LEVEL_END = 5
    LOSE_LIFE = 6
    PLAYER_ENTRANCE = 7
    PLAYER_CONTROL = 8
    CHANGE_SIZE = 9
    INJURY_BLINK = 10
    PLAYER_DEATH = 11
    FIRE_FLOWER_TRANSFORM = 12


class State(Enum):
    DEFAULT = -1
    NONE = 0


class Observations(Enum):
    IMAGE = 0
    RAM = 1


class Integrations(Flag):
    STABLE = 1
    EXPERIMENTAL_ONLY = 2
    CONTRIB_ONLY = 4
    CUSTOM_ONLY = 8
    EXPERIMENTAL = STABLE | EXPERIMENTAL_ONLY
    CONTRIB = STABLE | CONTRIB_ONLY
    CUSTOM = STABLE | CUSTOM_ONLY
    ALL = STABLE | EXPERIMENTAL_ONLY | CONTRIB_ONLY | CUSTOM_ONLY


def _expand_rom_path(path: str | Path | None) -> str:
    return str(resolve_required_rom_path(path))


def _stable_retro_state_dir() -> Path | None:
    try:
        import stable_retro.data  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        state_path = stable_retro.data.get_file_path(
            DEFAULT_STABLE_RETRO_GAME,
            "Level1-1.state",
            stable_retro.data.Integrations.ALL,
        )
    except Exception:
        return None
    if not state_path:
        return None
    return Path(state_path).parent


def _packaged_state_dir() -> Path | None:
    state_dir = resources.files(__package__).joinpath("data", DEFAULT_STABLE_RETRO_GAME)
    if not state_dir.is_dir():
        return None
    return Path(str(state_dir))


def _candidate_state_dirs(state_dir: str | Path | None = None) -> list[Path]:
    candidates: list[Path | None] = []
    if state_dir is not None:
        candidates.append(Path(state_dir).expanduser())
    candidates.append(game_data_path())
    candidates.append(_packaged_state_dir())
    candidates.append(_stable_retro_state_dir())
    dirs: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate is None:
            continue
        resolved = candidate.resolve()
        if resolved not in seen and resolved.exists():
            dirs.append(resolved)
            seen.add(resolved)
    return dirs


def list_available_states(state_dir: str | Path | None = None) -> tuple[str, ...]:
    """Return available stable-retro Super Mario Bros state names."""
    states: set[str] = set()
    for directory in _candidate_state_dirs(state_dir):
        states.update(
            path.stem for path in directory.glob("*.state") if not path.name.startswith("_")
        )
    return tuple(sorted(states))


def _resolve_state_path(state: str | Path, state_dir: str | Path | None = None) -> Path:
    raw_path = Path(state).expanduser()
    if raw_path.exists():
        return raw_path

    state_name = str(state)
    state_file = state_name if state_name.endswith(".state") else f"{state_name}.state"
    for directory in _candidate_state_dirs(state_dir):
        candidate = directory / state_file
        if candidate.exists():
            return candidate

    dirs = ", ".join(str(path) for path in _candidate_state_dirs(state_dir)) or "<none>"
    raise FileNotFoundError(
        f"could not resolve state {state_name!r}; checked direct path and state dirs: {dirs}"
    )


def _load_initial_state(
    state: StateSpec,
    state_dir: str | Path | None = None,
) -> bytes:
    if isinstance(state, (bytes, bytearray, memoryview)):
        raw = bytes(state)
    else:
        raw = _resolve_state_path(state, state_dir).read_bytes()
    if raw.startswith(GZIP_MAGIC):
        return gzip.decompress(raw)
    return raw


def _state_label(state: StateSpec, fallback: str) -> str:
    if isinstance(state, (bytes, bytearray, memoryview)):
        return fallback
    return str(state)


def _normalize_state_config(
    state: Any,
    state_catalog: Sequence[StateSpec] | None,
) -> tuple[list[bytes], tuple[str, ...]]:
    if state_catalog is None:
        if state is _STATE_UNSET or state is None:
            state = State.DEFAULT
        if isinstance(state, Mapping) or (
            isinstance(state, Sequence)
            and not isinstance(state, (str, bytes, bytearray, memoryview))
        ):
            raise TypeError("state must be a single state; use state_catalog for multiple states")
        state = _normalize_state_value(state)
        if state is None:
            return [], ()
        return [_load_initial_state(state)], (_state_label(state, "state-0"),)

    if state is not None and state is not _STATE_UNSET:
        raise ValueError("state and state_catalog are mutually exclusive")
    if isinstance(state_catalog, (str, bytes, bytearray, memoryview)) or not isinstance(
        state_catalog, Sequence
    ):
        raise TypeError("state_catalog must be a sequence of states")
    states = [_normalize_state_value(value) for value in state_catalog]
    if not states:
        raise ValueError("state_catalog must contain at least one state")
    if any(value is None for value in states):
        raise ValueError("state_catalog entries must resolve to saved states")
    labels = tuple(
        _state_label(state_value, f"state-{index}")
        for index, state_value in enumerate(states)
    )
    duplicates = sorted(label for label in set(labels) if labels.count(label) > 1)
    if duplicates:
        names = ", ".join(repr(name) for name in duplicates)
        raise ValueError(f"state_catalog contains duplicate states: {names}")
    return [_load_initial_state(state_value) for state_value in states], labels


def _public_action_bits_to_controller_byte(action_bits: int) -> int:
    """Translate Stable Retro's nine public NES slots to the hardware byte."""
    return ((action_bits & 1) << 1) | ((action_bits >> 8) & 1) | (action_bits & 0xFC)


def _filter_public_action_bits(action_bits: int) -> int:
    """Apply Stable Retro's exact per-group restricted-action filtering."""
    filtered = 0
    for combo in STABLE_RETRO_BUTTON_COMBOS:
        group_mask = 0
        for valid_action in combo:
            group_mask |= valid_action
        group_action = action_bits & group_mask
        if group_action in combo:
            filtered |= group_action
    return filtered


def _discrete_action_to_public_bits(action: int) -> int:
    """Decode one Stable Retro discrete action in its mixed-radix order."""
    value = int(action)
    if value < 0 or value >= 36:
        raise ValueError("DISCRETE actions must be in [0, 35]")
    action_bits = 0
    for combo in STABLE_RETRO_BUTTON_COMBOS:
        current = value % len(combo)
        value //= len(combo)
        action_bits |= combo[current]
    return action_bits


def _named_action_controller_bytes(actions: Sequence[Any]) -> np.ndarray:
    controller_bytes = np.empty((len(actions),), dtype=np.uint8)
    for action_index, action in enumerate(actions):
        buttons = ACTION_BUTTONS[action] if isinstance(action, str) else action
        public_bits = 0
        for button in buttons:
            public_bits |= 1 << BUTTON_TO_INDEX[button]
        controller_bytes[action_index] = _public_action_bits_to_controller_byte(public_bits)
    return controller_bytes


DISCRETE_CONTROLLER_BYTES = np.asarray(
    [
        _public_action_bits_to_controller_byte(_discrete_action_to_public_bits(action))
        for action in range(36)
    ],
    dtype=np.uint8,
)


def action_mask(action_name: str) -> np.ndarray:
    """Return a single SMB button mask for a named core action."""
    if action_name not in ACTION_BUTTONS:
        valid = ", ".join(CORE_ACTION_MEANINGS)
        raise ValueError(f"unknown action {action_name!r}; valid actions: {valid}")
    mask = np.zeros((len(NES_BUTTONS),), dtype=np.uint8)
    for button in ACTION_BUTTONS[action_name]:
        mask[BUTTON_TO_INDEX[button]] = 1
    return mask


def action_batch(actions: str | Sequence[str], num_envs: int) -> np.ndarray:
    """Return an `(num_envs, num_buttons)` SMB action mask batch."""
    if num_envs <= 0:
        raise ValueError("num_envs must be positive")
    if isinstance(actions, str):
        names = [actions] * num_envs
    else:
        names = [str(action) for action in actions]
        if len(names) != num_envs:
            raise ValueError(
                "action sequences must provide exactly one action per env slot: "
                f"got {len(names)} actions for num_envs={num_envs}"
            )
    masks = np.zeros((num_envs, len(NES_BUTTONS)), dtype=np.uint8)
    for env_idx, name in enumerate(names):
        masks[env_idx] = action_mask(name)
    return masks


def _normalize_action_mode(value: Any) -> str:
    name = getattr(value, "name", value)
    text = str(name).split(".")[-1].upper()
    if text not in {"ALL", "FILTERED", "DISCRETE", "MULTI_DISCRETE"}:
        raise ValueError(
            "use_restricted_actions must be a built-in action mode, metadata preset, "
            "or inline action table"
        )
    return text


def _normalize_obs_copy(obs_copy: str) -> str:
    if isinstance(obs_copy, bool):
        raise ValueError("obs_copy must be 'copy', 'safe_view', or 'unsafe_view'")
    mode = str(obs_copy).lower()
    if mode in {"copy", "safe_view", "unsafe_view"}:
        return mode
    raise ValueError("obs_copy must be 'copy', 'safe_view', or 'unsafe_view'")


def _is_stable_integration(value: Any) -> bool:
    name = getattr(value, "name", None)
    if name is not None:
        return str(name).split(".")[-1].casefold() == "stable"
    if isinstance(value, str):
        return value.strip().casefold() == "stable"
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        return operator.index(value) == 1
    except TypeError:
        return False


def _normalize_info_keys(info_keys: Any) -> list[str] | None:
    if info_keys is None:
        return None
    if isinstance(info_keys, str):
        raise ValueError("info_filter keys must be a sequence of strings, not a string")
    requested = [str(key) for key in info_keys]
    unknown = sorted(set(requested) - set(AVAILABLE_INFO_KEYS))
    if unknown:
        raise ValueError(f"unknown info key(s): {', '.join(unknown)}")
    selected = set(requested)
    return [key for key in AVAILABLE_INFO_KEYS if key in selected]


def _normalize_info_filter(info_filter: Any) -> tuple[str, list[str] | None]:
    if info_filter is None:
        return "all", None
    if isinstance(info_filter, str):
        return _validate_info_mode(info_filter), None
    if not isinstance(info_filter, Mapping):
        raise ValueError("info_filter must be a mode string or a mapping with mode/keys")
    unknown = set(info_filter) - {"mode", "keys"}
    if unknown:
        names = ", ".join(sorted(str(key) for key in unknown))
        raise ValueError(f"unknown info_filter keys: {names}")
    return _validate_info_mode(str(info_filter.get("mode", "all"))), _normalize_info_keys(
        info_filter.get("keys", None),
    )


def _validate_info_mode(mode: str) -> str:
    normalized = str(mode).lower()
    if normalized not in {"all", "terminal", "none"}:
        raise ValueError("info_filter mode must be 'all', 'terminal', or 'none'")
    return normalized


def _normalize_reward_clip(reward_clip: bool | Sequence[float]) -> tuple[bool, float, float]:
    if not reward_clip:
        return False, -1.0, 1.0
    if reward_clip is True:
        return True, -1.0, 1.0
    if not isinstance(reward_clip, Sequence) or isinstance(reward_clip, (str, bytes, bytearray)):
        raise ValueError("reward_clip must be False, True, or a (low, high) pair")
    if len(reward_clip) != 2:
        raise ValueError("reward_clip must be False, True, or a (low, high) pair")
    low, high = float(reward_clip[0]), float(reward_clip[1])
    if low > high:
        raise ValueError("reward_clip low must be <= high")
    return True, low, high


def _normalize_obs_layout(obs_layout: str) -> str:
    layout = str(obs_layout).lower()
    if layout not in {"chw", "hwc"}:
        raise ValueError("obs_layout must be 'chw' or 'hwc'")
    return layout


def _normalize_resize_algorithm(obs_resize_algorithm: str) -> str:
    algorithm = str(obs_resize_algorithm).lower()
    if algorithm not in {"area", "nearest", "bilinear"}:
        raise ValueError("obs_resize_algorithm must be one of: nearest, bilinear, area")
    return algorithm


def _normalize_obs_crop_mode(obs_crop_mode: str) -> Literal["remove", "mask"]:
    mode = str(obs_crop_mode).lower()
    if mode not in {"remove", "mask"}:
        raise ValueError("obs_crop_mode must be 'remove' or 'mask'")
    return mode  # type: ignore[return-value]


def _normalize_obs_crop_fill(obs_crop_fill: int) -> int:
    try:
        fill = int(obs_crop_fill)
    except (TypeError, ValueError) as exc:
        raise ValueError("obs_crop_fill must be in [0, 255]") from exc
    if fill < 0 or fill > 255:
        raise ValueError("obs_crop_fill must be in [0, 255]")
    return fill


def _normalize_retro_crop(obs_crop: Sequence[int] | None) -> tuple[int, int, int, int]:
    if obs_crop is None:
        return 0, 0, 0, 0
    if len(obs_crop) != 4:
        raise ValueError("obs_crop must be a (top, bottom, left, right) tuple")
    top, bottom, left, right = (int(value) for value in obs_crop)
    if min(top, right, bottom, left) < 0:
        raise ValueError("obs_crop values must be non-negative")
    if top + bottom >= VISIBLE_HEIGHT or left + right >= VISIBLE_WIDTH:
        raise ValueError("obs_crop removes the whole visible frame")
    return top, bottom, left, right


def _normalize_retro_resize(
    obs_resize: Sequence[int] | None,
    source_width: int,
    source_height: int,
) -> tuple[int, int]:
    if obs_resize is None:
        return source_width, source_height
    if len(obs_resize) != 2:
        raise ValueError("obs_resize must be a (height, width) tuple")
    height, width = (int(value) for value in obs_resize)
    if width <= 0 or height <= 0:
        raise ValueError("obs_resize dimensions must be positive")
    return width, height


class EnvSuperMarioBrosNesTurboEmuVecEnv(VectorEnv):
    """Gymnasium VectorEnv for the native Super Mario Bros NES fast path.

    ``state`` accepts one saved state. ``state_catalog`` accepts the ordered,
    immutable set of saved states selectable by this environment. Selected
    lanes load exact entries through ``options["state_indices"]``.

    ``num_threads=None`` uses Rayon's process-global automatic thread pool.
    A positive value creates a private pool for this environment, capped by the
    lane count and the machine's available parallelism.
    """

    metadata = {
        "render_modes": ["rgb_array"],
        "autoreset_mode": AutoresetMode.DISABLED,
        "turbo_api_version": 2,
        "transition_transport": "numpy",
    }
    supports_live_snapshots = True
    snapshot_codec_api_version = 2
    snapshot_codec_id = "env-supermariobrosnes-turbo-emu.portable-v2"
    snapshot_codec_metadata = MappingProxyType(
        {
            "api_version": snapshot_codec_api_version,
            "codec_id": snapshot_codec_id,
            "payload_kind": "portable_bytes",
            "restore_semantics": ("episode_start", "continuation"),
        }
    )
    _BUTTON_COMBOS = STABLE_RETRO_BUTTON_COMBOS

    def __init__(
        self,
        game: str,
        state: Any = None,
        scenario: str | None = None,
        info: str | None = None,
        use_restricted_actions: Actions | str | ActionTable = "default",
        record: bool = False,
        players: int = 1,
        inttype: Any = "stable",
        obs_type: Any = "image",
        render_mode: Literal["rgb_array"] | None = None,
        *,
        num_envs: int = 1,
        num_threads: int | None = None,
        rom_path: str | Path | None = None,
        transport: str = "default",
        obs_copy: str = "safe_view",
        obs_resize: Sequence[int] | None = (84, 84),
        obs_crop: Sequence[int] | None = None,
        obs_crop_mode: Literal["remove", "mask"] = "remove",
        obs_crop_fill: int = 0,
        obs_grayscale: bool = True,
        obs_resize_algorithm: str = "area",
        obs_layout: str = "chw",
        frame_skip: int = 4,
        frame_stack: int = 4,
        maxpool_last_two: bool = False,
        noop_reset_max: int = 0,
        noop_reset_include_zero: bool = False,
        use_fire_reset: bool = False,
        sticky_action_prob: float = 0.0,
        reward_clip: bool | Sequence[float] = False,
        info_filter: Any = "all",
        info_frame_stack_keys: Sequence[str] | None = None,
        state_catalog: Sequence[StateSpec] | None = None,
    ) -> None:
        if str(game) != DEFAULT_STABLE_RETRO_GAME:
            raise ValueError(f"EnvSuperMarioBrosNesTurboEmuVecEnv only supports {DEFAULT_STABLE_RETRO_GAME!r}")
        if players != 1:
            raise ValueError("EnvSuperMarioBrosNesTurboEmuVecEnv currently supports players=1")
        if record:
            raise ValueError("EnvSuperMarioBrosNesTurboEmuVecEnv does not support movie recording")
        obs_type_name = getattr(obs_type, "name", obs_type)
        if obs_type is not None and str(obs_type_name).split(".")[-1].upper() != "IMAGE":
            raise ValueError("EnvSuperMarioBrosNesTurboEmuVecEnv currently supports image observations only")
        if info not in (None, "data"):
            raise ValueError("info must be None or 'data'; SMB signals are built in")
        if scenario not in (None, "scenario"):
            raise ValueError("scenario must be None or 'scenario'; SMB termination is built in")
        if not _is_stable_integration(inttype):
            raise ValueError("inttype must select the Stable integration")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if transport == "default":
            transport = "numpy"
        if transport != "numpy":
            raise ValueError("transport must be 'default' or 'numpy'")
        if info_frame_stack_keys is not None:
            raise ValueError("info_frame_stack_keys is unsupported and must be None")
        if use_fire_reset:
            raise ValueError("use_fire_reset is not applicable to Super Mario Bros NES")

        if num_threads is not None:
            num_threads = int(num_threads)
            if num_threads <= 0:
                raise ValueError("num_threads must be > 0")

        noop_reset_max = int(noop_reset_max)
        sticky_action_prob = float(sticky_action_prob)
        if noop_reset_max < 0:
            raise ValueError("noop_reset_max must be non-negative")
        if not 0.0 <= sticky_action_prob <= 1.0:
            raise ValueError("sticky_action_prob must be between 0.0 and 1.0")
        crop_top, crop_bottom, crop_left, crop_right = _normalize_retro_crop(obs_crop)
        normalized_crop_mode = _normalize_obs_crop_mode(obs_crop_mode)
        normalized_crop_fill = _normalize_obs_crop_fill(obs_crop_fill)
        has_crop = any((crop_top, crop_bottom, crop_left, crop_right))
        mask_crop = normalized_crop_mode == "mask" and has_crop
        source_width = VISIBLE_WIDTH if mask_crop else VISIBLE_WIDTH - crop_left - crop_right
        source_height = VISIBLE_HEIGHT if mask_crop else VISIBLE_HEIGHT - crop_top - crop_bottom
        resize_width, resize_height = _normalize_retro_resize(obs_resize, source_width, source_height)
        if isinstance(use_restricted_actions, str) and use_restricted_actions == "default":
            use_restricted_actions = Actions.FILTERED
        builtin_name = getattr(use_restricted_actions, "name", use_restricted_actions)
        builtin_text = str(builtin_name).split(".")[-1].casefold()
        if builtin_text in {"all", "filtered", "discrete", "multi_discrete"}:
            action_mode = _normalize_action_mode(use_restricted_actions)
            action_preset = None
            action_table = None
            action_meanings = None
            action_table_hash = None
            normalized_restricted_actions = Actions[action_mode]
        else:
            custom = resolve_custom_action(
                use_restricted_actions,
                buttons=NES_BUTTONS,
                tables=ACTION_TABLES,
            )
            action_mode = "CUSTOM_DISCRETE"
            action_preset = custom.preset
            action_table = custom.table
            action_meanings = custom.meanings
            action_table_hash = custom.table_hash
            normalized_restricted_actions = use_restricted_actions
        self.autoreset_mode = AutoresetMode.DISABLED
        self.transport = transport
        self.game = str(game)
        self.action_meanings = action_meanings
        self.action_preset = action_preset
        self.action_table = action_table
        self.action_table_hash = action_table_hash
        self.action_mode = action_mode.lower()
        self._named_action_controller_bytes = (
            _named_action_controller_bytes(self.action_table)
            if self.action_table is not None
            else None
        )
        initial_states, state_names = _normalize_state_config(
            state,
            state_catalog,
        )
        self.obs_layout = _normalize_obs_layout(obs_layout)
        self.obs_copy = _normalize_obs_copy(obs_copy)
        self.observation_ownership = (
            "owned"
            if self.obs_copy == "copy"
            else "unsafe_view" if self.obs_copy == "unsafe_view" else "safe_view"
        )
        self.observation_buffer_depth = (
            None
            if self.obs_copy == "copy"
            else 1 if self.obs_copy == "unsafe_view" else 2
        )
        self._info_mode, self._info_keys = _normalize_info_filter(info_filter)
        selected_extra_names = (
            set()
            if self._info_mode == "none" or self._info_keys is None
            else set(self._info_keys) & set(EXTRA_INFO_KEYS)
        )
        self._selected_extra_descriptors = tuple(
            descriptor
            for descriptor in _EXTRA_INFO_DESCRIPTORS
            if descriptor["name"] in selected_extra_names
        )
        selected_extra_ids = [
            descriptor["id"] for descriptor in self._selected_extra_descriptors
        ]
        self.reward_clip, self.reward_clip_low, self.reward_clip_high = _normalize_reward_clip(reward_clip)
        self.obs_resize_algorithm = _normalize_resize_algorithm(obs_resize_algorithm)
        self.obs_crop_mode = normalized_crop_mode
        self.obs_crop_fill = normalized_crop_fill
        self.crop_left = crop_left
        self.crop_right = crop_right
        self._output_resize_width = int(resize_width)
        self._output_resize_height = int(resize_height)
        if self._output_resize_width <= 0 or self._output_resize_height <= 0:
            raise ValueError("resize_width and resize_height must be > 0")
        self._core = _CoreRetroVecEnv(
            _expand_rom_path(_resolve_rom_path(str(game), rom_path)),
            num_envs,
            frame_skip,
            bool(obs_grayscale),
            frame_stack,
            crop_top,
            crop_bottom,
            self._output_resize_width,
            self._output_resize_height,
            initial_states,
            list(state_names),
            0,
            bool(maxpool_last_two),
            noop_reset_max,
            sticky_action_prob,
            crop_left,
            crop_right,
            normalized_crop_mode,
            normalized_crop_fill,
            self.obs_resize_algorithm,
            num_threads,
            selected_extra_ids,
            bool(noop_reset_include_zero),
        )
        self._state_catalog = tuple(state_names)
        self.num_envs = self._core.num_envs
        self.num_threads = self._core.num_threads
        self.num_buttons = len(NES_BUTTONS)
        self.buttons = tuple(NES_BUTTONS)
        self._action_mode = action_mode
        self._mask_to_controller_bytes = self._build_mask_to_controller_bytes()
        self.button_combos = [list(combo) for combo in self._BUTTON_COMBOS]
        self.use_restricted_actions = normalized_restricted_actions
        self.frame_skip = self._core.frame_skip
        self.obs_grayscale = self._core.grayscale
        self.frame_stack = self._core.frame_stack
        self.maxpool_last_two = self._core.frame_maxpool
        self.noop_reset_max = self._core.noop_reset_max
        self.noop_reset_include_zero = bool(noop_reset_include_zero)
        self.sticky_action_prob = self._core.sticky_action_prob
        self.crop_top = crop_top
        self.crop_bottom = crop_bottom
        self.resize_width = self._output_resize_width
        self.resize_height = self._output_resize_height
        if action_mode == "CUSTOM_DISCRETE":
            self.single_action_space = spaces.Discrete(len(self.action_meanings))
            self.action_space = spaces.MultiDiscrete(
                [len(self.action_meanings)] * self.num_envs
            )
        elif action_mode == "DISCRETE":
            self.single_action_space = spaces.Discrete(36)
            self.action_space = spaces.MultiDiscrete([36] * self.num_envs)
        elif action_mode == "MULTI_DISCRETE":
            self.single_action_space = spaces.MultiDiscrete(
                [len(combo) for combo in self._BUTTON_COMBOS]
            )
            self.action_space = batch_space(self.single_action_space, self.num_envs)
        else:
            self.single_action_space = spaces.MultiBinary(self.num_buttons)
            self.action_space = spaces.MultiBinary((self.num_envs, self.num_buttons))
        self._public_channels = self._core.obs_shape()[1]
        if self.obs_layout == "chw":
            self._single_obs_shape = (
                self._public_channels,
                self._output_resize_height,
                self._output_resize_width,
            )
        else:
            self._single_obs_shape = (
                self._output_resize_height,
                self._output_resize_width,
                self._public_channels,
            )
        self.single_observation_space = spaces.Box(
            low=0,
            high=255,
            shape=self._single_obs_shape,
            dtype=np.uint8,
        )
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.render_mode = render_mode
        self.closed = False
        self.live_snapshots_deterministic = True
        self.capabilities = MappingProxyType(
            {
                "supported_action_modes": (
                    "all",
                    "filtered",
                    "discrete",
                    "multi_discrete",
                    "custom_discrete",
                ),
                "supported_observation_layouts": ("chw", "hwc"),
                "supported_observation_color_modes": ("grayscale", "rgb"),
                "supported_resize_algorithms": ("nearest", "bilinear", "area"),
                "supported_crop_modes": ("remove", "mask"),
                "supported_observation_copy_modes": (
                    "copy",
                    "safe_view",
                    "unsafe_view",
                ),
                "supported_transition_transports": ("numpy",),
                "supports_async_step": True,
                "supports_branching": False,
                "supports_device_api": False,
                "supports_emulator_ram": True,
                "supports_enemy_variants": False,
                "supports_fire_reset": False,
                "supports_info_frame_stack": False,
                "supports_live_snapshots": True,
                "supports_maxpool_last_two": True,
                "supports_noop_reset": True,
                "supports_per_lane_rgb": render_mode == "rgb_array",
                "supports_reward_clipping": True,
                "supports_snapshot_codec": True,
                "supports_state_catalog": True,
                "supports_sticky_action_prob": True,
                "supports_surface_variants": False,
            }
        )
        self._pending_seed: int | Sequence[int | None] | None = None
        self._pending_options: dict[str, Any] | list[dict[str, Any]] | None = None
        self._step_pending = False
        self._initialized = np.zeros((self.num_envs,), dtype=np.bool_)

        self._actions = np.zeros((self.num_envs,), dtype=np.uint8)
        self._last_action_masks: np.ndarray | None = None
        self._last_controller_bytes = np.empty((self.num_envs,), dtype=np.uint8)
        self._obs = np.empty(self._core.obs_shape(), dtype=np.uint8)
        self._safe_public_obs = [
            np.empty((self.num_envs, *self._single_obs_shape), dtype=np.uint8),
            np.empty((self.num_envs, *self._single_obs_shape), dtype=np.uint8),
        ]
        self._safe_public_obs_index = 0
        self._rewards = np.empty((self.num_envs,), dtype=np.float32)
        self._reward_return = np.empty((self.num_envs,), dtype=np.float32)
        self._terminated = np.empty((self.num_envs,), dtype=np.bool_)
        self._truncated = np.empty((self.num_envs,), dtype=np.bool_)
        self._x_pos = np.empty((self.num_envs,), dtype=np.uint16)
        self._coins = np.empty((self.num_envs,), dtype=np.uint8)
        self._level_hi = np.empty((self.num_envs,), dtype=np.int16)
        self._level_lo = np.empty((self.num_envs,), dtype=np.int16)
        self._lives = np.empty((self.num_envs,), dtype=np.int16)
        self._score = np.empty((self.num_envs,), dtype=np.uint32)
        self._scrolling = np.empty((self.num_envs,), dtype=np.int16)
        self._time = np.empty((self.num_envs,), dtype=np.uint16)
        self._xscroll_hi = np.empty((self.num_envs,), dtype=np.uint8)
        self._xscroll_lo = np.empty((self.num_envs,), dtype=np.uint8)
        extra_width = sum(
            descriptor["width"] for descriptor in self._selected_extra_descriptors
        )
        if self._core.extra_info_shape() != (self.num_envs, extra_width):
            raise RuntimeError("native extra info shape does not match selected descriptors")
        self._extra_info = (
            np.empty((self.num_envs, extra_width), dtype=np.int64)
            if extra_width
            else None
        )
        self._extra_info_offsets: dict[str, tuple[int, int]] = {}
        offset = 0
        for descriptor in self._selected_extra_descriptors:
            end = offset + descriptor["width"]
            self._extra_info_offsets[descriptor["name"]] = (offset, end)
            offset = end
        if self._info_mode == "none":
            signal_specs: dict[str, Mapping[str, Any]] = {}
        else:
            selected_keys = (
                set(AVAILABLE_INFO_KEYS)
                if self._info_keys is None
                else set(self._info_keys)
            )
            signal_specs = {
                key: {
                    "dtype": "int64",
                    "shape": (),
                    "available_on_reset": True,
                    "available_on_step": True,
                }
                for key, _attr_name in _BASE_INFO_ARRAYS
                if key in selected_keys
            }
            for descriptor in self._selected_extra_descriptors:
                signal_specs[descriptor["name"]] = {
                    "dtype": descriptor["dtype"].name,
                    "shape": (
                        ()
                        if descriptor["width"] == 1
                        else (descriptor["width"],)
                    ),
                    "available_on_reset": True,
                    "available_on_step": True,
                }
        self.signal_schema = MappingProxyType(
            {
                name: MappingProxyType(dict(spec))
                for name, spec in signal_specs.items()
            }
        )
        self._active_state_indices = np.empty((self.num_envs,), dtype=np.int32)
        self._info_all_lanes_mask = np.ones((self.num_envs,), dtype=np.bool_)
        self._rgb_frames: np.ndarray | None = (
            np.empty(self._core.rgb_frame_shape(), dtype=np.uint8)
            if render_mode == "rgb_array"
            else None
        )
        self._write_active_state_indices()

    def reset(
        self,
        *,
        seed: int | Sequence[int | None] | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.closed:
            raise RuntimeError("cannot reset a closed environment")
        if self._step_pending:
            raise RuntimeError("cannot reset while an asynchronous step is pending")
        if options is None and isinstance(self._pending_options, dict):
            reset_options = dict(self._pending_options)
        else:
            reset_options = {} if options is None else dict(options)
        reset_mask = reset_options.pop("reset_mask", None)
        if reset_mask is None:
            reset_mask = np.ones(self.num_envs, dtype=np.bool_)
        elif not isinstance(reset_mask, np.ndarray):
            raise TypeError("options['reset_mask'] must be a NumPy array")
        elif reset_mask.shape != (self.num_envs,):
            raise ValueError(f"options['reset_mask'] must have shape {(self.num_envs,)}")
        elif reset_mask.dtype != np.bool_:
            raise TypeError("options['reset_mask'] must have dtype np.bool_")
        elif not np.any(reset_mask):
            raise ValueError("options['reset_mask'] must select at least one lane")

        snapshots = reset_options.pop("snapshots", None)
        if snapshots is None:
            snapshot_values: list[Any | None] = [None] * self.num_envs
        else:
            if isinstance(snapshots, (str, bytes, bytearray)) or not isinstance(
                snapshots, Sequence
            ):
                raise TypeError("options['snapshots'] must be a lane-aligned sequence")
            if len(snapshots) != self.num_envs:
                raise ValueError(
                    f"options['snapshots'] must have length {self.num_envs}"
                )
            snapshot_values = list(snapshots)
        snapshot_mask = np.asarray(
            [value is not None for value in snapshot_values], dtype=np.bool_
        )
        if np.any(snapshot_mask & ~reset_mask):
            raise ValueError("snapshots may only be supplied for selected reset lanes")

        state_indices = reset_options.pop("state_indices", None)
        if reset_options:
            names = ", ".join(sorted(reset_options))
            raise ValueError(f"unsupported reset option(s): {names}")
        if state_indices is None:
            default_index = 0 if self.state_catalog else -1
            state_indices = np.full(self.num_envs, default_index, dtype=np.int32)
            state_indices[snapshot_mask] = -1
        elif not isinstance(state_indices, np.ndarray):
            raise TypeError("options['state_indices'] must be a NumPy array")
        elif state_indices.shape != (self.num_envs,):
            raise ValueError(f"options['state_indices'] must have shape {(self.num_envs,)}")
        elif state_indices.dtype != np.int32:
            raise TypeError("options['state_indices'] must have dtype np.int32")
        if np.any(state_indices[snapshot_mask] != -1):
            raise ValueError(
                "snapshot reset lanes must use -1 for the static state selector"
            )
        static_mask = reset_mask & ~snapshot_mask
        if self.state_catalog:
            selected = state_indices[static_mask]
            if np.any(selected < 0) or np.any(selected >= len(self.state_catalog)):
                raise ValueError("selected state_indices entries must index state_catalog")
        elif np.any(state_indices[static_mask] != -1):
            raise ValueError("state_indices require a non-empty state_catalog")

        seeds = self._normalize_reset_seed(seed)
        if any(seeds[index] is not None for index in np.flatnonzero(snapshot_mask)):
            raise ValueError("snapshot reset lanes cannot also specify a seed")
        if seed is not None and not isinstance(seed, Sequence):
            super().reset(seed=int(seed))
        if snapshots is None:
            self._core.reset_masked_into(self._obs, reset_mask, state_indices, seeds)
        else:
            self._core.reset_mixed_into(
                self._obs, reset_mask, state_indices, seeds, snapshot_values
            )
        self._rewards[reset_mask] = 0
        self._terminated[reset_mask] = False
        self._truncated[reset_mask] = False
        self._initialized[reset_mask] = True
        self._write_active_state_indices()
        self._write_info_arrays()
        self._write_extra_info_arrays()
        lane_infos: list[dict[str, Any]] = []
        for index in range(self.num_envs):
            if not bool(reset_mask[index]):
                lane_infos.append({})
                continue
            info = self._reset_info_dict(index)
            info["start_source"] = 1 if bool(snapshot_mask[index]) else 0
            if self._info_mode != "none":
                game_info = self._game_info_dict(index)
                game_info.update(info)
                info = game_info
            lane_infos.append(info)
        infos = self._vector_infos(lane_infos)
        infos["state_index"] = self._active_state_indices.copy()
        infos["_state_index"] = reset_mask.copy()
        infos["start_source"] = snapshot_mask.astype(np.int8, copy=True)
        infos["_start_source"] = reset_mask.copy()
        infos["noop_reset_count"] = np.asarray(
            self._core.last_noop_reset_counts(), dtype=np.int64
        )
        infos["_noop_reset_count"] = static_mask.copy()
        self._pending_seed = None
        self._pending_options = None
        return self._return_obs(), infos

    def _normalize_reset_seed(
        self,
        seed: int | Sequence[int | None] | None,
    ) -> list[int | None]:
        if seed is None:
            seed = self._pending_seed
        if seed is None:
            return [None for _ in range(self.num_envs)]
        if isinstance(seed, Sequence) and not isinstance(seed, (str, bytes, bytearray)):
            seeds = [None if value is None else int(value) for value in seed]
            if len(seeds) != self.num_envs:
                raise ValueError("seed sequence length must match num_envs")
            return seeds
        base = int(seed)
        return [base + index for index in range(self.num_envs)]

    def seed(
        self,
        seed: int | Sequence[int | None] | None = None,
    ) -> list[int | None]:
        if seed is None:
            seed = int(np.random.randint(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        seeds = self._normalize_reset_seed(seed)
        self._pending_seed = list(seeds)
        return seeds

    def set_options(self, options: dict[str, Any] | list[dict[str, Any]] | None = None) -> None:
        if options is None:
            options = {}
        self._pending_options = deepcopy(options)

    def enable_profiler(self) -> None:
        self._core.enable_profiler()

    def reset_profiler(self) -> None:
        self._core.reset_profiler()

    def disable_profiler(self) -> None:
        self._core.disable_profiler()

    def profiler_snapshot(self, top_n: int = 64) -> dict[str, Any]:
        return json.loads(self._core.profiler_snapshot(int(top_n)))

    def step_async(self, actions: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("cannot step a closed environment")
        if not isinstance(actions, np.ndarray):
            raise TypeError("actions must be a NumPy array")
        if self._step_pending:
            raise RuntimeError("an asynchronous step is already pending")
        if not np.all(self._initialized):
            raise RuntimeError("all lanes must be reset before the first step")
        np.copyto(self._actions, self._actions_to_controller_bytes(actions))
        self._step_pending = True

    def _actions_to_controller_bytes(self, actions: Any) -> np.ndarray:
        if self._action_mode == "CUSTOM_DISCRETE":
            values = np.asarray(actions, dtype=np.int64).reshape(-1)
            if values.shape != (self.num_envs,):
                raise ValueError(
                    f"actions must have shape {(self.num_envs,)}, got {values.shape}"
                )
            if values.size and (
                int(values.min()) < 0 or int(values.max()) >= len(self.action_meanings)
            ):
                raise ValueError(
                    f"actions must be in [0, {len(self.action_meanings) - 1}] "
                    f"for action_preset={self.action_preset!r}"
                )
            return self._named_action_controller_bytes[values]
        if self._action_mode == "DISCRETE":
            values = np.asarray(actions, dtype=np.int64).reshape(-1)
            if values.shape != (self.num_envs,):
                raise ValueError(f"actions must have shape {(self.num_envs,)}, got {values.shape}")
            if values.size and (int(values.min()) < 0 or int(values.max()) >= 36):
                raise ValueError("DISCRETE actions must be in [0, 35]")
            return DISCRETE_CONTROLLER_BYTES[values]
        if self._action_mode == "MULTI_DISCRETE":
            values = np.asarray(actions, dtype=np.int64)
            expected = (self.num_envs, len(self._BUTTON_COMBOS))
            if values.shape == (len(self._BUTTON_COMBOS),) and self.num_envs == 1:
                values = values.reshape(expected)
            if values.shape != expected:
                raise ValueError(f"actions must have shape {expected}, got {values.shape}")
            controller_bytes = np.zeros((self.num_envs,), dtype=np.uint8)
            for env_index, action in enumerate(values):
                public_bits = 0
                for combo_index, combo_value in enumerate(action):
                    combo = self._BUTTON_COMBOS[combo_index]
                    if int(combo_value) < 0 or int(combo_value) >= len(combo):
                        raise ValueError(
                            f"MULTI_DISCRETE action component {combo_index} must be in "
                            f"[0, {len(combo) - 1}]"
                        )
                    public_bits |= combo[int(combo_value)]
                controller_bytes[env_index] = _public_action_bits_to_controller_byte(
                    public_bits
                )
            return controller_bytes
        masks = np.asarray(actions, dtype=np.uint8)
        if masks.shape == (self.num_buttons,):
            masks = masks.reshape(1, self.num_buttons)
        if masks.shape != (self.num_envs, self.num_buttons):
            raise ValueError(
                f"actions must have shape {(self.num_envs, self.num_buttons)}, got {masks.shape}",
            )
        if self._last_action_masks is not None and np.array_equal(masks, self._last_action_masks):
            return self._last_controller_bytes
        self._last_controller_bytes[:] = self._mask_to_controller_bytes[
            self._button_mask_indices(masks)
        ]
        self._last_action_masks = masks.copy()
        return self._last_controller_bytes

    @staticmethod
    def _button_mask_indices(masks: np.ndarray) -> np.ndarray:
        return (masks.astype(np.uint16, copy=False) @ MASK_BIT_WEIGHTS).astype(np.uint16, copy=False)

    def _build_mask_to_controller_bytes(self) -> np.ndarray:
        lookup = np.empty(1 << self.num_buttons, dtype=np.uint8)
        for mask_index in range(lookup.size):
            action_bits = mask_index
            if self._action_mode == "FILTERED":
                action_bits = _filter_public_action_bits(action_bits)
            lookup[mask_index] = _public_action_bits_to_controller_byte(action_bits)
        return lookup

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        self.step_async(actions)
        return self.step_wait()

    def step_wait(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        if not self._step_pending:
            raise RuntimeError("no asynchronous step is pending")
        self._step_pending = False
        self._core.step_into(
            self._actions,
            self._obs,
            self._rewards,
            self._terminated,
            self._truncated,
            self._x_pos,
            self._coins,
            self._level_hi,
            self._level_lo,
            self._lives,
            self._score,
            self._scrolling,
            self._time,
            self._xscroll_hi,
            self._xscroll_lo,
        )
        has_terminal = bool(np.any(self._terminated) or np.any(self._truncated))
        if self._extra_info is not None and (
            self._info_mode == "all"
            or (self._info_mode == "terminal" and has_terminal)
        ):
            self._core.extra_info_into(self._extra_info)
        obs, rewards, terminated, truncated = (
            self._return_obs(),
            self._return_rewards(),
            self._terminated,
            self._truncated,
        )
        infos = self._step_infos(has_terminal)
        return obs, rewards, terminated, truncated, infos

    def step_gymnasium(
        self,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        return self.step(actions)

    def _write_info_arrays(self) -> None:
        self._core.info_into(
            self._x_pos,
            self._coins,
            self._level_hi,
            self._level_lo,
            self._lives,
            self._score,
            self._scrolling,
            self._time,
            self._xscroll_hi,
            self._xscroll_lo,
        )

    def _write_extra_info_arrays(self) -> None:
        if self._extra_info is not None:
            self._core.extra_info_into(self._extra_info)

    def _write_active_state_indices(self) -> None:
        self._active_state_indices[:] = np.asarray(
            self._core.active_state_indices(), dtype=np.int32
        )

    def _return_obs(self) -> np.ndarray:
        public = self._public_obs_view()
        if self.obs_copy == "copy":
            return public.copy()
        if self.obs_copy == "safe_view":
            self._safe_public_obs_index = 1 - self._safe_public_obs_index
            out = self._safe_public_obs[self._safe_public_obs_index]
            np.copyto(out, public)
            return out
        return public

    def _public_obs_view(self) -> np.ndarray:
        chw = self._obs
        if self.obs_layout == "chw":
            return chw
        return np.transpose(chw, (0, 2, 3, 1))

    def _public_single_obs(self, obs: np.ndarray) -> np.ndarray:
        batch = obs.reshape((1, *obs.shape))
        original = self._obs
        try:
            self._obs = batch
            return self._public_obs_view()[0].copy()
        finally:
            self._obs = original

    def _return_rewards(self) -> np.ndarray:
        if not self.reward_clip:
            return self._rewards
        np.clip(self._rewards, self.reward_clip_low, self.reward_clip_high, out=self._reward_return)
        return self._reward_return

    def _step_infos(self, has_terminal: bool) -> dict[str, Any]:
        if self._info_mode == "none":
            return {}
        if self._info_mode == "terminal" and not has_terminal:
            return {}
        if has_terminal:
            return self._vector_infos([self._info_dict(index) for index in range(self.num_envs)])
        return self._base_vector_infos()

    def _info_dict(self, index: int) -> dict[str, Any]:
        terminal = bool(self._terminated[index]) or bool(self._truncated[index])
        if self._info_mode == "none":
            return {}
        if self._info_mode == "terminal" and not terminal:
            return {}

        info = self._game_info_dict(index)
        if terminal:
            if bool(self._terminated[index]):
                info["terminated"] = True
            if bool(self._truncated[index]):
                info["truncated"] = True
        return info

    def _vector_infos(self, lane_infos: Sequence[dict[str, Any]]) -> dict[str, Any]:
        infos: dict[str, Any] = {}
        for index, lane_info in enumerate(lane_infos):
            infos = self._add_info(infos, lane_info, index)
        return infos

    def _base_vector_infos(self) -> dict[str, Any]:
        infos: dict[str, Any] = {}
        for key, attr_name in _BASE_INFO_ARRAYS:
            if self._info_keys is not None and key not in self._info_keys:
                continue
            infos[key] = getattr(self, attr_name).astype(np.int_, copy=True)
            infos[f"_{key}"] = self._info_all_lanes_mask.copy()
        if self._extra_info is not None:
            for descriptor in self._selected_extra_descriptors:
                key = descriptor["name"]
                start, end = self._extra_info_offsets[key]
                values = self._extra_info[:, start:end]
                if descriptor["width"] == 1:
                    values = values[:, 0]
                infos[key] = values.astype(descriptor["dtype"], copy=True)
                infos[f"_{key}"] = self._info_all_lanes_mask.copy()
        return infos

    def _game_info_dict(self, index: int) -> dict[str, Any]:
        info = self._base_info_dict(index)
        if self._info_keys is not None:
            info = {key: info[key] for key in self._info_keys if key in info}
        if self._extra_info is None:
            return info
        for descriptor in self._selected_extra_descriptors:
            key = descriptor["name"]
            start, end = self._extra_info_offsets[key]
            values = self._extra_info[index, start:end]
            if descriptor["width"] == 1:
                info[key] = (
                    bool(values[0])
                    if descriptor["dtype"] == np.dtype(np.bool_)
                    else descriptor["dtype"].type(values[0])
                )
            else:
                info[key] = values.astype(descriptor["dtype"], copy=True)
        return info

    def _base_info_dict(self, index: int) -> dict[str, Any]:
        return {
            "x_pos": int(self._x_pos[index]),
            "coins": int(self._coins[index]),
            "levelHi": int(self._level_hi[index]),
            "levelLo": int(self._level_lo[index]),
            "lives": int(self._lives[index]),
            "score": int(self._score[index]),
            "scrolling": int(self._scrolling[index]),
            "time": int(self._time[index]),
            "xscrollHi": int(self._xscroll_hi[index]),
            "xscrollLo": int(self._xscroll_lo[index]),
        }

    def _reset_info_dict(self, index: int) -> dict[str, Any]:
        return {"state_index": int(self._active_state_indices[index])}

    @property
    def x_pos(self) -> np.ndarray:
        return self._x_pos

    @property
    def coins(self) -> np.ndarray:
        return self._coins

    @property
    def level_hi(self) -> np.ndarray:
        return self._level_hi

    @property
    def level_lo(self) -> np.ndarray:
        return self._level_lo

    @property
    def lives(self) -> np.ndarray:
        return self._lives

    @property
    def score(self) -> np.ndarray:
        return self._score

    @property
    def scrolling(self) -> np.ndarray:
        return self._scrolling

    @property
    def time(self) -> np.ndarray:
        return self._time

    @property
    def xscroll_hi(self) -> np.ndarray:
        return self._xscroll_hi

    @property
    def xscroll_lo(self) -> np.ndarray:
        return self._xscroll_lo

    @property
    def state_catalog(self) -> tuple[str, ...]:
        return self._state_catalog

    def active_state_indices(self) -> np.ndarray:
        view = self._active_state_indices.view()
        view.setflags(write=False)
        return view

    def ram(self) -> np.ndarray:
        """Return an immutable owned snapshot of each lane's 2 KiB CPU RAM."""
        if self.closed:
            raise RuntimeError("cannot read RAM from a closed environment")
        output = np.empty(self._core.ram_shape(), dtype=np.uint8)
        self._core.ram_into(output)
        output.setflags(write=False)
        return output

    def capture_snapshots(self, mask: np.ndarray) -> tuple[Any | None, ...]:
        if self.closed:
            raise RuntimeError("cannot capture snapshots from a closed environment")
        if self._step_pending:
            raise RuntimeError(
                "cannot capture snapshots while an asynchronous step is pending"
            )
        if not isinstance(mask, np.ndarray):
            raise TypeError("mask must be a NumPy array")
        if mask.shape != (self.num_envs,):
            raise ValueError(f"mask must have shape {(self.num_envs,)}")
        if mask.dtype != np.bool_:
            raise TypeError("mask must have dtype np.bool_")
        if not np.any(mask):
            raise ValueError("mask must select at least one lane")
        if not np.all(self._initialized[mask]):
            raise RuntimeError("cannot capture a lane before its initial reset")
        return tuple(self._core.capture_snapshots(self._obs, mask))

    def encode_snapshots(
        self,
        snapshots: Sequence[Any | None],
    ) -> tuple[bytes | None, ...]:
        if self.closed:
            raise RuntimeError("cannot encode snapshots from a closed environment")
        if isinstance(snapshots, (str, bytes, bytearray, memoryview)) or not isinstance(
            snapshots, Sequence
        ):
            raise TypeError("snapshots must be a lane-aligned sequence")
        if len(snapshots) != self.num_envs:
            raise ValueError(f"snapshots must have length {self.num_envs}")
        payloads: list[bytes | None] = []
        for lane, snapshot in enumerate(snapshots):
            if snapshot is None:
                payloads.append(None)
                continue
            try:
                payload = snapshot.to_bytes()
            except (AttributeError, TypeError):
                raise TypeError(
                    f"snapshots[{lane}] is not a Mario live snapshot handle"
                ) from None
            payloads.append(bytes(payload))
        return tuple(payloads)

    def decode_snapshots(
        self,
        payloads: Sequence[bytes | bytearray | memoryview | None],
    ) -> tuple[Any | None, ...]:
        if self.closed:
            raise RuntimeError("cannot decode snapshots into a closed environment")
        if self._step_pending:
            raise RuntimeError(
                "cannot decode snapshots while an asynchronous step is pending"
            )
        if isinstance(payloads, (str, bytes, bytearray, memoryview)) or not isinstance(
            payloads, Sequence
        ):
            raise TypeError("payloads must be a lane-aligned sequence")
        if len(payloads) != self.num_envs:
            raise ValueError(f"payloads must have length {self.num_envs}")
        normalized: list[bytes | None] = []
        for lane, payload in enumerate(payloads):
            if payload is None:
                normalized.append(None)
            elif isinstance(payload, (bytes, bytearray, memoryview)):
                normalized.append(bytes(payload))
            else:
                raise TypeError(f"payloads[{lane}] must be bytes-like or None")
        return tuple(self._core.decode_snapshots(normalized))

    def close(self) -> None:
        self.closed = True
        self._step_pending = False

    def get_images(self) -> Sequence[np.ndarray | None]:
        if self.render_mode != "rgb_array":
            return [None for _ in range(self.num_envs)]
        if self._rgb_frames is None:
            self._rgb_frames = np.empty(self._core.rgb_frame_shape(), dtype=np.uint8)
        self._core.rgb_frames_into(self._rgb_frames)
        return [self._rgb_frames[index].copy() for index in range(self.num_envs)]

    def render_lane(self, lane: int) -> np.ndarray | None:
        if self.closed:
            raise RuntimeError("cannot render a closed environment")
        if isinstance(lane, (bool, np.bool_)):
            raise TypeError("lane must be an integer")
        try:
            lane_index = int(lane)
        except (TypeError, ValueError):
            raise TypeError("lane must be an integer") from None
        if lane_index != lane:
            raise TypeError("lane must be an integer")
        if not 0 <= lane_index < self.num_envs:
            raise IndexError(f"lane must be in [0, {self.num_envs - 1}]")
        return self.get_images()[lane_index]

    def render(self) -> np.ndarray | None:
        return self.render_lane(0)

def _normalize_state_value(state: Any) -> Any:
    name = getattr(state, "name", None)
    if name == "DEFAULT":
        return "Level1-1"
    if name == "NONE":
        return None
    return state


def _resolve_rom_path(game: str, rom_path: str | Path | None) -> str | Path:
    return resolve_required_rom_path(rom_path, game)
