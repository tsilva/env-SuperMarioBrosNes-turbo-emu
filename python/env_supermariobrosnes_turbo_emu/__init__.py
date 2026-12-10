from importlib.metadata import PackageNotFoundError, version
from typing import Any
import warnings

import gymnasium as gym

from .action_tables import ActionTable

from .env import (
    ACTION_TABLES,
    ACTION_SETS,
    ACTION_MEANINGS,
    ACTION_BUTTONS,
    AVAILABLE_INFO_KEYS,
    BUTTON_TO_INDEX,
    CORE_ACTION_MEANINGS,
    DEFAULT_STABLE_RETRO_GAME,
    EXTRA_INFO_KEYS,
    INFO_KEYS,
    NES_BUTTONS,
    Actions,
    AreaType,
    Direction,
    GameMode,
    Integrations,
    Observations,
    PlayerMotion,
    PlayerPower,
    PlayerTask,
    State,
    EnvSuperMarioBrosNesTurboEmuVecEnv,
    action_batch,
    action_mask,
    list_available_states,
    resolve_required_rom_path,
)
from .roms import RETRO_DATA_PATH_ENV_VAR, default_rom_path
from .single_env import EnvSuperMarioBrosNesTurboEmu

GYMNASIUM_ENV_ID = "SuperMarioBrosTurbo-v0"
LEGACY_GYMNASIUM_ENV_ID = "EnvSuperMarioBrosNesTurboEmu-v0"
_GYMNASIUM_ENTRY_POINT = "env_supermariobrosnes_turbo_emu:EnvSuperMarioBrosNesTurboEmu"
_GYMNASIUM_VECTOR_ENTRY_POINT = "env_supermariobrosnes_turbo_emu:_make_gymnasium_vec_env"
_LEGACY_GYMNASIUM_ENTRY_POINT = "env_supermariobrosnes_turbo_emu:_LegacyEnvSuperMarioBrosNesTurboEmu"
_LEGACY_GYMNASIUM_VECTOR_ENTRY_POINT = (
    "env_supermariobrosnes_turbo_emu:_make_legacy_gymnasium_vec_env"
)
_GYMNASIUM_REGISTRATIONS = (
    (GYMNASIUM_ENV_ID, _GYMNASIUM_ENTRY_POINT, _GYMNASIUM_VECTOR_ENTRY_POINT),
    (
        LEGACY_GYMNASIUM_ENV_ID,
        _LEGACY_GYMNASIUM_ENTRY_POINT,
        _LEGACY_GYMNASIUM_VECTOR_ENTRY_POINT,
    ),
)

try:
    __version__ = version("env-supermariobrosnes-turbo-emu")
except PackageNotFoundError:  # Source tree imported without an installed distribution.
    __version__ = "0+unknown"


def _make_gymnasium_vec_env(
    *, game: str = DEFAULT_STABLE_RETRO_GAME, num_envs: int = 1, **kwargs: Any
) -> EnvSuperMarioBrosNesTurboEmuVecEnv:
    return EnvSuperMarioBrosNesTurboEmuVecEnv(
        game=game,
        num_envs=num_envs,
        **kwargs,
    )


def _warn_legacy_gymnasium_env_id() -> None:
    warnings.warn(
        f"Gymnasium environment ID {LEGACY_GYMNASIUM_ENV_ID!r} is deprecated and will "
        f"be removed in a future release; use {GYMNASIUM_ENV_ID!r}",
        DeprecationWarning,
        stacklevel=4,
    )


class _LegacyEnvSuperMarioBrosNesTurboEmu(EnvSuperMarioBrosNesTurboEmu):
    """Single environment behind the deprecated Gymnasium ID."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _warn_legacy_gymnasium_env_id()
        super().__init__(*args, **kwargs)


def _make_legacy_gymnasium_vec_env(**kwargs: Any) -> EnvSuperMarioBrosNesTurboEmuVecEnv:
    _warn_legacy_gymnasium_env_id()
    return _make_gymnasium_vec_env(**kwargs)


def _register_gymnasium_env() -> None:
    for env_id, entry_point, vector_entry_point in _GYMNASIUM_REGISTRATIONS:
        existing = gym.registry.get(env_id)
        if existing is None:
            gym.register(
                id=env_id,
                entry_point=entry_point,
                vector_entry_point=vector_entry_point,
            )
            continue
        if (
            existing.entry_point == entry_point
            and existing.vector_entry_point == vector_entry_point
            and existing.kwargs == {}
            and existing.max_episode_steps is None
            and existing.additional_wrappers == ()
        ):
            continue
        raise gym.error.Error(
            f"Gymnasium environment ID {env_id!r} is already registered "
            "with a conflicting specification"
        )


_register_gymnasium_env()

__all__ = [
    "__version__",
    "ACTION_TABLES",
    "ACTION_SETS",
    "ACTION_MEANINGS",
    "ACTION_BUTTONS",
    "AVAILABLE_INFO_KEYS",
    "BUTTON_TO_INDEX",
    "CORE_ACTION_MEANINGS",
    "EXTRA_INFO_KEYS",
    "INFO_KEYS",
    "GYMNASIUM_ENV_ID",
    "LEGACY_GYMNASIUM_ENV_ID",
    "NES_BUTTONS",
    "Actions",
    "AreaType",
    "ActionTable",
    "Direction",
    "GameMode",
    "Integrations",
    "Observations",
    "PlayerMotion",
    "PlayerPower",
    "PlayerTask",
    "RETRO_DATA_PATH_ENV_VAR",
    "State",
    "EnvSuperMarioBrosNesTurboEmu",
    "EnvSuperMarioBrosNesTurboEmuVecEnv",
    "action_batch",
    "action_mask",
    "default_rom_path",
    "list_available_states",
    "resolve_required_rom_path",
]
