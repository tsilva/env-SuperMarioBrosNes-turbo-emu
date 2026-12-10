"""Single-environment Gymnasium adapter over the native vector environment."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np

from .env import DEFAULT_STABLE_RETRO_GAME, EnvSuperMarioBrosNesTurboEmuVecEnv

NES_FPS = 60

_VECTOR_ONLY_OPTIONS = frozenset({"num_envs", "num_threads"})


class EnvSuperMarioBrosNesTurboEmu(gym.Env):
    """Gymnasium ``Env`` for one Super Mario Bros NES game.

    It runs one lane of :class:`EnvSuperMarioBrosNesTurboEmuVecEnv` and accepts
    the same environment options except the vector-only ``num_envs`` and
    ``num_threads``. Observations are owned copies by default
    (``obs_copy="copy"``), so stored observations stay valid after later steps.

    ``reset(options=...)`` accepts ``state_index`` (an index into
    ``state_catalog``) and ``snapshot`` (a value from :meth:`capture_snapshot`).
    Stepping after ``terminated`` or ``truncated`` is an error until ``reset``.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": NES_FPS}

    def __init__(
        self,
        game: str = DEFAULT_STABLE_RETRO_GAME,
        render_mode: Literal["rgb_array"] | None = None,
        **kwargs: Any,
    ) -> None:
        unsupported = sorted(_VECTOR_ONLY_OPTIONS & kwargs.keys())
        if unsupported:
            raise TypeError(
                f"{', '.join(unsupported)} only applies to the vector environment; "
                "use gym.make_vec or EnvSuperMarioBrosNesTurboEmuVecEnv"
            )
        kwargs.setdefault("obs_copy", "copy")
        self._vec = EnvSuperMarioBrosNesTurboEmuVecEnv(
            game,
            render_mode=render_mode,
            num_envs=1,
            **kwargs,
        )
        self.render_mode = render_mode
        self.observation_space = self._vec.single_observation_space
        self.action_space = self._vec.single_action_space

    @property
    def vector_env(self) -> EnvSuperMarioBrosNesTurboEmuVecEnv:
        """The underlying one-lane vector environment."""
        return self._vec

    @property
    def state_catalog(self) -> tuple[str, ...]:
        return self._vec.state_catalog

    @property
    def action_meanings(self) -> Any:
        return self._vec.action_meanings

    def ram(self) -> np.ndarray:
        """Return an owned copy of the 2 KiB CPU RAM."""
        return self._vec.ram()[0].copy()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        reset_options = {} if options is None else dict(options)
        vec_options: dict[str, Any] = {}
        state_index = reset_options.pop("state_index", None)
        snapshot = reset_options.pop("snapshot", None)
        if reset_options:
            names = ", ".join(sorted(reset_options))
            raise ValueError(f"unsupported reset option(s): {names}")
        if snapshot is not None:
            if state_index is not None:
                raise ValueError("state_index and snapshot cannot be combined")
            if seed is not None:
                raise ValueError("snapshot resets cannot also specify a seed")
            vec_options["snapshots"] = [snapshot]
            vec_options["state_indices"] = np.full(1, -1, dtype=np.int32)
        elif state_index is not None:
            vec_options["state_indices"] = np.full(1, int(state_index), dtype=np.int32)
        obs, infos = self._vec.reset(seed=seed, options=vec_options or None)
        return obs[0], _unbatch_infos(infos)

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        actions = np.asarray(action)[np.newaxis, ...]
        obs, rewards, terminated, truncated, infos = self._vec.step(actions)
        return (
            obs[0],
            float(rewards[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            _unbatch_infos(infos),
        )

    def capture_snapshot(self) -> Any:
        """Capture the live emulator state for ``reset(options={"snapshot": ...})``."""
        return self._vec.capture_snapshots(np.ones(1, dtype=np.bool_))[0]

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        return self._vec.render_lane(0)

    def close(self) -> None:
        self._vec.close()


def _unbatch_infos(infos: dict[str, Any]) -> dict[str, Any]:
    """Convert Gymnasium vector infos for one lane into a single-env info dict."""
    single: dict[str, Any] = {}
    for key, value in infos.items():
        if key.startswith("_"):
            continue
        mask = infos.get(f"_{key}")
        if mask is not None and not bool(np.asarray(mask)[0]):
            continue
        if isinstance(value, dict):
            single[key] = _unbatch_infos(value)
            continue
        element = value[0]
        if isinstance(element, np.ndarray):
            element = element.copy()
        elif isinstance(element, np.generic):
            element = element.item()
        single[key] = element
    return single
