from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from gymnasium.vector import SyncVectorEnv

import env_supermariobrosnes_turbo_emu as smb_turbo
from env_supermariobrosnes_turbo_emu import (
    Actions,
    EnvSuperMarioBrosNesTurboEmu,
    EnvSuperMarioBrosNesTurboEmuVecEnv,
    NES_BUTTONS,
)
from rom_helpers import require_rom


def make_single(**kwargs: object) -> gym.Env:
    return gym.make(
        smb_turbo.GYMNASIUM_ENV_ID,
        rom_path=require_rom(),
        **kwargs,
    )


def right_action() -> np.ndarray:
    action = np.zeros(len(NES_BUTTONS), dtype=np.int8)
    action[NES_BUTTONS.index("RIGHT")] = 1
    return action


def test_gym_make_returns_single_env_without_game_argument() -> None:
    env = make_single()
    try:
        assert isinstance(env.unwrapped, EnvSuperMarioBrosNesTurboEmu)
        assert env.observation_space == env.unwrapped.vector_env.single_observation_space
        assert env.action_space == env.unwrapped.vector_env.single_action_space
        observation, info = env.reset(seed=3)
        assert env.observation_space.contains(observation)
        assert info["state_index"] == 0
        observation, reward, terminated, truncated, info = env.step(right_action())
        assert env.observation_space.contains(observation)
        assert isinstance(reward, float)
        assert terminated is False and truncated is False
        assert isinstance(info["x_pos"], int)
    finally:
        env.close()


@pytest.mark.parametrize("render_mode", [None, "rgb_array"])
def test_single_env_passes_gymnasium_env_checker(render_mode: str | None) -> None:
    env = make_single(render_mode=render_mode)
    try:
        check_env(env.unwrapped)
    finally:
        env.close()


def test_single_env_matches_vector_lane_zero() -> None:
    options = dict(
        state="Level1-1",
        rom_path=require_rom(),
        use_restricted_actions=Actions.DISCRETE,
        frame_stack=2,
    )
    single = EnvSuperMarioBrosNesTurboEmu(**options)
    vector = EnvSuperMarioBrosNesTurboEmuVecEnv(
        "SuperMarioBros-Nes-v0", num_envs=1, obs_copy="copy", **options
    )
    try:
        single_obs, _ = single.reset(seed=11)
        vector_obs, _ = vector.reset(seed=11)
        np.testing.assert_array_equal(single_obs, vector_obs[0])
        rng = np.random.default_rng(0)
        for action in rng.integers(0, 36, size=64):
            single_obs, reward, terminated, truncated, info = single.step(int(action))
            vector_obs, rewards, vec_terminated, vec_truncated, infos = vector.step(
                np.asarray([action])
            )
            np.testing.assert_array_equal(single_obs, vector_obs[0])
            assert reward == float(rewards[0])
            assert terminated == bool(vec_terminated[0])
            assert truncated == bool(vec_truncated[0])
            assert info["x_pos"] == int(infos["x_pos"][0])
            np.testing.assert_array_equal(single.ram(), vector.ram()[0])
    finally:
        single.close()
        vector.close()


def test_single_env_observations_are_owned_by_default() -> None:
    env = make_single()
    try:
        first, _ = env.reset(seed=0)
        kept = first.copy()
        for _ in range(8):
            env.step(right_action())
        np.testing.assert_array_equal(first, kept)
    finally:
        env.close()


def test_single_env_reset_options_select_state_and_restore_snapshot() -> None:
    env = make_single(state_catalog=("Level1-1", "Level1-2"))
    try:
        _, info = env.reset(seed=0, options={"state_index": 1})
        assert info["state_index"] == 1
        for _ in range(4):
            env.step(right_action())
        snapshot = env.unwrapped.capture_snapshot()
        expected = [env.step(right_action())[0] for _ in range(4)]
        restored, info = env.reset(options={"snapshot": snapshot})
        assert info["start_source"] == 1
        replayed = [env.step(right_action())[0] for _ in range(4)]
        for left, right in zip(expected, replayed):
            np.testing.assert_array_equal(left, right)

        with pytest.raises(ValueError, match="unsupported reset option"):
            env.reset(options={"reset_mask": np.ones(1, dtype=np.bool_)})
        with pytest.raises(ValueError, match="cannot be combined"):
            env.reset(options={"state_index": 0, "snapshot": snapshot})
    finally:
        env.close()


def test_single_env_rejects_vector_only_options() -> None:
    with pytest.raises(TypeError, match="num_envs"):
        EnvSuperMarioBrosNesTurboEmu(rom_path=require_rom(), num_envs=2)


def test_render_returns_rgb_frame_only_when_requested() -> None:
    env = make_single(render_mode="rgb_array")
    try:
        env.reset(seed=0)
        frame = env.render()
        assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3
    finally:
        env.close()
    env = make_single()
    try:
        env.reset(seed=0)
        assert env.render() is None
    finally:
        env.close()


def test_sync_vectorization_wraps_single_envs() -> None:
    env = gym.make_vec(
        smb_turbo.GYMNASIUM_ENV_ID,
        num_envs=2,
        vectorization_mode="sync",
        rom_path=require_rom(),
    )
    try:
        assert isinstance(env, SyncVectorEnv)
        observations, _ = env.reset(seed=0)
        assert observations.shape[0] == 2
    finally:
        env.close()
