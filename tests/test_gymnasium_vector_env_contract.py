from __future__ import annotations

import gzip
import inspect
import os
from pathlib import Path
import pickle
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest
import env_supermariobrosnes_turbo_emu as smb_turbo
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from gymnasium.vector import AutoresetMode, VectorEnv

from rom_helpers import require_rom
from env_supermariobrosnes_turbo_emu import (
    Actions,
    Integrations,
    NES_BUTTONS,
    EnvSuperMarioBrosNesTurboEmuVecEnv,
    list_available_states,
)

CANONICAL_LEVEL_STATES = tuple(
    f"Level{world}-{level}"
    for world in range(1, 9)
    for level in range(1, 5)
)


def make_env(**kwargs: object) -> EnvSuperMarioBrosNesTurboEmuVecEnv:
    state_kwargs = (
        {}
        if "state_catalog" in kwargs and "state" not in kwargs
        else {"state": kwargs.pop("state", "Level1-1")}
    )
    return EnvSuperMarioBrosNesTurboEmuVecEnv(
        "SuperMarioBros-Nes-v0",
        **state_kwargs,
        rom_path=require_rom(),
        num_envs=kwargs.pop("num_envs", 2),
        use_restricted_actions=Actions.ALL,
        frame_skip=kwargs.pop("frame_skip", 4),
        frame_stack=kwargs.pop("frame_stack", 1),
        obs_grayscale=kwargs.pop("obs_grayscale", True),
        obs_crop=(32, 0, 0, 0),
        obs_resize=(84, 84),
        obs_resize_algorithm="area",
        obs_layout=kwargs.pop("obs_layout", "chw"),
        **kwargs,
    )


def noop(num_envs: int) -> np.ndarray:
    return np.zeros((num_envs, len(NES_BUTTONS)), dtype=np.uint8)


def test_generic_gymnasium_registration_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert smb_turbo.GYMNASIUM_ENV_ID == "SuperMarioBrosTurbo-v0"
    spec = gym.spec(smb_turbo.GYMNASIUM_ENV_ID)
    assert spec.entry_point == (
        "env_supermariobrosnes_turbo_emu:EnvSuperMarioBrosNesTurboEmu"
    )
    assert spec.vector_entry_point == (
        "env_supermariobrosnes_turbo_emu:_make_gymnasium_vec_env"
    )
    assert spec.kwargs == {}
    legacy = gym.spec(smb_turbo.LEGACY_GYMNASIUM_ENV_ID)
    assert legacy.id == "EnvSuperMarioBrosNesTurboEmu-v0"
    assert legacy.entry_point == (
        "env_supermariobrosnes_turbo_emu:_LegacyEnvSuperMarioBrosNesTurboEmu"
    )
    assert legacy.vector_entry_point == (
        "env_supermariobrosnes_turbo_emu:_make_legacy_gymnasium_vec_env"
    )
    smb_turbo._register_gymnasium_env()

    with pytest.raises(ValueError, match="only supports 'SuperMarioBros-Nes-v0'"):
        gym.make_vec(smb_turbo.GYMNASIUM_ENV_ID, game="Other-Nes-v0", num_envs=1)

    for env_id in (smb_turbo.GYMNASIUM_ENV_ID, smb_turbo.LEGACY_GYMNASIUM_ENV_ID):
        conflicting = EnvSpec(
            id=env_id,
            entry_point="env_supermariobrosnes_turbo_emu:EnvSuperMarioBrosNesTurboEmu",
            vector_entry_point="tests:conflicting_factory",
        )
        with monkeypatch.context() as patch:
            patch.setitem(gym.registry, env_id, conflicting)
            with pytest.raises(gym.error.Error, match="conflicting specification"):
                smb_turbo._register_gymnasium_env()


def test_module_qualified_gymnasium_id_registers_in_a_clean_process() -> None:
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root / "python"), env.get("PYTHONPATH")))
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            'exec("""import gymnasium as gym\n'
            "assert 'SuperMarioBrosTurbo-v0' not in gym.registry\n"
            "try:\n"
            "    gym.make_vec(\n"
            "        'env_supermariobrosnes_turbo_emu:SuperMarioBrosTurbo-v0',\n"
            "        game='Other-Nes-v0',\n"
            "        num_envs=1,\n"
            "    )\n"
            "except ValueError as exc:\n"
            "    assert 'SuperMarioBros-Nes-v0' in str(exc)\n"
            "else:\n"
            "    raise AssertionError('unsupported game was accepted')\n"
            "spec = gym.spec('SuperMarioBrosTurbo-v0')\n"
            "assert spec.vector_entry_point == "
            "'env_supermariobrosnes_turbo_emu:_make_gymnasium_vec_env'\n"
            "assert 'EnvSuperMarioBrosNesTurboEmu-v0' in gym.registry\n\"\"\")",
        ],
        check=True,
        cwd=root,
        env=env,
    )


def test_legacy_gymnasium_id_warns_and_builds_the_same_environments() -> None:
    with pytest.warns(DeprecationWarning, match="SuperMarioBrosTurbo-v0"):
        single = gym.make(smb_turbo.LEGACY_GYMNASIUM_ENV_ID, rom_path=require_rom())
    single.close()
    assert isinstance(single.unwrapped, smb_turbo.EnvSuperMarioBrosNesTurboEmu)
    with pytest.warns(DeprecationWarning, match="SuperMarioBrosTurbo-v0"):
        vector = gym.make_vec(
            smb_turbo.LEGACY_GYMNASIUM_ENV_ID,
            game="SuperMarioBros-Nes-v0",
            rom_path=require_rom(),
            num_envs=2,
        )
    vector.close()
    assert isinstance(vector, EnvSuperMarioBrosNesTurboEmuVecEnv)


def test_generic_gymnasium_factory_runs_native_vector_env() -> None:
    env = gym.make_vec(
        "env_supermariobrosnes_turbo_emu:SuperMarioBrosTurbo-v0",
        state="Level1-1",
        rom_path=require_rom(),
        num_envs=2,
        num_threads=1,
        use_restricted_actions=Actions.ALL,
        frame_skip=1,
        frame_stack=1,
    )
    try:
        assert isinstance(env, EnvSuperMarioBrosNesTurboEmuVecEnv)
        observations, _infos = env.reset(seed=7)
        assert env.observation_space.contains(observations)
        transition = env.step(noop(2))
        assert env.observation_space.contains(transition[0])
    finally:
        env.close()


def test_public_surface_is_manual_reset_only() -> None:
    signature = inspect.signature(EnvSuperMarioBrosNesTurboEmuVecEnv)
    assert tuple(signature.parameters) == (
        "game", "state", "scenario", "info", "use_restricted_actions",
        "record", "players", "inttype", "obs_type", "render_mode",
        "num_envs", "num_threads", "rom_path", "transport", "obs_copy",
        "obs_resize", "obs_crop", "obs_crop_mode", "obs_crop_fill",
        "obs_grayscale", "obs_resize_algorithm", "obs_layout", "frame_skip",
        "frame_stack", "maxpool_last_two", "noop_reset_max", "noop_reset_include_zero", "use_fire_reset",
        "sticky_action_prob", "reward_clip", "info_filter",
        "info_frame_stack_keys", "state_catalog",
    )
    assert tuple(parameter.default for parameter in signature.parameters.values()) == (
        inspect.Parameter.empty, None, None, None, "default", False, 1, "stable",
        "image", None, 1, None, None, "default", "safe_view", (84, 84), None,
        "remove", 0, True, "area", "chw", 4, 4, False, 0, False, False, 0.0,
        False, "all", None, None,
    )
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for parameter in tuple(signature.parameters.values())[10:]
    )
    for name in (
        "done_on",
        "autoreset_mode",
        "done_on_info",
        "state_dir",
        "terminate_on_flag",
    ):
        assert name not in signature.parameters
    assert signature.parameters["render_mode"].default is None
    for name in (
        "set_state_policy",
        "set_state_sampling_weights",
        "state_sampling_weights",
        "initial_state_names",
        "active_states",
    ):
        assert not hasattr(EnvSuperMarioBrosNesTurboEmuVecEnv, name)
    assert EnvSuperMarioBrosNesTurboEmuVecEnv.metadata["autoreset_mode"] is AutoresetMode.DISABLED
    assert EnvSuperMarioBrosNesTurboEmuVecEnv.metadata["turbo_api_version"] == 2
    assert EnvSuperMarioBrosNesTurboEmuVecEnv.metadata["transition_transport"] == "numpy"
    assert not hasattr(EnvSuperMarioBrosNesTurboEmuVecEnv, "step_wait_gymnasium")
    with pytest.raises(TypeError, match="done_on"):
        EnvSuperMarioBrosNesTurboEmuVecEnv("SuperMarioBros-Nes-v0", done_on=[])
    with pytest.raises(TypeError, match="autoreset_mode"):
        EnvSuperMarioBrosNesTurboEmuVecEnv("SuperMarioBros-Nes-v0", autoreset_mode="Disabled")
    with pytest.raises(TypeError, match="state_dir"):
        EnvSuperMarioBrosNesTurboEmuVecEnv(
            "SuperMarioBros-Nes-v0",
            state_dir="/tmp/states",
        )
    with pytest.raises(ValueError, match="use_fire_reset"):
        EnvSuperMarioBrosNesTurboEmuVecEnv(
            "SuperMarioBros-Nes-v0",
            rom_path="/definitely/missing/SuperMarioBros-Nes-v0.nes",
            use_fire_reset=True,
        )


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("scenario", "/tmp/custom.json", "scenario"),
        ("info", "/tmp/custom.json", "info"),
        ("inttype", object(), "inttype"),
        ("render_mode", "human", "render_mode"),
    ],
)
def test_ignored_compatibility_values_fail_before_rom_loading(
    option: str,
    value: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        EnvSuperMarioBrosNesTurboEmuVecEnv(
            "SuperMarioBros-Nes-v0",
            rom_path="/definitely/missing/SuperMarioBros-Nes-v0.nes",
            **{option: value},
        )


@pytest.mark.parametrize("inttype", ["stable", "STABLE", 1, Integrations.STABLE])
def test_stable_integration_forms_reach_rom_loading(inttype: object) -> None:
    with pytest.raises(RuntimeError, match="failed to read ROM"):
        EnvSuperMarioBrosNesTurboEmuVecEnv(
            "SuperMarioBros-Nes-v0",
            rom_path="/definitely/missing/SuperMarioBros-Nes-v0.nes",
            inttype=inttype,
        )


@pytest.mark.parametrize("num_threads", [0, -1])
def test_num_threads_must_be_positive_before_rom_loading(num_threads: int) -> None:
    with pytest.raises(ValueError, match="num_threads must be > 0"):
        EnvSuperMarioBrosNesTurboEmuVecEnv(
            "SuperMarioBros-Nes-v0",
            rom_path="/definitely/missing/SuperMarioBros-Nes-v0.nes",
            num_threads=num_threads,
        )


def test_num_threads_reports_effective_native_limit() -> None:
    automatic = make_env(num_envs=4)
    sequential = make_env(num_envs=4, num_threads=1)
    capped = make_env(num_envs=2, num_threads=10_000)
    single_lane = make_env(num_envs=1, num_threads=10_000)
    try:
        assert 1 <= automatic.num_threads <= automatic.num_envs
        assert sequential.num_threads == 1
        assert 1 <= capped.num_threads <= capped.num_envs
        assert single_lane.num_threads == 1
        assert automatic._core.num_threads == automatic.num_threads
        assert sequential._core.num_threads == sequential.num_threads
        assert capped._core.num_threads == capped.num_threads
    finally:
        automatic.close()
        sequential.close()
        capped.close()
        single_lane.close()


def test_automatic_num_threads_honors_rayon_environment_in_fresh_process() -> None:
    child_env = os.environ.copy()
    child_env["RAYON_NUM_THREADS"] = "2"
    child_env["SMB_TEST_ROM"] = str(require_rom())
    script = """
import os
from env_supermariobrosnes_turbo_emu import EnvSuperMarioBrosNesTurboEmuVecEnv

env = EnvSuperMarioBrosNesTurboEmuVecEnv(
    "SuperMarioBros-Nes-v0",
    state="Level1-1",
    rom_path=os.environ["SMB_TEST_ROM"],
    num_envs=4,
    frame_skip=1,
    frame_stack=1,
    obs_grayscale=True,
    obs_resize=(1, 1),
)
try:
    print(env.num_threads)
finally:
    env.close()
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=child_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "2"


def test_explicit_thread_counts_preserve_deterministic_lane_contract() -> None:
    states = ["Level1-1", "Level1-2", "Level1-3", "Level1-4"]
    sequential = make_env(state_catalog=states, num_envs=4, num_threads=1, frame_skip=1)
    parallel = make_env(state_catalog=states, num_envs=4, num_threads=4, frame_skip=1)

    def assert_result_equal(actual: tuple[object, ...], expected: tuple[object, ...]) -> None:
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected):
            if isinstance(actual_value, dict):
                assert isinstance(expected_value, dict)
                assert actual_value.keys() == expected_value.keys()
                for key in actual_value:
                    np.testing.assert_array_equal(actual_value[key], expected_value[key])
            else:
                np.testing.assert_array_equal(actual_value, expected_value)

    try:
        assert_result_equal(sequential.reset(seed=73), parallel.reset(seed=73))
        actions = noop(4)
        right = NES_BUTTONS.index("RIGHT")
        button_a = NES_BUTTONS.index("A")
        for lane in range(4):
            actions[lane, right] = lane % 2
            actions[lane, button_a] = lane // 2
        for _ in range(8):
            assert_result_equal(sequential.step(actions), parallel.step(actions))

        mask = np.array([True, False, True, False], dtype=np.bool_)
        starts = np.array([1, -1, 0, -1], dtype=np.int32)
        options = {"reset_mask": mask, "state_indices": starts}
        assert_result_equal(sequential.reset(options=options), parallel.reset(options=options))
        np.testing.assert_array_equal(
            sequential.active_state_indices(), parallel.active_state_indices()
        )
        assert_result_equal(sequential.step(actions), parallel.step(actions))
    finally:
        sequential.close()
        parallel.close()


def test_named_basic_action_set_is_discrete_and_maps_indices() -> None:
    env = EnvSuperMarioBrosNesTurboEmuVecEnv(
        "SuperMarioBros-Nes-v0",
        state="Level1-1",
        rom_path=require_rom(),
        num_envs=2,
        use_restricted_actions="basic",
        frame_skip=1,
        frame_stack=1,
        obs_grayscale=True,
        obs_resize=(1, 1),
    )
    try:
        assert env.action_preset == "basic"
        assert env.action_meanings == (
            "noop",
            "right",
            "right_b",
            "right_a",
            "right_a_b",
            "a",
            "left",
        )
        assert env.single_action_space == spaces.Discrete(7)
        assert env.action_space == spaces.MultiDiscrete([7, 7])
        env.reset(seed=0)
        env.step(np.asarray([0, 6], dtype=np.int64))
        with pytest.raises(ValueError, match="action_preset='basic'"):
            env.step(np.asarray([0, 7], dtype=np.int64))
    finally:
        env.close()


def test_removed_constructor_action_set_is_rejected() -> None:
    with pytest.raises(TypeError, match="action_set"):
        EnvSuperMarioBrosNesTurboEmuVecEnv(
            "SuperMarioBros-Nes-v0",
            action_set="basic",
        )


def test_constructor_state_forms_and_packaged_inventory() -> None:
    assert {"Level1-1", "Level8-4", "Level2-1-clouds"} <= set(list_available_states())
    env = make_env(state_catalog=("Level1-1", "Level1-2"))
    try:
        assert env.state_catalog == ("Level1-1", "Level1-2")
        np.testing.assert_array_equal(env.active_state_indices(), [0, 0])
    finally:
        env.close()
    with pytest.raises(TypeError, match="single state"):
        make_env(state=["Level1-1", "Level1-2"])
    with pytest.raises(TypeError, match="single state"):
        make_env(state={"Level1-1": 0.25, "Level1-2": 0.75})
    with pytest.raises(ValueError, match="mutually exclusive"):
        make_env(state="Level1-1", state_catalog=("Level1-1",))
    with pytest.raises(ValueError, match="at least one"):
        make_env(state_catalog=())
    with pytest.raises(ValueError, match="duplicate"):
        make_env(state_catalog=("Level1-1", "Level1-1"))
    with pytest.raises(FileNotFoundError, match="could not resolve"):
        make_env(state_catalog=("DefinitelyMissingState",))


def test_all_canonical_packaged_states_load_and_step() -> None:
    assert set(CANONICAL_LEVEL_STATES) <= set(list_available_states())
    env = make_env(
        state_catalog=CANONICAL_LEVEL_STATES,
        num_envs=len(CANONICAL_LEVEL_STATES),
        frame_skip=1,
    )
    expected_level_hi = np.repeat(np.arange(8, dtype=np.int32), 4)
    expected_level_lo = np.tile(np.arange(4, dtype=np.int32), 8)
    try:
        state_indices = np.arange(len(CANONICAL_LEVEL_STATES), dtype=np.int32)
        obs, infos = env.reset(seed=0, options={"state_indices": state_indices})
        assert obs.shape == (len(CANONICAL_LEVEL_STATES), 1, 84, 84)
        assert env.state_catalog == CANONICAL_LEVEL_STATES
        np.testing.assert_array_equal(env.active_state_indices(), state_indices)
        np.testing.assert_array_equal(infos["state_index"], state_indices)
        assert np.all(infos["_state_index"])
        np.testing.assert_array_equal(infos["levelHi"], expected_level_hi)
        np.testing.assert_array_equal(infos["levelLo"], expected_level_lo)

        _obs, _rewards, terminated, truncated, infos = env.step(
            noop(len(CANONICAL_LEVEL_STATES))
        )
        assert not np.any(terminated)
        assert not np.any(truncated)
        np.testing.assert_array_equal(infos["levelHi"], expected_level_hi)
        np.testing.assert_array_equal(infos["levelLo"], expected_level_lo)
    finally:
        env.close()


def test_reset_step_raw_signals_preprocessing_and_reward_clip() -> None:
    env = make_env(reward_clip=(-0.25, 0.25))
    try:
        assert isinstance(env, VectorEnv)
        assert env.autoreset_mode is AutoresetMode.DISABLED
        assert env.metadata["autoreset_mode"] is AutoresetMode.DISABLED
        obs, infos = env.reset(seed=123)
        assert obs.shape == (2, 1, 84, 84)
        assert "lives" in infos
        obs, rewards, terminated, truncated, infos = env.step(noop(2))
        assert obs.shape == (2, 1, 84, 84)
        assert rewards.dtype == np.float32
        assert np.all((-0.25 <= rewards) & (rewards <= 0.25))
        assert terminated.dtype == truncated.dtype == np.bool_
        for key in ("x_pos", "lives", "levelHi", "levelLo", "score", "time", "scrolling"):
            assert key in infos
            assert f"_{key}" in infos
    finally:
        env.close()


def test_masked_reset_isolates_unselected_lane_and_tracks_active_state() -> None:
    env = make_env(state_catalog=("Level1-1", "Level1-2"))
    try:
        obs, _ = env.reset(
            seed=9,
            options={"state_indices": np.array([0, 1], dtype=np.int32)},
        )
        env.step(noop(2))
        lane_zero = env._obs[0].copy()
        mask = np.array([False, True], dtype=np.bool_)
        starts = np.array([-1, 0], dtype=np.int32)
        reset_obs, infos = env.reset(options={"reset_mask": mask, "state_indices": starts})
        np.testing.assert_array_equal(env._obs[0], lane_zero)
        np.testing.assert_array_equal(reset_obs[0], lane_zero)
        np.testing.assert_array_equal(env.active_state_indices(), [0, 0])
        np.testing.assert_array_equal(infos["state_index"], [0, 0])
        np.testing.assert_array_equal(infos["_state_index"], mask)
        assert bool(infos["_lives"][1])
        assert not bool(infos["_lives"][0])
    finally:
        env.close()


def test_live_snapshots_support_mixed_resets_cross_lane_fanout_and_exact_replay() -> None:
    env = make_env(
        state_catalog=("Level1-1", "Level1-2"),
        num_envs=3,
        frame_skip=1,
        frame_stack=2,
    )
    try:
        env.reset(
            options={"state_indices": np.asarray([0, 1, 0], dtype=np.int32)}
        )
        env.step(noop(3))
        handles = env.capture_snapshots(
            np.asarray([True, False, False], dtype=np.bool_)
        )
        assert handles[0] is not None
        assert handles[0].nbytes > 0
        assert handles[1:] == (None, None)
        with pytest.raises(TypeError, match="cannot be pickled"):
            pickle.dumps(handles[0])

        env.step(noop(3))
        mask = np.asarray([True, True, True], dtype=np.bool_)
        starts = np.asarray([-1, 1, -1], dtype=np.int32)
        reset_obs, infos = env.reset(
            options={
                "reset_mask": mask,
                "state_indices": starts,
                "snapshots": [handles[0], None, handles[0]],
            }
        )
        np.testing.assert_array_equal(reset_obs[0], reset_obs[2])
        np.testing.assert_array_equal(env.active_state_indices(), [0, 1, 0])
        assert infos["start_source"].dtype == np.int8
        assert infos["start_source"].tolist() == [1, 0, 1]
        np.testing.assert_array_equal(infos["_start_source"], mask)

        actions = noop(3)
        actions[0, NES_BUTTONS.index("RIGHT")] = 1
        actions[2, NES_BUTTONS.index("RIGHT")] = 1
        first = env.step(actions)
        np.testing.assert_array_equal(first[0][0], first[0][2])
        assert first[1][0] == first[1][2]
        assert first[2][0] == first[2][2]
        assert first[3][0] == first[3][2]

        env.reset(
            options={
                "reset_mask": mask,
                "state_indices": starts,
                "snapshots": [handles[0], None, handles[0]],
            }
        )
        second = env.step(actions)
        for first_value, second_value in zip(first[:4], second[:4]):
            np.testing.assert_array_equal(first_value, second_value)
    finally:
        env.close()


def test_portable_snapshot_codec_restores_exactly_across_environment_instances() -> None:
    source = make_env(
        state_catalog=("Level1-1", "Level1-2"),
        num_envs=2,
        frame_skip=1,
        frame_stack=2,
        sticky_action_prob=0.35,
    )
    destination = make_env(
        state_catalog=("Level1-1", "Level1-2"),
        num_envs=2,
        frame_skip=1,
        frame_stack=2,
        sticky_action_prob=0.35,
    )
    try:
        source.reset(
            seed=[101, 202],
            options={"state_indices": np.asarray([0, 1], dtype=np.int32)},
        )
        for step in range(12):
            actions = noop(2)
            actions[:, NES_BUTTONS.index("RIGHT")] = 1
            actions[step % 2, NES_BUTTONS.index("A")] = 1
            source.step(actions)

        mask = np.ones((2,), dtype=np.bool_)
        handles = source.capture_snapshots(mask)
        payloads = source.encode_snapshots(handles)
        assert source.snapshot_codec_api_version == 2
        assert source.snapshot_codec_id == "env-supermariobrosnes-turbo-emu.portable-v2"
        assert source.snapshot_codec_metadata["payload_kind"] == "portable_bytes"
        assert all(payload is not None and payload.startswith(b"SMBVEC2\0") for payload in payloads)

        decoded = destination.decode_snapshots(payloads)
        state_indices = np.full((2,), -1, dtype=np.int32)
        source_obs, _ = source.reset(
            options={
                "reset_mask": mask,
                "state_indices": state_indices,
                "snapshots": handles,
            }
        )
        destination_obs, _ = destination.reset(
            options={
                "reset_mask": mask,
                "state_indices": state_indices,
                "snapshots": decoded,
            }
        )
        np.testing.assert_array_equal(destination_obs, source_obs)
        np.testing.assert_array_equal(destination.ram(), source.ram())
        np.testing.assert_array_equal(
            destination.active_state_indices(), source.active_state_indices()
        )

        for step in range(24):
            actions = noop(2)
            actions[:, NES_BUTTONS.index("RIGHT")] = 1
            actions[(step + 1) % 2, NES_BUTTONS.index("A")] = 1
            source_result = source.step(actions)
            destination_result = destination.step(actions)
            for source_value, destination_value in zip(
                source_result[:4], destination_result[:4]
            ):
                np.testing.assert_array_equal(destination_value, source_value)

        corrupted = list(payloads)
        assert corrupted[0] is not None
        corrupted[0] = corrupted[0][:-1]
        with pytest.raises(ValueError, match="truncated"):
            destination.decode_snapshots(corrupted)
    finally:
        source.close()
        destination.close()


@pytest.mark.parametrize("num_threads", [1, 4])
def test_live_snapshot_restore_is_bit_exact_and_lane_local(num_threads: int) -> None:
    info_keys = [
        "x_pos",
        "score",
        "time",
        "y_pos",
        "player_motion",
        "enemy_active",
        "enemy_x_pos",
    ]
    config = {
        "state_catalog": ("Level1-1", "Level1-2"),
        "num_envs": 4,
        "num_threads": num_threads,
        "frame_skip": 3,
        "frame_stack": 4,
        "obs_grayscale": False,
        "obs_layout": "hwc",
        "maxpool_last_two": True,
        "noop_reset_max": 17,
        "sticky_action_prob": 0.5,
        "reward_clip": (-0.5, 0.5),
        "render_mode": "rgb_array",
        "info_filter": {"keys": info_keys},
    }
    env = make_env(**config)
    control = make_env(**config)

    def actions_for(step: int) -> np.ndarray:
        actions = noop(4)
        right = NES_BUTTONS.index("RIGHT")
        left = NES_BUTTONS.index("LEFT")
        button_a = NES_BUTTONS.index("A")
        button_b = NES_BUTTONS.index("B")
        actions[0, right if step % 7 else left] = 1
        actions[0, button_a] = step % 3 == 0
        actions[0, button_b] = step % 4 != 0
        actions[1, right] = step % 5 != 0
        actions[1, button_a] = step % 2 == 0
        actions[2, left] = step % 3 == 1
        actions[2, button_b] = step % 2 == 1
        actions[3, right] = 1
        actions[3, button_a] = step % 6 == 0
        return actions

    def freeze_lane(
        target: EnvSuperMarioBrosNesTurboEmuVecEnv,
        result: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]],
        lane: int,
    ) -> dict[str, object]:
        obs, rewards, terminated, truncated, infos = result
        frame = target.get_images()[lane]
        assert frame is not None
        return {
            "obs": obs[lane].copy(),
            "reward": np.array(rewards[lane], copy=True),
            "terminated": np.array(terminated[lane], copy=True),
            "truncated": np.array(truncated[lane], copy=True),
            "infos": {
                key: np.array(value[lane], copy=True)
                for key, value in infos.items()
            },
            "ram": target.ram()[lane].copy(),
            "rgb": frame,
            "state_index": np.array(
                target.active_state_indices()[lane], copy=True
            ),
        }

    def assert_frozen_equal(actual: dict[str, object], expected: dict[str, object]) -> None:
        assert actual.keys() == expected.keys()
        for key in actual.keys() - {"infos"}:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
        actual_infos = actual["infos"]
        expected_infos = expected["infos"]
        assert isinstance(actual_infos, dict)
        assert isinstance(expected_infos, dict)
        assert actual_infos.keys() == expected_infos.keys()
        for key in actual_infos:
            np.testing.assert_array_equal(
                actual_infos[key], expected_infos[key], err_msg=f"infos[{key!r}]"
            )

    try:
        reset_options = {
            "state_indices": np.asarray([0, 1, 0, 1], dtype=np.int32)
        }
        seeds = [101, 202, 303, 404]
        env.reset(seed=seeds, options=reset_options)
        control.reset(seed=seeds, options=reset_options)
        for step in range(9):
            env.step(actions_for(step))
            control.step(actions_for(step))

        # Activating the lazy RGB cache before capture proves that it is refreshed
        # from the restored machine rather than leaking a later rendered frame.
        captured_rgb = env.get_images()[0]
        assert captured_rgb is not None
        control.get_images()
        captured_obs = env._public_obs_view()[0].copy()
        captured_ram = env.ram()[0].copy()
        captured_state_index = int(env.active_state_indices()[0])
        handles = env.capture_snapshots(
            np.asarray([True, False, False, False], dtype=np.bool_)
        )
        assert handles[0] is not None

        expected_replay: list[dict[str, object]] = []
        for step in range(9, 33):
            actions = actions_for(step)
            expected_replay.append(freeze_lane(env, env.step(actions), 0))
            control.step(actions)

        unselected_obs = env._public_obs_view()[1].copy()
        unselected_ram = env.ram()[1].copy()
        unselected_rgb = env.get_images()[1]
        assert unselected_rgb is not None
        unselected_state_index = int(env.active_state_indices()[1])

        restore_mask = np.asarray([True, False, False, False], dtype=np.bool_)
        restored_obs, restored_infos = env.reset(
            options={
                "reset_mask": restore_mask,
                "state_indices": np.asarray([-1, -1, -1, -1], dtype=np.int32),
                "snapshots": handles,
            }
        )
        np.testing.assert_array_equal(restored_obs[0], captured_obs)
        np.testing.assert_array_equal(env.ram()[0], captured_ram)
        np.testing.assert_array_equal(env.get_images()[0], captured_rgb)
        assert int(env.active_state_indices()[0]) == captured_state_index
        assert restored_infos["start_source"][0] == 1

        # The masked restore must not alter any observable or hidden stochastic
        # state in an unselected lane. The untouched control lane makes later RNG
        # corruption observable through sticky-action decisions.
        np.testing.assert_array_equal(restored_obs[1], unselected_obs)
        np.testing.assert_array_equal(env.ram()[1], unselected_ram)
        np.testing.assert_array_equal(env.get_images()[1], unselected_rgb)
        assert int(env.active_state_indices()[1]) == unselected_state_index

        for offset, expected in enumerate(expected_replay, start=9):
            actions = actions_for(offset)
            actual_result = env.step(actions)
            control_result = control.step(actions)
            assert_frozen_equal(freeze_lane(env, actual_result, 0), expected)
            assert_frozen_equal(
                freeze_lane(env, actual_result, 1),
                freeze_lane(control, control_result, 1),
            )

        # Snapshot reuse must also rewind the lane RNG used by a later random
        # reset-NOOP count, not only the sticky-action RNG used during replay.
        env.reset(
            options={
                "reset_mask": restore_mask,
                "state_indices": np.asarray([-1, -1, -1, -1], dtype=np.int32),
                "snapshots": handles,
            }
        )
        first_random_reset, _ = env.reset(
            options={
                "reset_mask": restore_mask,
                "state_indices": np.asarray([0, -1, -1, -1], dtype=np.int32),
            }
        )
        first_random_reset = first_random_reset[0].copy()
        first_random_reset_ram = env.ram()[0].copy()
        env.reset(
            options={
                "reset_mask": restore_mask,
                "state_indices": np.asarray([-1, -1, -1, -1], dtype=np.int32),
                "snapshots": handles,
            }
        )
        second_random_reset, _ = env.reset(
            options={
                "reset_mask": restore_mask,
                "state_indices": np.asarray([0, -1, -1, -1], dtype=np.int32),
            }
        )
        np.testing.assert_array_equal(second_random_reset[0], first_random_reset)
        np.testing.assert_array_equal(env.ram()[0], first_random_reset_ram)
    finally:
        env.close()
        control.close()


def test_live_snapshot_lifecycle_owner_and_async_validation_are_atomic() -> None:
    env = make_env(num_envs=2, frame_skip=1)
    mask = np.asarray([True, False], dtype=np.bool_)
    with pytest.raises(RuntimeError, match="initial reset"):
        env.capture_snapshots(mask)
    env.reset()
    handles = env.capture_snapshots(mask)
    before_obs = env._obs.copy()
    before_states = env.active_state_indices().copy()

    with pytest.raises(ValueError, match="static state selector"):
        env.reset(
            options={
                "reset_mask": mask,
                "state_indices": np.asarray([0, -1], dtype=np.int32),
                "snapshots": handles,
            }
        )
    np.testing.assert_array_equal(env._obs, before_obs)
    np.testing.assert_array_equal(env.active_state_indices(), before_states)

    env.step_async(noop(2))
    with pytest.raises(RuntimeError, match="asynchronous step"):
        env.capture_snapshots(mask)
    env.step_wait()

    other = make_env(num_envs=2, frame_skip=1)
    try:
        other.reset()
        other_before = other._obs.copy()
        with pytest.raises(ValueError, match="different environment"):
            other.reset(
                options={
                    "reset_mask": mask,
                    "state_indices": np.asarray([-1, -1], dtype=np.int32),
                    "snapshots": handles,
                }
            )
        np.testing.assert_array_equal(other._obs, other_before)
    finally:
        other.close()

    env.close()
    with pytest.raises(RuntimeError, match="closed environment"):
        env.capture_snapshots(mask)


def test_reset_mask_validation() -> None:
    env = make_env(num_envs=1)
    try:
        with pytest.raises(TypeError, match="NumPy array"):
            env.reset(options={"reset_mask": [True]})
        with pytest.raises(TypeError, match="dtype"):
            env.reset(options={"reset_mask": np.array([1], dtype=np.int8)})
        with pytest.raises(ValueError, match="at least one"):
            env.reset(options={"reset_mask": np.array([False], dtype=np.bool_)})
        with pytest.raises(TypeError, match="state_indices.*NumPy"):
            env.reset(options={"state_indices": [0]})
        with pytest.raises(TypeError, match="state_indices.*dtype"):
            env.reset(options={"state_indices": np.array([0], dtype=np.int64)})
        with pytest.raises(ValueError, match="state_catalog"):
            env.reset(options={"state_indices": np.array([-1], dtype=np.int32)})
        with pytest.raises(ValueError, match="state_catalog"):
            env.reset(options={"state_indices": np.array([1], dtype=np.int32)})
        with pytest.raises(ValueError, match="unsupported"):
            env.reset(options={"start_indices": np.array([0], dtype=np.int32)})
    finally:
        env.close()


def test_invalid_state_index_is_rejected_atomically() -> None:
    env = make_env(state_catalog=("Level1-1", "Level1-2"), num_envs=2)
    try:
        env.reset(options={"state_indices": np.array([0, 1], dtype=np.int32)})
        env.step(noop(2))
        before_obs = env._obs.copy()
        before_states = env.active_state_indices().copy()
        with pytest.raises(ValueError, match="state_indices"):
            env.reset(
                options={
                    "reset_mask": np.array([True, True], dtype=np.bool_),
                    "state_indices": np.array([0, 9], dtype=np.int32),
                }
            )
        np.testing.assert_array_equal(env._obs, before_obs)
        np.testing.assert_array_equal(env.active_state_indices(), before_states)
    finally:
        env.close()


def test_none_state_uses_catalog_index_zero_default() -> None:
    env = make_env(state=None, num_envs=1)
    try:
        _obs, infos = env.reset()
        assert env.state_catalog == ("Level1-1",)
        np.testing.assert_array_equal(env.active_state_indices(), [0])
        np.testing.assert_array_equal(infos["state_index"], [0])
        np.testing.assert_array_equal(infos["_state_index"], [True])
        env.reset(options={"state_indices": np.array([0], dtype=np.int32)})
    finally:
        env.close()


def test_safe_view_preserves_previous_observation() -> None:
    env = make_env(num_envs=1, obs_copy="safe_view")
    try:
        first, _ = env.reset()
        frozen = first.copy()
        env.step(noop(1))
        np.testing.assert_array_equal(first, frozen)
    finally:
        env.close()


def test_rgb_render_is_independent_of_policy_preprocessing() -> None:
    env = make_env(num_envs=1, render_mode="rgb_array")
    try:
        obs, _ = env.reset()
        frames = env.render()
        assert obs.shape == (1, 1, 84, 84)
        assert frames is not None
        assert frames.shape == (224, 240, 3)
    finally:
        env.close()


def test_rendering_is_disabled_by_default() -> None:
    env = make_env(num_envs=2)
    try:
        env.reset()
        assert env.render() is None
        assert env.render_lane(1) is None
        assert env.get_images() == [None, None]
    finally:
        env.close()


def test_v2_shared_defaults_resolve_filtered_chw_stack() -> None:
    env = EnvSuperMarioBrosNesTurboEmuVecEnv(
        "SuperMarioBros-Nes-v0",
        rom_path=require_rom(),
    )
    try:
        observations, infos = env.reset(seed=23)
        assert observations.shape == (1, 4, 84, 84)
        assert env.action_mode == "filtered"
        assert env.state_catalog[0] == "Level1-1"
        assert infos["state_index"].tolist() == [0]
        assert env.render() is None
    finally:
        env.close()


def test_turbo_api_v2_capabilities_signals_ownership_and_per_lane_rendering() -> None:
    env = make_env(num_envs=2, render_mode="rgb_array", obs_copy="safe_view")
    try:
        observations, infos = env.reset(seed=17)
        assert env.observation_ownership == "safe_view"
        assert env.observation_buffer_depth == 2
        assert env.live_snapshots_deterministic is True
        assert tuple(env.capabilities) == (
            "supported_action_modes",
            "supported_observation_layouts",
            "supported_observation_color_modes",
            "supported_resize_algorithms",
            "supported_crop_modes",
            "supported_observation_copy_modes",
            "supported_transition_transports",
            "supports_async_step",
            "supports_branching",
            "supports_device_api",
            "supports_emulator_ram",
            "supports_enemy_variants",
            "supports_fire_reset",
            "supports_info_frame_stack",
            "supports_live_snapshots",
            "supports_maxpool_last_two",
            "supports_noop_reset",
            "supports_per_lane_rgb",
            "supports_reward_clipping",
            "supports_snapshot_codec",
            "supports_state_catalog",
            "supports_sticky_action_prob",
            "supports_surface_variants",
        )
        assert env.capabilities["supported_action_modes"] == (
            "all",
            "filtered",
            "discrete",
            "multi_discrete",
            "custom_discrete",
        )
        assert "x_pos" in env.signal_schema
        for name, spec in env.signal_schema.items():
            assert isinstance(spec["dtype"], str)
            assert isinstance(spec["shape"], tuple)
            if spec["available_on_reset"]:
                assert np.dtype(spec["dtype"]) == infos[name].dtype
                assert infos[name].shape[1:] == spec["shape"]
        with pytest.raises(TypeError, match="NumPy array"):
            env.step([0] * env.num_envs)
        transition = env.step(
            np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        )
        for value in (observations, *transition[:4], *infos.values(), *transition[4].values()):
            assert value.dtype != np.dtype(object)
        images = env.get_images()
        assert len(images) == env.num_envs
        assert all(image is not None and image.shape == (224, 240, 3) for image in images)
        np.testing.assert_array_equal(env.render_lane(1), images[1])
        np.testing.assert_array_equal(env.render(), images[0])
    finally:
        env.close()


def test_rgb_render_uses_latest_frame_during_injury_transition() -> None:
    state_path = (
        Path(__file__).resolve().parents[1]
        / "python"
        / "env_supermariobrosnes_turbo_emu"
        / "data"
        / "SuperMarioBros-Nes-v0"
        / "Level1-1.state"
    )
    state = bytearray(gzip.decompress(state_path.read_bytes()))
    ram_field = b"RAM\0" + (2048).to_bytes(4, "little")
    ram_offset = state.index(ram_field) + len(ram_field)
    state[ram_offset + 0x0756] = 1  # PlayerStatus: big
    state[ram_offset + 0x0754] = 0  # PlayerSize: big

    def transition_env(frame_skip: int) -> EnvSuperMarioBrosNesTurboEmuVecEnv:
        return EnvSuperMarioBrosNesTurboEmuVecEnv(
            "SuperMarioBros-Nes-v0",
            state=bytes(state),
            rom_path=require_rom(),
            num_envs=1,
            use_restricted_actions=Actions.ALL,
            render_mode="rgb_array",
            frame_skip=frame_skip,
            frame_stack=1,
            obs_grayscale=True,
            obs_resize=(8, 8),
        )

    skipped = transition_env(4)
    reference = transition_env(1)
    action = noop(1)
    action[0, NES_BUTTONS.index("B")] = 1
    action[0, NES_BUTTONS.index("RIGHT")] = 1
    saw_injury_transition = False
    saw_flicker_pair = False
    try:
        skipped.reset()
        reference.reset()
        assert skipped.render() is not None
        assert reference.render() is not None

        for _ in range(50):
            skipped.step(action)
            recent_frames: list[tuple[np.ndarray, int]] = []
            for _ in range(4):
                reference.step(action)
                frame = reference.render()
                assert frame is not None
                oam = reference._core._debug_oam(0)
                visible_sprites = sum(oam[offset] < 239 for offset in range(0, 256, 4))
                recent_frames.append((frame, visible_sprites))

            previous, current = recent_frames[-2:]
            rendered = skipped.render()
            assert rendered is not None
            np.testing.assert_array_equal(rendered, current[0])

            ram = skipped.ram()[0]
            if ram[0x000E] == 10:  # InjuryBlink / big-to-small transition
                saw_injury_transition = True
                saw_flicker_pair |= previous[1] != current[1]

        assert saw_injury_transition
        assert saw_flicker_pair
    finally:
        skipped.close()
        reference.close()


def test_native_game_over_blocks_until_manual_reset() -> None:
    env = make_env(num_envs=1, frame_skip=4, info_filter="all")
    try:
        env.reset()
        for _ in range(8_000):
            _obs, _reward, terminated, truncated, infos = env.step(noop(1))
            if bool(terminated[0] or truncated[0]):
                assert "final_obs" not in infos
                assert "final_info" not in infos
                with pytest.raises(RuntimeError, match="reset"):
                    env.step(noop(1))
                mask = np.array([True], dtype=np.bool_)
                env.reset(options={"reset_mask": mask})
                env.step(noop(1))
                return
        pytest.fail("native game-over did not occur within probe budget")
    finally:
        env.close()
