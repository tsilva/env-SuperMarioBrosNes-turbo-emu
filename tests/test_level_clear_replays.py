"""Replay the frozen level clears using only the Mario runtime and canonical ROM."""

from __future__ import annotations

import hashlib
import json
import struct
from itertools import repeat
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from env_supermariobrosnes_turbo_emu import EnvSuperMarioBrosNesTurboEmuVecEnv
from env_supermariobrosnes_turbo_emu.roms import package_data_path, sha256_path
from rom_helpers import require_rom


FIXTURES = Path(__file__).parent / "fixtures" / "level-clear-replays"
LEVELS = tuple(f"Level{world}-{stage}" for world in range(1, 9) for stage in range(1, 5))


def load_program(path: Path) -> dict:
    with ZipFile(path) as archive:
        assert archive.namelist() == ["action_program.json"]
        return json.loads(archive.read("action_program.json"))


def trace_level_clear(
    rom_path: Path, manifest: dict, level: str, program: dict, *, pooling: bool
) -> dict[str, str]:
    runs = program["action_runs"]
    steps = sum(duration for _, duration in runs)
    world, stage = map(int, level.removeprefix("Level").split("-"))
    start = (world - 1, stage - 1)
    target = (world, 0) if stage == 4 else (world - 1, stage)
    signal_keys = manifest["signal_keys"]
    signal_record = struct.Struct(f"<{len(signal_keys)}q")
    observations = hashlib.sha256()
    ram = hashlib.sha256()
    transitions = hashlib.sha256()

    env = EnvSuperMarioBrosNesTurboEmuVecEnv(
        manifest["game"],
        state=level,
        rom_path=rom_path,
        use_restricted_actions=[manifest["buttons"][name] for name in program["action_names"]],
        maxpool_last_two=pooling,
        info_filter={"keys": signal_keys},
        **manifest["environment"],
    )
    try:
        obs, infos = env.reset(seed=program["initial_seed"])
        assert (int(infos["levelHi"][0]), int(infos["levelLo"][0])) == start
        initial_lives = int(infos["lives"][0])
        observations.update(obs.tobytes())
        ram.update(env.ram().tobytes())
        transitions.update(signal_record.pack(*(int(infos[key][0]) for key in signal_keys)))

        actions = (action for action, duration in runs for action in repeat(action, duration))
        controller = np.empty(1, dtype=np.int64)
        for step, action in enumerate(actions, 1):
            controller[0] = action
            obs, rewards, terminated, truncated, infos = env.step(controller)
            current = (int(infos["levelHi"][0]), int(infos["levelLo"][0]))
            game_mode = int(infos["game_mode"][0])
            assert not (terminated[0] or truncated[0]), f"episode ended at step {step}"
            assert int(infos["lives"][0]) == initial_lives, f"life loss at step {step}"
            if level == "Level8-4":
                assert current == start, f"left final castle at step {step}"
                assert (game_mode == 2) == (step == steps), f"game completion at step {step}"
            else:
                expected_level = target if step == steps else start
                assert current == expected_level, f"unexpected level at step {step}"

            observations.update(obs.tobytes())
            ram.update(env.ram().tobytes())
            transitions.update(struct.pack("<f??", rewards[0], terminated[0], truncated[0]))
            transitions.update(signal_record.pack(*(int(infos[key][0]) for key in signal_keys)))
    finally:
        env.close()

    return {
        "observations": observations.hexdigest(),
        "ram": ram.hexdigest(),
        "transitions": transitions.hexdigest(),
    }


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def canonical_rom(manifest: dict) -> Path:
    rom = require_rom()
    assert sha256_path(rom) == manifest["rom_sha256"]
    return rom


def test_manifest_covers_all_levels(manifest: dict) -> None:
    assert set(manifest["levels"]) == set(LEVELS)
    assert {path.stem for path in FIXTURES.glob("*.zip")} == set(LEVELS)


@pytest.mark.parametrize("level", LEVELS)
def test_fixture_uses_gradlab_action_program_format(manifest: dict, level: str) -> None:
    record = manifest["levels"][level]
    archive_path = FIXTURES / f"{level}.zip"
    assert sha256_path(archive_path) == record["program_sha256"]
    state_path = package_data_path() / manifest["game"] / f"{level}.state"
    assert sha256_path(state_path) == record["state_sha256"]
    program = load_program(archive_path)
    assert set(program) == {
        "schema_version", "policy_type", "model_class", "action_names",
        "initial_seed", "action_runs", "fallback_action",
    }
    assert program["schema_version"] == 2
    assert program["policy_type"] == "action-program"
    assert program["model_class"] == "gradlab.action_program.ActionProgramPolicy"
    assert type(program["initial_seed"]) is int and program["initial_seed"] >= 0
    names = program["action_names"]
    assert len(set(names)) == len(names)
    assert set(names) <= manifest["buttons"].keys()
    fallback = program["fallback_action"]
    assert 0 <= fallback < len(names) and names[fallback] == "noop"
    runs = program["action_runs"]
    assert sum(duration for _, duration in runs) == record["steps"] > 0
    assert all(0 <= action < len(names) and duration > 0 for action, duration in runs)
    assert all(first[0] != second[0] for first, second in zip(runs, runs[1:]))


@pytest.mark.parametrize("pooling", [False, True], ids=["unpooled", "pooled"])
@pytest.mark.parametrize("level", LEVELS)
def test_level_clear_replay(
    manifest: dict, canonical_rom: Path, level: str, pooling: bool
) -> None:
    program = load_program(FIXTURES / f"{level}.zip")
    expected = manifest["levels"][level]["trace_sha256"]
    assert trace_level_clear(canonical_rom, manifest, level, program, pooling=pooling) == {
        "observations": expected["pooled_observations" if pooling else "unpooled_observations"],
        "ram": expected["ram"],
        "transitions": expected["transitions"],
    }
