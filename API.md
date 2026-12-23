# API reference

`EnvSuperMarioBrosNesTurboEmuVecEnv` is the public Gymnasium vector environment for
the supported `SuperMarioBros-Nes-v0` mapper 0/NROM workload. This reference
collects the contracts that are intentionally summarized in the README.

## Turbo Vector API v2

The environment advertises the strict Turbo Vector API v2:

- `metadata["turbo_api_version"]` is `2`,
  `metadata["transition_transport"]` is `"numpy"`, and `metadata["render_modes"]`
  advertises `rgb_array`.
- Immutable `capabilities` and `signal_schema` declarations describe supported
  features and the dtype, shape, and reset/step availability of every signal.
- `buttons`, `action_mode`, `action_preset`, `action_table`, `action_meanings`,
  and `action_table_hash` expose resolved action semantics.
- `state_catalog` is an immutable ordered tuple. Callers select reset states
  with an `int32` `state_indices` array and inspect the read-only active indices
  with `active_state_indices()`.
- `observation_ownership` and `observation_buffer_depth` declare the lifetime of
  returned observations.
- Rendering is opt-in. With `render_mode="rgb_array"`, `render_lane(index)`
  renders one lane, `get_images()` renders every lane, and `render()` renders
  lane zero. With the default `render_mode=None`, the first two methods return
  `None` and `get_images()` returns one `None` entry per lane.
- `step()` provides synchronous vector stepping; `step_async()` and
  `step_wait()` split action submission from native batched execution
  and collection.

The environment conforms to Gymnasium's vector reset and step returns. Autoreset
is permanently disabled: stepping a terminal lane again is an error until that
lane is explicitly reset through `options["reset_mask"]`.

Construct it through the Gymnasium vector factory with
`gym.make_vec("env_supermariobrosnes_turbo_emu:SuperMarioBrosTurbo-v0", num_envs=16, ...)`.
The module-qualified ID imports and registers the package; `game` is optional
and defaults to `"SuperMarioBros-Nes-v0"`. Direct construction through
`EnvSuperMarioBrosNesTurboEmuVecEnv` has the same environment options, with
`game` required.

Releases up to 0.7.11 used the ID `EnvSuperMarioBrosNesTurboEmu-v0`. That ID
still builds the same environments for both `gym.make` and `gym.make_vec` but
emits a `DeprecationWarning` and will be removed in a future release.

## ROM setup

The project never distributes a ROM; users supply their own copy, identified
only by its hash. `smb-turbo import [PATHS...]` (or
`python -m env_supermariobrosnes_turbo_emu.import`) searches ROM files,
folders, and ZIP archives, nested ones included, for the supported ROM with
SHA-256 `f61548fdf1670cffefcc4f0b7bdcdd9eaba0c226e3b74f8666071496988248de`.
Without paths it searches the current folder. It copies the match to
`stable/SuperMarioBros-Nes-v0/rom.nes` under the data root.

The data root is `RETRO_DATA_PATH` when set; otherwise it is the `data` folder
of the installed package, so each Python environment needs its own import. To
share one copy, set `RETRO_DATA_PATH` to a folder of your choice for both the
import and later runs:

```bash
export RETRO_DATA_PATH="$HOME/.local/share/retro-data"
smb-turbo import /path/to/your/roms
```

Environments and `smb-turbo play` find the imported ROM automatically. When
nothing is imported there, they also use a ROM imported into an installed
Stable Retro. An explicit `rom_path=` argument or `smb-turbo play --rom PATH`
takes precedence over both.

## Single environment

`gym.make` on the same ID returns `EnvSuperMarioBrosNesTurboEmu`, a standard
`gymnasium.Env` that passes Gymnasium's `check_env`. Use it with libraries and
tutorials that expect one environment; use the vector environment for
throughput.

```python
import gymnasium as gym

env = gym.make("env_supermariobrosnes_turbo_emu:SuperMarioBrosTurbo-v0")
observation, info = env.reset(seed=123)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

- It runs one lane of the native emulator and accepts the vector environment's
  options except `num_envs` and `num_threads`. `game` is optional.
- Observations, rewards, flags, and infos are unbatched. Observations are owned
  copies by default (`obs_copy="copy"`).
- `reset(options={"state_index": i})` selects a `state_catalog` entry.
  `capture_snapshot()` returns a live snapshot that
  `reset(options={"snapshot": snapshot})` restores.
- `ram()` returns CPU RAM, `render()` returns an RGB frame when
  `render_mode="rgb_array"`, and `vector_env` exposes the underlying one-lane
  vector environment.
- Autoreset is not applied: reset after `terminated` or `truncated` before
  stepping again.
- `gym.make_vec(..., vectorization_mode="sync")` or `"async"` wraps single
  environments in Gymnasium's own vector classes. The default vector factory
  uses the native batched environment, which is much faster.

## Actions and observations

`use_restricted_actions` accepts these built-in modes:

- `Actions.ALL` and `Actions.FILTERED` use per-button masks.
- `Actions.DISCRETE` provides Stable Retro-compatible 36-way actions.
- `Actions.MULTI_DISCRETE` exposes the three restricted button groups.
- Named metadata presets include `basic`, `standard`, `right-jump`, and
  `basic-start`.
- Caller-supplied button tables such as `[[], ["RIGHT"], ["RIGHT", "A"]]`
  create exact discrete action spaces.

Observation options include grayscale or RGB, frame skip, optional max-pooling,
crop removal or masking, nearest, bilinear, or area resize, frame stacking, and
CHW or HWC layouts. `obs_copy="copy"` returns owned arrays, `"safe_view"`
rotates between two buffers so the previous observation survives the next
return, and `"unsafe_view"` exposes the native working buffer that a later reset
or step can overwrite. The resolved `observation_ownership` and
`observation_buffer_depth` attributes make the selected lifetime explicit.

## Execution and episode controls

`step(actions)` is the synchronous convenience path over `step_async(actions)`
and `step_wait()`. `num_threads=None` uses Rayon's process-global
automatic thread pool. A positive `num_threads` creates a private pool capped by
the lane count and available parallelism; `env.num_threads` reports the effective
value.

Three constructor controls provide common training perturbations without
wrappers:

- `noop_reset_max=N` advances each reset lane by a seeded random count from one
  through `N` raw NOOP frames. Its default is zero, which disables reset NOOPs.
  With `noop_reset_include_zero=True`, draw uniformly from zero through `N`
  instead. The default `False` preserves the original seeded sequence.
- `sticky_action_prob=p` repeats the lane's previous raw controller action with
  probability `p`. Its default is `0.0`.
- `reward_clip=True` clips returned rewards to `[-1, 1]`; a `(low, high)` pair
  supplies custom bounds. Its default is `False`.

Reset-NOOP and sticky-action randomness is lane-local. Selectively resetting one
lane does not consume or change another lane's random stream.

Episode termination follows Stable Retro's native Super Mario Bros game-over
condition: a lane terminates only when the raw lives counter reaches `-1`.
Ordinary life loss, reaching a flag, and changing levels do not terminate the
lane. Raw lives, level, progress, score, and timing signals remain available so
downstream tasks can define those events and any additional termination rules.

The compatibility arguments `scenario`, `info`, and `inttype` accept only their
canonical Stable Retro values (`scenario.json`, `data.json`, and Stable
integration respectively). Other values are rejected instead of being silently
ignored.

## States and selective reset

Construction accepts one packaged or named state, state path, or byte payload.
Use `state_catalog=` to preload an ordered set for explicit per-lane selection.
Index zero is the deterministic default.

```python
import numpy as np

from env_supermariobrosnes_turbo_emu import EnvSuperMarioBrosNesTurboEmuVecEnv

env = EnvSuperMarioBrosNesTurboEmuVecEnv(
    "SuperMarioBros-Nes-v0",
    rom_path="/absolute/path/to/SuperMarioBros.nes",
    num_envs=4,
    state_catalog=("Level1-1", "Level1-2"),
)

try:
    observations, infos = env.reset(seed=123)

    reset_mask = np.array([False, True, False, True], dtype=np.bool_)
    state_indices = np.array([-1, 1, -1, 0], dtype=np.int32)
    observations, reset_infos = env.reset(
        options={
            "reset_mask": reset_mask,
            "state_indices": state_indices,
        },
    )
finally:
    env.close()
```

Resetting selected lanes leaves every unselected lane's emulator state, random
stream, observation history, sticky action, and counters unchanged. Seeded
random reset-NOOP advancement is lane-local, opt-in, and disabled by default.

## Live snapshots

Live positions can be captured without advancing emulation and restored into
another lane of the same environment or encoded for a compatible destination,
including another process or host:

```python
import numpy as np

from env_supermariobrosnes_turbo_emu import EnvSuperMarioBrosNesTurboEmuVecEnv


def make_env():
    return EnvSuperMarioBrosNesTurboEmuVecEnv(
        "SuperMarioBros-Nes-v0",
        state="Level1-1",
        rom_path="/absolute/path/to/SuperMarioBros.nes",
        num_envs=4,
    )


source = make_env()
destination = make_env()
try:
    source.reset(seed=123)
    destination.reset(seed=123)

    capture_mask = np.array([True, False, False, False], dtype=np.bool_)
    captured = source.capture_snapshots(capture_mask)

    # Restore source lane 0 into source lane 3 without advancing other lanes.
    source_restore_mask = np.array([False, False, False, True], dtype=np.bool_)
    source_starts = [None, None, None, captured[0]]
    source.reset(
        options={
            "reset_mask": source_restore_mask,
            "snapshots": source_starts,
        },
    )

    # Encode before closing source, then bind the bytes to destination lane 3.
    payloads = source.encode_snapshots(captured)
    destination_payloads = [None, None, None, payloads[0]]
    destination_handles = destination.decode_snapshots(destination_payloads)
    destination_restore_mask = np.array(
        [False, False, False, True],
        dtype=np.bool_,
    )
    destination.reset(
        options={
            "reset_mask": destination_restore_mask,
            "snapshots": destination_handles,
        },
    )
finally:
    source.close()
    destination.close()
```

Live handles are reusable, same-instance, session-local, and intentionally not
pickleable. Portable bytes bind decoded handles to a compatible destination.
The immutable `snapshot_codec_metadata` declaration identifies
`env-supermariobrosnes-turbo-emu.portable-v2`. Current builds can read earlier v2
payloads that omit the PPU frame phase and HUD scroll latches. Use the same
emulator build at both ends when exact continuation matters. One masked reset
can mix snapshot starts with ordinary `state_indices`. The `infos["start_source"]` field distinguishes
snapshot starts (`1`) from environment-state starts (`0`).

## Research infos

The original `INFO_KEYS` remain the default. Additional semantic game state is
opt-in, so only explicitly requested extra keys are decoded and returned:

```python
from env_supermariobrosnes_turbo_emu import (
    AreaType,
    EnvSuperMarioBrosNesTurboEmuVecEnv,
    PlayerMotion,
)

env = EnvSuperMarioBrosNesTurboEmuVecEnv(
    "SuperMarioBros-Nes-v0",
    state="Level1-1",
    rom_path="/absolute/path/to/SuperMarioBros.nes",
    info_filter={
        "mode": "all",
        "keys": [
            "x_pos",
            "y_pos",
            "area_type",
            "player_motion",
            "enemy_active",
            "enemy_x_pos",
        ],
    },
)
observations, infos = env.reset()
in_water = infos["area_type"] == AreaType.WATER
climbing = infos["player_motion"] == PlayerMotion.CLIMBING
env.close()
```

`EXTRA_INFO_KEYS` lists the opt-in catalog and `AVAILABLE_INFO_KEYS` combines it
with the legacy keys. Explicit selections reject unknown names, remove
duplicates, and return selected game-state keys in catalog order. The
`terminal` and `none` modes retain their documented behavior.

| Key | Set | Shape | NumPy dtype | Meaning |
| --- | --- | --- | --- | --- |
| `x_pos` | Legacy/default | `(num_envs,)` | `np.int_` | Combined horizontal world position. |
| `coins` | Legacy/default | `(num_envs,)` | `np.int_` | Legacy coin counter. |
| `levelHi` | Legacy/default | `(num_envs,)` | `np.int_` | Legacy world-number component. |
| `levelLo` | Legacy/default | `(num_envs,)` | `np.int_` | Legacy level-number component. |
| `lives` | Legacy/default | `(num_envs,)` | `np.int_` | Signed legacy life counter; `-1` signals game over. |
| `score` | Legacy/default | `(num_envs,)` | `np.int_` | Decoded decimal game score. |
| `scrolling` | Legacy/default | `(num_envs,)` | `np.int_` | Legacy horizontal-scrolling signal. |
| `time` | Legacy/default | `(num_envs,)` | `np.int_` | Decoded decimal level timer. |
| `xscrollHi` | Legacy/default | `(num_envs,)` | `np.int_` | High/page component of horizontal scroll. |
| `xscrollLo` | Legacy/default | `(num_envs,)` | `np.int_` | Low component of horizontal scroll. |
| `area_id` | Extra/opt-in | `(num_envs,)` | `np.int16` | Stable internal subarea identifier. |
| `area_type` | Extra/opt-in | `(num_envs,)` | `np.int8` | `AreaType`: `UNKNOWN=-1`, `WATER=0`, `GROUND=1`, `UNDERGROUND=2`, `CASTLE=3`. |
| `y_pos` | Extra/opt-in | `(num_envs,)` | `np.int32` | Combined world-space vertical position. |
| `y_screen_pos` | Extra/opt-in | `(num_envs,)` | `np.int16` | Screen-relative vertical position. |
| `player_motion` | Extra/opt-in | `(num_envs,)` | `np.int8` | `PlayerMotion`: `UNKNOWN=-1`, `GROUND=0`, `JUMPING_OR_SWIMMING=1`, `FALLING=2`, `CLIMBING=3`. |
| `player_power` | Extra/opt-in | `(num_envs,)` | `np.int8` | `PlayerPower`: `UNKNOWN=-1`, `SMALL=0`, `BIG=1`, `FIRE=2`. |
| `is_large` | Extra/opt-in | `(num_envs,)` | `np.bool_` | Normalized large-player hitbox/size state. |
| `x_velocity` | Extra/opt-in | `(num_envs,)` | `np.int16` | Sign-extended horizontal velocity in SMB velocity units. |
| `y_velocity` | Extra/opt-in | `(num_envs,)` | `np.int16` | Sign-extended vertical velocity in SMB velocity units. |
| `facing` | Extra/opt-in | `(num_envs,)` | `np.int8` | `Direction`: `LEFT=-1`, `NONE=0`, `RIGHT=1`. |
| `is_crouching` | Extra/opt-in | `(num_envs,)` | `np.bool_` | Normalized crouching state. |
| `is_swimming` | Extra/opt-in | `(num_envs,)` | `np.bool_` | Normalized swimming state. |
| `injury_timer` | Extra/opt-in | `(num_envs,)` | `np.int16` | Injury/invulnerability countdown in game-timer ticks. |
| `star_timer` | Extra/opt-in | `(num_envs,)` | `np.int16` | Star-power countdown in game-timer ticks. |
| `game_mode` | Extra/opt-in | `(num_envs,)` | `np.int8` | `GameMode`: `UNKNOWN=-1`, `TITLE=0`, `GAMEPLAY=1`, `VICTORY=2`, `GAME_OVER=3`. |
| `player_task` | Extra/opt-in | `(num_envs,)` | `np.int8` | `PlayerTask`: `UNKNOWN=-1`, `ENTRANCE_TIMER_SETUP=0`, `VINE_AUTO_CLIMB=1`, `VERTICAL_PIPE_ENTRY=2`, `SIDE_PIPE_ENTRY=3`, `FLAGPOLE_SLIDE=4`, `LEVEL_END=5`, `LOSE_LIFE=6`, `PLAYER_ENTRANCE=7`, `PLAYER_CONTROL=8`, `CHANGE_SIZE=9`, `INJURY_BLINK=10`, `PLAYER_DEATH=11`, `FIRE_FLOWER_TRANSFORM=12`. |
| `enemy_active` | Extra/opt-in | `(num_envs, 6)` | `np.bool_` | Normalized active mask for the six enemy/object slots. |
| `enemy_type_id` | Extra/opt-in | `(num_envs, 6)` | `np.int16` | Stable SMB object-category ID; inactive slots are `-1`. |
| `enemy_x_pos` | Extra/opt-in | `(num_envs, 6)` | `np.int32` | Combined horizontal world positions; inactive slots are `-1`. |
| `enemy_y_pos` | Extra/opt-in | `(num_envs, 6)` | `np.int32` | Combined vertical positions; inactive slots are `-1`. |
| `enemy_x_velocity` | Extra/opt-in | `(num_envs, 6)` | `np.int16` | Signed horizontal velocities; inactive slots are `0`. |
| `enemy_y_velocity` | Extra/opt-in | `(num_envs, 6)` | `np.int16` | Signed vertical velocities; inactive slots are `0`. |
| `enemy_facing` | Extra/opt-in | `(num_envs, 6)` | `np.int8` | Normalized `Direction`; inactive slots are `0` (`NONE`). |
| `area_pointer` | Extra/opt-in | `(num_envs,)` | `np.int16` | Current SMB area-data pointer for routes that reuse coordinates. |
| `loop_command_active` | Extra/opt-in | `(num_envs,)` | `np.bool_` | Whether SMB's castle loop command is active. |
| `loop_correct_count` | Extra/opt-in | `(num_envs,)` | `np.int16` | Accepted steps in the active castle-loop route. |
| `loop_pass_count` | Extra/opt-in | `(num_envs,)` | `np.int16` | Completed castle-loop passes. |

The environment may also add lifecycle metadata independently of selected
game-state variables:

| Key | When present | Meaning |
| --- | --- | --- |
| `state_index` | Reset lanes | Active state-catalog index. |
| `start_source` | Reset lanes | `int8` source code: `0` for an environment state, `1` for a snapshot. |
| `terminated` | Terminated lanes | The lane reached a native game terminal state. |
| `truncated` | Truncated lanes | The lane reached an external episode limit. |
| `_<key>` | With each emitted key | Gymnasium mask identifying lanes for which that key is valid. |

Returned game-state arrays are owned copies and cannot be changed by later
steps. Unknown categorical values become `UNKNOWN = -1`. Call `env.ram()` for
an immutable owned `(num_envs, 2048)` `uint8` CPU RAM snapshot when unprocessed
state is required; RAM addresses are not part of the semantic info contract.

## Playback

Install a system SDL2 runtime before opening the player. On Apple silicon with
Homebrew, `brew install sdl2-compat` provides the SDL2-compatible library. On
Debian/Ubuntu, use `sudo apt-get install libsdl2-2.0-0`; other distributions
provide their own packages. See [SDL2 installation](https://wiki.libsdl.org/SDL2/Installation).
A graphical desktop session is required; Python API rollouts do not need SDL2.

Use the arrow keys or `A`/`D` to move, `X`/`J`/Space to jump,
`Z`/`K`/Shift to run, and Escape to quit.

If `smb-turbo` is not found after `uv tool install`, run `uv tool update-shell`
and open a new terminal, or launch it with `uv tool run --from
env-supermariobrosnes-turbo-emu smb-turbo play`.

`smb-turbo play` without a state starts from `Level1-1`; pass an exact state
identifier to start elsewhere. Packaged identifiers include canonical names
such as `Level1-1` and variants such as `Level2-1-clouds-easy`. Shorthand and
case normalization are intentionally unsupported.

Playback is manual unless a compatible state-keyed action-run policy exists
below `runs/`. As gameplay enters another canonical level, playback selects
that level's matching policy when available. Historical discovery prefers
`runs/<State>-beam/` over `runs/<State>-jerk/`; these action-run policies require
no neural-network framework.

Playback defaults to 30 FPS. Pass `--fps max` (or the legacy `--fpx max` alias)
for uncapped playback. Policy playback defaults to `--view raw`; use
`--view preprocessed` to display the transformed policy observation. The
checkout-compatible entry point is `uv run python play.py`.

GradLab models use GradLab's interactive player. Each documented GradLab train
command prints the matching version-pinned playback command for its model.

## Standalone Level1-1 PPO

Use a release build from this checkout for the inclusive reset option, and
import your ROM first. These commands build the extension and add PyTorch
only for the training and evaluation runs.

```bash
uv run --extra dev maturin develop --release
uv run --no-sync --with torch==2.13.0 python train.py
uv run --no-sync --with torch==2.13.0 python train.py --eval --seed 42
uv run --no-sync --with torch==2.13.0 python train.py --eval --sample --repeats 10 --seed 42
```

With PyTorch already installed, use `python train.py` directly. Pass
`--rom PATH` for an explicit ROM. Use `--policy PATH` to change the output
or evaluation file. Training starts from scratch and overwrites
`runs/level1-1.pt` by default. This is a PyTorch state dictionary for this
script. Checkpoints from the previous three-convolution Nature CNN
require that version of the script. The installed package has no training command.

The feed-forward CNN uses two 32-channel convolutions and a 256-unit
hidden layer shared by the value estimate and seven action logits. It
keeps no memory between decisions beyond the frame stack.
Every four frames PPO samples from the entire `basic` table. The
only input is a stack of four HUD-masked 84×84 grayscale observations.
There is no max-pooling, sticky action, replay, SIL, demonstration or
snapshot. Each training reset samples zero through 30 raw NOOPs uniformly.

The Level1-1 task rewards new maximum scroll minus 0.001 per step and 25 per
life lost. A life loss fails, a level change without life loss clears, and
300 stalled steps or 4,500 total steps time out. Only reward and episode
accounting use game signals.

The default schedule uses **274,432 training decisions**. Each PPO update
uses 128 decisions per lane and five epochs. The trainer batches emulator
steps, resets only finished lanes within a rollout and uses CUDA graphs
when available. Each phase keeps the weights and restarts Adam and the
environments. Fixed phase lengths reserve the final 53,248 decisions for
reducing policy entropy. The initial action-head gain is 0.01.

| Phase | Lanes | Decisions | Learning rate | PPO clip | Entropy coefficient |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exploration | 16 | 122,880 | 0.0004 | 0.20 | 0.003 |
| Refinement | 32 | 98,304 | 0.00015 | 0.14 | -0.1 |
| Final training | 32 | 53,248 | 0.00008 | 0.12 | -3.0 |

Exploration divides rewards by 25 and uses a discount of 0.94. Later
phases divide by 60 and use 0.975. Negative entropy coefficients encourage
more decisive policies. All seven actions remain available at each decision.

`--steps` caps training at the last complete rollout that fits. The script
saves weights after each phase, including a shortened phase, then checks
the frozen network greedily on all 31 delays. The rolling training score
spans changing policies. Evaluation decisions are counted separately.
Frame counts include reset NOOPs. The default seed is 17. The script
requests deterministic cuDNN convolutions for repeatability on the same
hardware and software. Other seeds, devices or library versions can
produce different policies and clear rates.

Optional `--polish N` adds a fourth phase with 32 lanes, learning rate
0.00002, clip 0.1 and entropy coefficient -0.75. Each update adds 4,096
decisions. Up to 30 extra updates fit below 400,000 training decisions.
If you also specify `--steps`, it must accommodate the full schedule
including those updates.

Use `--eval` to measure a frozen policy
across all 31 distinct delays. Evaluation chooses the highest logit unless
`--sample` is set. `--repeats` controls episodes per delay. Repeating greedy
play on a deterministic start adds no new starting conditions.

To test recovery from control errors, run
`python train.py --eval --sample --action-error 0.01 --repeats 20`.
This evaluates 620 episodes. After the policy chooses an action, each
decision independently has a 1% chance of executing a uniformly chosen
alternative from the other six basic actions for the usual four frames.
The evaluation reports the number of substitutions. The default is zero.

### Adaptive clean PPO

`--adaptive` starts from scratch, defaults to seed 41 and saves the final
checkpoint to `runs/level1-1-adaptive-v6-<seed>.pt`. To play an older
checkpoint, pass its path explicitly with `--policy`. Training samples at
temperature 1. The checkpoint stores a fixed inference temperature of
0.01. No temperature search runs during training or evaluation.

The following Bash example trains 128 independent policies and evaluates
each greedily and with 40 sampled episodes per reset delay.

```bash
for seed in {41..168}; do
    python train.py --adaptive --seed "$seed"
    policy="runs/level1-1-adaptive-v6-$seed.pt"
    python train.py --eval --policy "$policy" --seed 62410837
    python train.py --eval --policy "$policy" --sample --seed 62410837 --repeats 40
done
```

The adaptive CNN scales each pixel as `(x - 128) / 32`. The inputs, task,
action space, reward scaling and discounts otherwise follow clean PPO.

1. Explore with 16 lanes until eight clears in the most recent 100
   training episodes or 212,992 decisions, whichever comes first.
2. Refine with 32 lanes, learning rate 0.0002, clip 0.15 and entropy
   coefficient −0.085. With 48–59 recent clears, check the policy every
   second update. From 60 clears, check every update. Before the first
   check, recover if the recent clear count has never reached eight
   after 32 refinement updates, or if it stays at zero for 32 updates.
   From update 48, also recover if that count falls below 16 before
   the first check. After checks begin, recover after eight consecutive
   updates with fewer than 24 recent clears. When refinement stalls
   after reaching eight recent clears, restore the weights from the
   first update with its highest recent clear count before recovery.
3. After 12 unsuccessful greedy checks, retry once with 16 lanes,
   learning rate 0.00005, clip 0.15 and entropy coefficient −0.12.
   Switch to recovery after 98,304 retry decisions, or from 49,152
   decisions onward if the recent clear count drops below 16. After a
   failed retry, restore the best refinement weights as in step 2.
4. Recover with 16 lanes. Encourage exploration with learning rate
   0.0004, clip 0.2 and entropy coefficient +0.01 until 16 recent clears
   or 65,536 decisions. Then return to the refinement settings from
   step 2 with 16 lanes. Repeat recovery if this refinement stays below
   16 recent clears for 64 consecutive updates. Shorten this patience to
   24 updates once the current refinement reaches 32 recent clears.
5. If greedy play succeeds but an alternative action check fails, switch
   directly to smaller PPO updates. Use 16 lanes, learning rate 0.00002,
   clip 0.15 and entropy coefficient −0.15. Check every 8,192 decisions
   from 16 recent clears. If stabilization exhausts the budget, keep
   the last weights that cleared all greedy checks.

Each phase starts with fresh Adam state, online rollouts and a new
window of up to 100 training episodes. Only CNN weights carry over.
Both retry and
recovery require at least 16,384 remaining decisions to start. During
retry, check greedy play every second update from 32 recent clears.
After recovery, resume checks every second update from 48 recent
clears. A successful check ends training immediately.

Each check first plays greedily across all 31 reset delays, stopping
at the first failure. The next check tries the last failed delay in
the first group. If all delays clear, it tests each decision where
the top two unscaled action logits differed by at most 0.08. At T=0.01
this means the second action has at least `exp(-8)` times the probability
of the top action. Each test resets to the same start, plays greedily
up to that decision, takes the network's second choice once, then
returns to greedy play. On that new path, record later decisions where
the sum of the two logit gaps is at most 0.08. If all single alternatives
clear, test each recorded pair from a fresh reset, choosing the runner-up
at both decisions. The tests use no emulator snapshots. Their transitions
never enter PPO. These checks cannot guarantee sampled performance. The deployed
policy uses the original seven logits and the saved temperature.

The adaptive budget is the smaller of `--steps` and 699,999. The printed
`total` includes PPO decisions and all internal checks, including padding.
The final frozen evaluations use additional decisions counted separately.
If the budget runs out before a successful check, the script saves the
last greedy success during stabilization or the latest weights otherwise.
It reports `passed=False`. This flag describes the checks
during training. The frozen policy may still clear every delay. Evaluate
both greedy and sampled play separately. The adaptive schedule cannot be
combined with `--noisy` or `--polish`.

#### Check a frozen policy before using it

```bash
python train.py --eval --verify --policy "$policy" --seed 62410837
```

This optional evaluation exits successfully only if greedy play clears
all 31 delays and the lower bound on clearing **an entire panel** of
40 independent sampled episodes per delay is at least 98%. It accepts
adaptive checkpoints at the saved temperature of 0.01. It never trains,
edits the file or retries a seed. Verification uses additional evaluation
decisions outside the training budget.

The first batch plays greedily. Later batches start fresh episodes
and follow high-probability action prefixes suggested by the network.
Each new branch first differs from its parent at one decision. For
each distinct completed trajectory, multiply the probabilities of its
actions, including any forced prefix. Sum the winning paths for a lower
bound at each delay. Subtract the losing paths from one for an upper
bound. Multiply the 31 bounds and raise the product to the 40th power
to get `panel_lower` and `panel_upper`. The search runs for at most 16
batches of 31. Unexplored paths and branches below a probability of
`1e-9` contribute nothing to the lower bound. If the interval still
straddles 98%, the command returns a nonzero exit status.

These numerical bounds assume the same deterministic emulator dynamics
for each no-op delay, fixed policy probabilities, and independent
categorical draws. They describe the evaluated inference configuration.
Different numerical backends or batch sizes can change close decisions.
They exclude action faults and say nothing about how often a new training
seed will converge. Report the fraction of all training seeds that qualify
separately. Use the ordinary greedy and sampled evaluations for measured
clear rates.

#### Shared sampling temperature

The adaptive file stores one unscaled PyTorch state dictionary under
`model`, an `adaptive` flag for pixel normalization and a `temperature`
of 0.01. For separate calibration experiments, the optional `--tune`
command reads the listed adaptive checkpoints and tries 1, 0.3, 0.1,
0.03, 0.01, 0.003, 0.001, 0.0003,
0.0001, 0.00003 and 0.00001 in descending order. Each candidate gets
the same reset seeds and sampling stream per checkpoint. A single failure
rejects it immediately. The first candidate to clear every episode on
every checkpoint is saved in each file in place. If no candidate passes,
the files stay unchanged. No optimizer runs during tuning.

Tuning defaults to 40 episodes per delay, with one vector lane per episode.
Use a different seed for final evaluation. Adaptive sampling with up to 40
repeats and no action errors uses the same balanced vector evaluator. Each
lane contributes only its first episode. The `zero` count covers starts
with no reset NOOPs.

Sampling divides only the seven actor logits by the saved temperature.
Use `--eval --sample --temperature 1` for the native policy, or pass
`temperature=1` to `policy` to obtain the original distribution for
distillation. Overrides never modify the checkpoint. Greedy evaluation
uses the original ranking. A very small temperature can make sampled
play effectively deterministic. The loader also accepts the prior adaptive
`log_gain` format and plain fixed-schedule state dictionaries.

### Experimental training with action errors

Use `python train.py --noisy` to train from scratch and save to
`runs/level1-1-noisy.pt`. The default clean checkpoint stays intact.
This option trains for **397,312 decisions**. It keeps the same CNN,
observations, action table, episode rules and evaluation criteria.
The emulator executes a random alternative on the specified fraction
of decisions. PPO computes the likelihood of the original sampled command.

| Phase | Lanes | Decisions | Error probability | Learning rate | PPO clip | Entropy coefficient | Epochs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 122,880 | 0 | 0.0004 | 0.20 | 0.003 | 5 |
| 2 | 32 | 32,768 | 0 | 0.00015 | 0.14 | -0.1 | 5 |
| 3 | 16 | 147,456 | 1.5% | 0.00016 | 0.15 | -0.04 | 5 |
| 4 | 16 | 57,344 | 1.6% | 0.0001 | 0.12 | -0.15 | 6 |
| 5 | 32 | 36,864 | 1% | 0.00008 | 0.12 | -2.0 on progress, 0.025 otherwise | 10 |

Phase 4 subtracts an extra 100 from the training reward on an unsuccessful
episode end, divides rewards by 80 and uses a discount of 0.985. Other
phases use the default exploration or later reward scaling and discount.
The last phase encourages exploration on transitions with no new progress.
The noisy schedule does not support `--polish`.

During evaluation, `--noisy` selects the checkpoint. Only `--action-error`
introduces errors. Use the same seed and repeat count for comparisons.

```sh
python train.py --noisy --eval
python train.py --noisy --eval --sample --repeats 20
python train.py --noisy --eval --sample --repeats 20 --action-error 0.01
```

## GradLab training

These commands pin the published `gradlab==0.2.4` tool, which requires Python 3.14
and installs its own `env-supermariobrosnes-turbo-emu==0.7.4`. Installing this
package separately does not change that training environment.

Run either recipe with your local ROM.

```bash
# Short PPO demonstration
uvx --python 3.14 gradlab@0.2.4 train SuperMarioBros-Nes-v0/Level1-1/turbo-demo --rom-path /absolute/path/to/SuperMarioBros.nes --no-wandb --set train.backend.config.device=auto

# Go-Explore trajectory discovery capped at 20 million transitions
uvx --python 3.14 gradlab@0.2.4 train SuperMarioBros-Nes-v0/Level1-1/go-explore-20m --rom-path /absolute/path/to/SuperMarioBros.nes --no-wandb
```

The commands use `--no-wandb` to keep metrics and checkpoints local;
these recipes disable checkpoint evaluation. The PPO command uses
`--set train.backend.config.device=auto` to select CUDA, MPS, or CPU as available.
The output root is `~/.config/gradlab/runs`, or `$XDG_CONFIG_HOME/gradlab/runs` when set;
pass `--runs-dir /absolute/output/directory` to choose another location. Each
run contains `final_model.zip`, model and recipe sidecars, and a local training
receipt. Keep these files together for playback. The version-pinned `play it:`
command printed after training starts GradLab's local web player.

GradLab 0.2.4 supports playback from its installed wheel without a source
checkout. This package's `smb-turbo play` uses a different action-run format;
use the printed GradLab command for PPO and Go-Explore models.

The PPO demo requests up to 98,304 transitions; Go-Explore requests up to
20 million. Both honor their configured stopping conditions.
Runtime depends on hardware, and neither recipe guarantees a level clear.
For a finite integration check, append `--set train.timesteps=4096 --no-tui`
to either training command. This changes the recipe and verifies only a
short training/export path, not the full recipe's result. Local training cannot
establish GradLab Acceptance or Promotion.

## Profiling

The opt-in native profiler is disabled by default. Call `enable_profiler()` to
start collecting native stage timings, `profiler_snapshot(top_n=64)` to return
the current JSON-compatible report as a dictionary, `reset_profiler()` to clear
it, and `disable_profiler()` to stop collection. Profiling is a diagnostic aid;
throughput claims use the reproducible workloads in [BENCHMARKS.md](BENCHMARKS.md).
