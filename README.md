<p align="center">
  <img src="https://raw.githubusercontent.com/tsilva/env-SuperMarioBrosNes-turbo-emu/main/logo.png" alt="SuperMarioBrosNes-turbo logo" width="240" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🍄 More Mario rollouts. Less waiting ⚡</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/actions/workflows/ci.yml"><img src="https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status" /></a>
  <a href="https://pypi.org/project/env-supermariobrosnes-turbo-emu/"><img src="https://img.shields.io/pypi/v/env-supermariobrosnes-turbo-emu" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/env-supermariobrosnes-turbo-emu/"><img src="https://img.shields.io/badge/python-%E2%89%A53.9-blue" alt="Python 3.9 or newer" /></a>
  <a href="https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/env-supermariobrosnes-turbo-emu" alt="MIT license" /></a>
</p>

SuperMarioBrosNes-turbo runs parallel Super Mario Bros NES environments for
reinforcement learning. Its deterministic Gymnasium vector API batches emulation
and image preprocessing and supports selective resets and emulator snapshots.

## Performance

At 32 environments on a Ryzen 5 7600X, **v0.7.10 delivered 19.39× the step
throughput with frame max pooling off and 13.07× with pooling on** compared
with Stable Retro 1.0.1 under matched TurboBench settings.
[Full results and reproduction commands](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/BENCHMARKS.md).

![Side-by-side TurboBench replay of Stable Retro 1.0.1 and Mario Turbo 0.7.10](https://raw.githubusercontent.com/tsilva/env-SuperMarioBrosNes-turbo-emu/main/media/mario-promo/mario-v0.7.10-vs-stable-retro.gif?layout=wide)

*TurboBench replays the same actions on both emulators. The animation uses the
measured 17.99× speedup for one environment with max pooling off.*

## Quick start

Prebuilt wheels support Python 3.9 or newer on Apple-silicon macOS 14 or newer
and x86-64 Linux with glibc 2.28 or newer. Install with [uv](https://docs.astral.sh/uv/)
and supply your own ROM.

```bash
uv tool install env-supermariobrosnes-turbo-emu
smb-turbo play --rom /absolute/path/to/SuperMarioBros.nes
```

Level 1-1 opens in a window. The player requires a discoverable SDL2 runtime.
[SDL2 setup and controls](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/API.md#playback).

## Use from Python

Add the package to your project with `uv add env-supermariobrosnes-turbo-emu`.

```python
import gymnasium as gym

from env_supermariobrosnes_turbo_emu import Actions, action_batch

env = gym.make_vec(
    "env_supermariobrosnes_turbo_emu:EnvSuperMarioBrosNesTurboEmu-v0",
    game="SuperMarioBros-Nes-v0",
    state="Level1-1",
    rom_path="/absolute/path/to/SuperMarioBros.nes",
    num_envs=16,
    use_restricted_actions=Actions.ALL,
)

try:
    observations, infos = env.reset(seed=123)
    observations, rewards, terminated, truncated, infos = env.step(
        action_batch("right", env.num_envs)
    )
finally:
    env.close()
```

For libraries and tutorials that expect one environment, `gym.make` on the same
ID returns a standard `gymnasium.Env` that passes `check_env`.
[Single-environment details](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/API.md#single-environment).

Turbo supports one-player Super Mario Bros on mapper 0/NROM, with image
observations and separately accessible CPU RAM.

- [API reference for actions, observations, states, and snapshots](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/API.md)
- [Train and play back PPO or Go-Explore runs with GradLab](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/API.md#gradlab-training)
- [Run parity checks against Stable Retro](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/CONTRIBUTING.md#parity-checks)
- [Native architecture](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/ARCHITECTURE.md) and [contributing](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/CONTRIBUTING.md)

## License

[MIT License](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/LICENSE).
See [NOTICE.md](https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/NOTICE.md)
for third-party names, marks, and user-supplied content.
