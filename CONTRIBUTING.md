# Contributing

Thank you for helping improve env-SuperMarioBrosNes-turbo-emu. Contributions should
stay within the documented mapper 0/NROM scope and preserve the public
Gymnasium, determinism, state, and performance contracts in `SPECS.md`.

Participation is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Development setup

Install [uv](https://docs.astral.sh/uv/) and a Rust toolchain. The Hugging Face and wheel-building tools require Python 3.11 or later.

For the full development environment, run:

```bash
git clone https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu.git
cd env-SuperMarioBrosNes-turbo-emu
uv sync --frozen --extra dev --group dev --python 3.14
uv run maturin develop --release
```

The default test suite does not require a ROM:

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
make test
```

## Parity checks

Changes to emulation, states, rewards, termination, actions, or preprocessing
must pass the World 1 parity check.

Run these commands from the repository root. Set `RETRO_DATA_PATH` to an import
root containing `stable/SuperMarioBros-Nes-v0/rom.nes`, or point
`TURBOBENCH_ROM_PATH` to the imported `rom.nes`. The Makefile runs the pinned
published TurboBench through `uvx` and uses the saved states in this checkout.
TurboBench builds checkout candidates in an isolated runtime and resolves PyPI
candidates there as well.

```bash
make parity                          # Quick World 1 check of the checkout
make parity-replay                   # Replay the Level 1-1 clear
make parity-replay PARITY_PROFILE=full  # Replay all 32 level clears
make parity PARITY_VERSION=latest    # Check the latest eligible PyPI version
```

Set `PARITY_VERSION` to an exact PyPI version to check it with either target.
Checkout checks include tracked edits and nonignored untracked source.
Set `PARITY_OUTPUT` to keep the diagnostic receipt at a specific external path.
The [level-clear corpus](tests/fixtures/level-clear-replays/README.md) also has
same-provider tests with pooling on and off.

For release certification, run the full World 1 profile against the exact
final wheel. The Makefile also verifies the receipt against the release gate.

```bash
make parity-release \
  PARITY_WHEEL=/absolute/path/to/final.whl \
  PARITY_OUTPUT=/external/evidence/receipt
```

Never commit or attach ROMs. Report only the canonical ROM SHA-256 documented
in the README, and keep provenance receipts outside the repository.

CI fails if any tracked file, built distribution, or uploaded evidence contains
ROM content, even renamed, header-less, or inside an archive. Run the same
check locally before pushing or publishing:

```bash
python scripts/check_no_rom_content.py --git-tracked .
python scripts/check_no_rom_content.py /path/to/evidence
```

## Pull requests

- Open an issue first for public API, scope, saved-state, determinism, or
  performance-contract changes.
- Keep changes focused and add regression tests for observable behavior.
- Update public documentation when behavior changes; release history lives in GitHub Releases.
- Describe validation, compatibility effects, and any benchmark evidence in
  the pull request template.
- Do not add ROMs, extracted game assets, proprietary firmware, secrets,
  generated run directories, or benchmark artifacts containing private host
  data.

Performance changes must use the repository benchmark workflow. Do not publish
speed claims from unmatched workloads, busy-host runs, or results that skipped
the required correctness checks.

## Third-party content

Only contribute code and assets you are authorized to redistribute. Gameplay
captures, logos, packaged states, names, and marks require separate rights
review and are not granted rights by the MIT license. See [NOTICE.md](NOTICE.md).

## Dependency updates

The patch auto-merge workflow requires both the PR author and event sender to be
Dependabot. Maintainer-prepared updates retain the normal CI checks and require
a manual merge. Dependency versions remain subject to the 24-hour release-age
policy.

Keep the security constraints in `pyproject.toml` and `uv-tool.toml` aligned.
Constraints retain the unaffected `filelock==3.20.3` fallback for Python 3.10
and require patched `filelock>=4.2.1` on Python 3.11 or newer. The full development
tools require Python 3.11 or later; package runtime support still starts at Python 3.9. Certifi must be at least `2026.10.19` on Python 3.10 or newer.
Regenerate the targeted lock entries only after every required distribution
has aged seven full days from its actual upload time. Keep the universal
dependency audit enabled and do not add advisory ignores or cooldown exemptions
to make an update pass. Run `tests/test_dependency_security.py` against the
resulting lock before considering the update ready.
