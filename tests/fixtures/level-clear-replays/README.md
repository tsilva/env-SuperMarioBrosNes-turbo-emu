# Mario level-clear replays

One controller program clears each packaged level from `Level1-1` through
`Level8-4`. Programs stop at the first transition to the expected next level.
The final castle ends at the game-complete event (game mode `2` in Level 8-4).
All clears preserve the initial life count.

Each `Level*.zip` contains an `action_program.json` in GradLab Go-Explore's
ActionProgram v2 format. The `action_runs` entries are pairs of action-table
indices and counts of environment steps. `initial_seed` belongs to the replay
reset. Each environment step advances up to four NES frames. Replay the stored
runs through their declared end. The program's fallback action is outside the
recorded clear.

The manifest binds the ROM and packaged state hashes, controller buttons,
preprocessing settings, archive hashes, source policy hashes, and the expected
trace fingerprints. The fingerprints cover initial and stepped policy
observations and CPU RAM, plus exact rewards, flags, and selected game signals.
Observations have separate hashes with pooling on and off. Both settings share
the same expected RAM and transition fingerprints. The observation and transition
hashes come from the Turbo emulator baseline. TurboBench verified every RAM
trace against the Stable Retro wheel identified by `ram_reference`.

Of the first 31 clears, 29 came from Go-Explore and two came from beam search.
The beam-search routes clear Levels 1-2 and 4-2 without using a warp zone.
The Level 8-4 actions were captured from the published GradLab specialist and
verified by replaying the stored inputs from a fresh reset. The fixtures contain
controller actions and metadata. The replay check needs the imported canonical
ROM and the environment package, and runs on CPU.

```sh
python -m pytest -q tests/test_level_clear_replays.py
```

Run either replay suite from the repository root. The Makefile uses the
published TurboBench through `uvx`.

```sh
make parity-replay
make parity-replay PARITY_PROFILE=full
```

Both commands test the current checkout. Set `PARITY_VERSION` to check a
published package against the same recorded inputs. See the [parity
instructions](../../../CONTRIBUTING.md#parity-checks) for ROM discovery,
receipt output, and exact-wheel release certification.
