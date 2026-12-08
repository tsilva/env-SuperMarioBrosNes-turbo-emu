---
name: mario-emu_autoresearch-speed
description: Run a Mario emulator speed autoresearch campaign with TurboBench parity, exact-commit paired measurements on a reserved host, and a branch of verified gains. Use for iterative improvements to stepping or training throughput.
---

# Autoresearch stepping throughput

Read [the repository specs](../../../SPECS.md) and [contributor checks](../../../CONTRIBUTING.md). Improve the public vector `step()` workload while preserving emulator behavior and the training recipe. Use the user's target and authorized machine window. The inherited default for an unspecified improvement round is a 1.10× cumulative speedup.

## Set up the campaign

- For a new campaign, record the starting commit and target. On a continuation, recover that same baseline and the last accepted commit from the ledger. Keep an authorized campaign branch in a dedicated worktree and preserve the user's checkout. Make each candidate a commit based on the last accepted tip. Fast-forward the campaign branch on acceptance and retain rejected trials by commit and evidence on separate local refs.
- Freeze the performance workload before the first candidate. Record the recipe and exact package, toolchain, TurboBench, and runtime identities. Pin the ROM fingerprint, start states, per-lane seeds and actions, lane and thread counts, pooling, frame skip and stack, preprocessing, outputs, and selective reset behavior. Use a fixed representative replay of policy actions when available. Precompute inputs outside the timer. Measure learner throughput separately when the goal is faster experiments.
- For Beast-3, follow the repository's managed SSH policy and use the existing host-local canonical game assets. Confirm the machine is reserved for the campaign. Take an exclusive campaign lock and check CPU load, active jobs, and GPU activity before and during measurements. Use TurboBench's normal load gate as an additional check. Pause on contention and repeat invalidated pairs. Keep the ROM on the host. Store the ledger and evidence outside tracked source, using the repository's private evidence policy for local records.

## Check behavior before timing

1. Profile the representative workload and commit one hypothesis at a time. Build the exact candidate wheel.
2. Run the full 32-level TurboBench replay suite against pinned Stable Retro on every candidate wheel. Use parallel cases with fail-fast, following [the replay commands](references/paired-measurements.md). Fix and recommit a mismatch if the candidate is still promising, then rerun the full suite. Otherwise keep the campaign tip at the last accepted commit.
3. After the suite passes, run the affected Rust and Python tests with the canonical ROM available. Treat skipped required ROM tests as missing evidence. Replay the campaign workload on the last accepted and candidate builds and compare results exactly. Use the [recorded level clears](../../../tests/fixtures/level-clear-replays/README.md) for sustained gameplay without model inference. Include the affected branches that the canonical profile leaves out. For pooling, enable it and exercise termination on each subframe at frame skip 4, selective resets, and snapshot continuation. Check observation bytes and the affected RAM, rewards, flags, and infos. For core fast paths, also compare against the interpreter. Stop the candidate on any mismatch.

## Measure and decide

- Use TurboBench for the canonical checks and paired statistics. Its stock comparison command requires different providers, and `supermario/world1-v1` uses pooling off. For same-provider timing on the frozen recipe, reuse a verified replay harness or prepare a narrow adapter that drives the two exact artifacts in separate runtimes. Keep this adapter and its configuration fixed across candidates. See [paired measurements](references/paired-measurements.md) for the sampling and TurboBench statistics interface.
- After parity passes and replay workers exit, screen each candidate with a short paired measurement against the last accepted commit. Accept a change only when exact checks pass and valid paired timing supports a gain. Repeat the timing if the screen is inconclusive. Record mechanism, parent and candidate hashes, tool and workload hashes, parity receipts, measured ratios, confidence interval, and decision. Avoid workload changes, stale outputs, and benchmark shortcuts that take advantage of synchronized lanes or fixed actions.
- At the target, confirm the accumulated stack against the original baseline with the full paired design and every seed in the frozen workload. Before tagging a release, run the [pre-tag release-wheel gate](references/paired-measurements.md#pre-tag-release-wheel-gate). Benchmark the exact GitHub-built candidate wheel against the published baseline with max pooling on and off. Require exact replay parity in both modes, a confirmed gain in the target mode, and no material regression in either mode.
- Close only after the comparison reaches the requested target, or report the verified gain and the concrete reason work stopped. Report public environment SPS separately from total recipe SPS. Prepare a single PR with the accepted commits and evidence when requested, following repository approval and publication rules.
