# Same-provider paired timing with TurboBench

Use the release parity workflow's pinned TurboBench version or a reviewed exact version with the required interfaces. Record its version and hash. For every committed candidate, run the full environment replay suite using
a reviewed TurboBench build that lists `--jobs` and `--fail-fast` in
`turbobench parity --help`. If the release pin lacks these flags, use the
reviewed TurboBench checkout in an isolated tool environment and invoke
`PYTHONPATH="$TURBOBENCH_CHECKOUT/src" python -m turbobench` in place of
`turbobench`. Record the harness source hash from the receipt.

```sh
turbobench parity full \
  --profiles tests/fixtures/level-clear-replays/parity-profiles.json \
  --candidate "env-supermariobrosnes-turbo-emu@artifact:$CANDIDATE_WHEEL" \
  --python "$PARITY_PYTHON" --jobs 6 --fail-fast --output "$REPLAY_RECEIPT"
turbobench verify-parity "$REPLAY_RECEIPT"
```

Six jobs is the Beast-3 starting point. Use a smaller count when CPU headroom
or memory is limited. Keep parity and timing disjoint on the reserved host.
Record parity wall time, worker count, and receipt. Require 32 completed,
passing cases. For a failed case, inspect its partial trace for the earliest
mismatch and use exhaustive mode when you need PNG frame comparisons.

Run the canonical parity command on the final built artifact.

```sh
make parity-release PARITY_WHEEL="$CANDIDATE_WHEEL" PARITY_OUTPUT="$PARITY_RECEIPT"
```

The existing release procedure separately requires `verify-parity --require-canonical --require-provider env-supermariobrosnes-turbo-emu` on its exact release artifact. Preserve the immutable canonical profile. A recipe that enables pooling needs its own exact same-provider replay and throughput evidence.

For timing, independently install the two exact builds with the same dependencies and build settings. Use fresh environments and reset seeds for each repetition. Time the public vector `step()` and required selective resets using identical precomputed inputs. Keep initial setup, trace hashing, profiling, and action generation outside the timed interval. Include rendering in the timing workload only when the recipe requests it. Record both observation and native-render settings.

Use one unmeasured warmup pair, then run alternating candidate/parent and parent/candidate invocations. Each invocation has three SPS repetitions. Use up to three measured pairs for routine screening. Use seven pairs for confirmation of the final result and for contract-sensitive changes. Run a fresh full comparison of the stack against the original baseline.

In the pinned TurboBench Python environment, call `turbobench.stats.paired_statistics` with the measured pairs. Each record supplies `left_sps` for the candidate and `right_sps` for the baseline, in that orientation even on baseline-first pairs. Each value is the list of three repetitions. Use `require_official_design=False` for screening and the default for seven-pair confirmation. Save the raw pairs, recorded run order, median ratio, bootstrap 95% interval, and outcome. Treat a short screen as provisional and use the full comparison when the signal is uncertain. These are campaign results using TurboBench statistics. The canonical package-comparison and publication workflows retain their own gates.

## Pre-tag release-wheel gate

1. When release staging is authorized, prepare the final version metadata, check the locks, and commit without creating a tag. Follow the [build-release skill](../../mario-emu_build-release/SKILL.md) for publication. The existing release workflow validates commits on remote `main`. Once the intended commit is there, dispatch validation only.

   ```sh
   python3 .agents/skills/mario-emu_build-release/scripts/release_build.py bump-version --to "$VERSION" --write
   UV_CONFIG_FILE="$PWD/uv-tool.toml" uv lock --check
   cargo metadata --locked --no-deps >/dev/null
   # Commit the staged release metadata and sync the authorized candidate to main.
   python3 scripts/release.py --validate
   ```

2. Record the requested source SHA and Actions run ID. Verify the build jobs checked out that SHA. Download the audited `release-v$VERSION` bundle and match the benchmark-platform wheel in `primary/` to the digest from the audit job. On Beast-3, use the Linux x86-64 manylinux wheel. Use the exact published predecessor wheel for the same platform as the timing baseline. Record the digest on both sides. Local builds can qualify research candidates. Release qualification requires the GitHub-built artifact.
3. Before timing, verify the canonical release receipt, run all 32 TurboBench replays on the GitHub-built benchmark wheel in each pooling mode, and compare the frozen workload traces exactly against the published baseline. Then run seven paired measurements per mode on the reserved host. Match pooling, all other workload settings, and dependencies between candidate and baseline. Record both throughput ratios, their 95% confidence intervals, and the decision. Set regression tolerances before measurement. Reject a slowdown outside tolerance, and leave an inconclusive release untagged.
4. With passing evidence and publication authorization, tag the exact validated commit through the release operator. It reuses the already-staged untagged version. A different commit or version requires fresh validation and timing. After publishing, check the wheel digest against the measured artifact. If the digest differs, repeat parity and both timing comparisons on the published wheel.
