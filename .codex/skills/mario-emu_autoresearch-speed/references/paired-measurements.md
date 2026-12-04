# Same-provider paired timing with TurboBench

Use the release parity workflow's pinned TurboBench version or a reviewed exact version with the required interfaces. Record its version and hash. The canonical parity command for a built artifact is:

```sh
make parity-release PARITY_WHEEL="$CANDIDATE_WHEEL" PARITY_OUTPUT="$PARITY_RECEIPT"
```

The existing release procedure separately requires `verify-parity --require-canonical --require-provider env-supermariobrosnes-turbo-emu` on its exact release artifact. Preserve the immutable canonical profile. A recipe that enables pooling needs its own exact same-provider replay and throughput evidence.

For timing, independently install the two exact builds with the same dependencies and build settings. Use fresh environments and reset seeds for each repetition. Time the public vector `step()` and required selective resets using identical precomputed inputs. Keep initial setup, trace hashing, profiling, and action generation outside the timed interval. Include rendering in the timing workload only when the recipe requests it. Record both observation and native-render settings.

Use one unmeasured warmup pair, then run alternating candidate/parent and parent/candidate invocations. Each invocation has three SPS repetitions. Use up to three measured pairs for routine screening. Use seven pairs for confirmation of the final result and for contract-sensitive changes. Run a fresh full comparison of the stack against the original baseline.

In the pinned TurboBench Python environment, call `turbobench.stats.paired_statistics` with the measured pairs. Each record supplies `left_sps` for the candidate and `right_sps` for the baseline, in that orientation even on baseline-first pairs. Each value is the list of three repetitions. Use `require_official_design=False` for screening and the default for seven-pair confirmation. Save the raw pairs, recorded run order, median ratio, bootstrap 95% interval, and outcome. Treat a short screen as provisional and use the full comparison when the signal is uncertain. These are campaign results using TurboBench statistics. The canonical package-comparison and publication workflows retain their own gates.
