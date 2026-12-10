# Benchmarks

The release comparison uses the published Mario wheel and Stable Retro 1.0.1
on an AMD Ryzen 5 7600X. The canonical release profile has frame max pooling
off. A companion profile measures the same workload with pooling on for both
emulators.

## Mario 0.7.10

| Max pooling | Envs | Mario steps/s | Stable Retro steps/s | Paired speedup | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 1 | 11,406 | 635 | 17.99× | 17.89–18.04× |
| Off | 16 | 57,876 | 3,363 | 17.02× | 17.00–17.38× |
| Off | 32 | 70,773 | 3,651 | 19.39× | 19.24–19.49× |
| On | 1 | 8,103 | 631 | 12.83× | 12.74–12.89× |
| On | 16 | 39,678 | 3,278 | 12.20× | 12.08–12.25× |
| On | 32 | 47,140 | 3,608 | 13.07× | 12.91–13.29× |

The speedup is the median of seven paired ratios per configuration. Each pair
used three repetitions of 256 vector steps per emulator, following one
untimed warmup pair. The 95% intervals come from a paired bootstrap. Correctness
checks passed at every measured environment count in both modes.

### Evidence and reproduction

Both runs used [TurboBench 2.0.13](https://pypi.org/project/turbobench-cli/2.0.13/),
Python 3.14, and the published
[Mario 0.7.10](https://pypi.org/project/env-supermariobrosnes-turbo-emu/0.7.10/)
and [Stable Retro 1.0.1](https://pypi.org/project/stable-retro/1.0.1/) wheels.
The host ran x86-64 Linux 7.0.0-44 on an AMD Ryzen 5 7600X with 6 cores and
12 threads. The provider runtimes used Gymnasium 1.2.2 and NumPy 2.4.2.

| Profile | Profile SHA-256 | Verified bundle ID |
| --- | --- | --- |
| `supermario/world1-v1` | `441e0d511a7a18be43a3e700c7abd66f68177a9be2ac9ec177e536fc4b104bd0` | `b017f564ab3a532817b8e0bf9e3561914a7efb18baa05bfd4c67d21d33ee81bb` |
| `supermario/world1-maxpool-v1` | `06317db32c4639f77ac077329ea57c3bfd27c89c2288e59deefa8b0390d73d9a` | `0b496b7a8029d9a805c688b162499c86071746d6e0c31276ce08f32e264219e6` |

These are first-party measurements. TurboBench verified both bundles. The
Linux wheel SHA-256 digests are
`f4fc31c3ef978ac07cfc59513dc2842e25e2c3489bcc7217d397f33c514196d7` for Mario
and `4451c5f8209dbdbf343d29ab028ec7d40d28b9c7459ac4e632be990bc2f1eac3` for
Stable Retro.

The canonical pooling-off bundle is published under the
[Hugging Face `v0.7.10` tag](https://huggingface.co/datasets/tsilva/env-supermariobrosnes-turbo-emu-benchmarks/tree/v0.7.10).
An anonymous download of the archived evidence passed TurboBench verification
for all 132 artifacts with the original bundle ID.
[Download the full archive](https://huggingface.co/datasets/tsilva/env-supermariobrosnes-turbo-emu-benchmarks/resolve/v0.7.10/bundles/v0.7.10/vs-stable-retro-1.0.1/b017f564ab3a532817b8e0bf9e3561914a7efb18baa05bfd4c67d21d33ee81bb/evidence.tar.gz)
or [read the generated report](https://huggingface.co/datasets/tsilva/env-supermariobrosnes-turbo-emu-benchmarks/blob/v0.7.10/bundles/v0.7.10/vs-stable-retro-1.0.1/b017f564ab3a532817b8e0bf9e3561914a7efb18baa05bfd4c67d21d33ee81bb/report.md).

```bash
mkdir verified-benchmark
tar -xzf evidence.tar.gz -C verified-benchmark
uvx --from turbobench-cli==2.0.13 turbobench verify verified-benchmark
```

Supply the canonical ROM and the World 1 save states. The profiles use
`Level1-1` through `Level1-4`, deterministic actions, frame skip 4, four
stacked grayscale frames, a masked HUD, and area resize to `84×84`. With
pooling enabled, both emulators take the pixel maximum of the final two
frames before converting the observation.

```bash
export TURBOBENCH_ASSET_ROOT=/absolute/path/to/data
export RETRO_DATA_PATH=/absolute/path/to/retro/data

for profile in world1-v1 world1-maxpool-v1; do
  uvx --from turbobench-cli==2.0.13 turbobench doctor "supermario/$profile"
  uvx --from turbobench-cli==2.0.13 turbobench compare "supermario/$profile" \
    --left env-supermariobrosnes-turbo-emu@0.7.10 \
    --right stable-retro@1.0.1 --python 3.14 --output "benchmark-$profile"
  uvx --from turbobench-cli==2.0.13 turbobench verify "benchmark-$profile"
done
```

`TURBOBENCH_ASSET_ROOT` must contain the game directory
`SuperMarioBros-Nes-v0` with `rom.nes` and the four World 1 save states.
`RETRO_DATA_PATH` points to the Stable Retro data root containing the
`stable/SuperMarioBros-Nes-v0` integration.

## Historical benchmark for v0.6.4

The historical candidate used the former distribution name and a different
benchmark profile. The original package, evidence, and commands remain here
for reproducibility.

On 2026-08-13,
[`supermariobrosnes-turbo==0.6.4`](https://pypi.org/project/supermariobrosnes-turbo/0.6.4/)
was compared using the [documented machine profile](#historical-machine-profile) against
the original
[`stable-retro==1.0.1`](https://pypi.org/project/stable-retro/1.0.1/). The
comparison passed every TurboBench validity gate and produced an official,
verified result bundle published under an immutable Hugging Face tag.

| Envs | Matched provider | Turbo median SPS | Provider median SPS | Paired speedup | 95% paired bootstrap CI |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `stable-retro==1.0.1` | 10,399.6 | 629.6 | 16.6064x | 16.4006x–16.6895x |
| 16 | `stable-retro==1.0.1` | 51,109.7 | 3,327.6 | 15.4219x | 15.1743x–15.4474x |
| 32 | `stable-retro==1.0.1` | 63,606.3 | 3,676.8 | 17.2701x | 17.1991x–17.3980x |

SPS means environment steps per second.

### Evidence

| Comparison | Immutable evidence | Bundle ID |
| --- | --- | --- |
| `supermariobrosnes-turbo==0.6.4` versus `stable-retro==1.0.1` | [Hugging Face bundle](https://huggingface.co/datasets/tsilva/supermariobros-nes-turbo-benchmarks/tree/v0.6.4/bundles/v0.6.4/vs-stable-retro-1.0.1/65eb59b9c84d0420483a051f09df08b57d334d817671cbac685a5cd1dd11fc21) | `65eb59b9c84d0420483a051f09df08b57d334d817671cbac685a5cd1dd11fc21` |

The 119 hash-bound artifacts are published in the immutable
[`v0.6.4` dataset tag](https://huggingface.co/datasets/tsilva/supermariobros-nes-turbo-benchmarks/tree/v0.6.4)
at [commit `adaeb62c3c4c45aa6fa439d874945b786c97bc3f`](https://huggingface.co/datasets/tsilva/supermariobros-nes-turbo-benchmarks/commit/adaeb62c3c4c45aa6fa439d874945b786c97bc3f).
A fresh download of that tag passed `turbobench verify` without errors using
[TurboBench 1.0.2](https://pypi.org/project/turbobench-cli/1.0.2/). This is
first-party, self-verified evidence, not an independent reproduction or author
authentication.

The benchmark itself used
[TurboBench 1.0.1](https://pypi.org/project/turbobench-cli/1.0.1/) from
[source commit `917c3d70b04b54779a05f94055a748ceda524b20`](https://github.com/tsilva/turbobench/commit/917c3d70b04b54779a05f94055a748ceda524b20),
harness source SHA-256
`78dce9803b7b3413668bb6d8168f661e34f974089a131c0dd34223c993535fc9`,
and immutable profile `supermario/canonical-v1` with profile SHA-256
`cbe40b5f203cd6fc5c397a216cc353e984685a52b04d01b7d550cd784b3935a1`.
The recorded provider artifact identities are
`7ce7e04110f4c993adbc1b15cc6d0ccaa7ddc12861aa31c6dcda4430746f8795`
for Turbo and
`1310a4c0f9a5d6c0dc99c4412318ffd34529083abad262bad20146d1bff2366a`
for Stable Retro. Their selected Linux wheel SHA-256 digests are respectively
`a37962b48504fbf509ed8785564229cc1b441e5f2a591b122a2adc1b59744e67`
and `4451c5f8209dbdbf343d29ab028ec7d40d28b9c7459ac4e632be990bc2f1eac3`.

Download and verify the exact publication with `uv` and the separately installed
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
The evidence dataset must be accessible to your session; a 401/404 response is
an access or availability failure, not a successful verification.

```bash
uv tool install huggingface-hub
```

Then run:

```bash
uv tool install --refresh --force \
  turbobench-cli==1.0.2
hf download tsilva/supermariobros-nes-turbo-benchmarks \
  --type dataset --revision v0.6.4 --local-dir ./benchmark-evidence
turbobench verify \
  ./benchmark-evidence/bundles/v0.6.4/vs-stable-retro-1.0.1/65eb59b9c84d0420483a051f09df08b57d334d817671cbac685a5cd1dd11fc21
```

### TurboBench protocol

For shapes 1, 16, and 32, TurboBench first required exact matched policy
observations, normalized raw RGB frames, rewards, termination and truncation,
selective reset points, completion, and semantic infos. Each timed shape then
used one unmeasured warmup pair followed by seven alternating AB/BA measured
pairs. Each invocation contained three repetitions of 250 vector steps, and a
deterministic 20,000-resample paired bootstrap produced the 95% interval.

The matched workload used `Level1-1` through `Level1-4`, frame skip 4, no
max-pooling, four grayscale frames, a zeroed 32-row HUD, area resize to `84x84`,
CHW output, and deterministic precomputed actions. Timed SPS included
preprocessing, IPC, infos, terminal detection, and selective resets. It excluded
construction, initial reset, action generation, warmup, correctness replay,
rendering, and encoding.

Install the benchmark's recorded CLI for reproduction with:

```bash
uv tool install \
  turbobench-cli==1.0.1
```

The recorded bundles retain the exact source identity shown above. Reproduce
them from that source revision, setting `TURBOBENCH_ASSET_ROOT` to a Stable
Retro-compatible data directory that contains `SuperMarioBros-Nes-v0/rom.nes`
and the canonical `Level1-1` through `Level1-4` state files:

```bash
git clone https://github.com/tsilva/turbobench.git
cd turbobench
git checkout --detach 917c3d70b04b54779a05f94055a748ceda524b20
uv sync --frozen --group dev

export TURBOBENCH_ASSET_ROOT=/absolute/path/to/stable-retro/data/stable
uv run turbobench doctor supermario/canonical-v1

uv run turbobench compare supermario/canonical-v1 \
  --left supermariobrosnes-turbo@0.6.4 \
  --right stable-retro@1.0.1
```

### Historical machine profile

| Component | Specification |
| --- | --- |
| CPU | AMD Ryzen 5 7600X (Zen 4), 6 physical cores / 12 threads, boost enabled, 5.457 GHz reported maximum |
| CPU cache | 384 KiB L1, 6 MiB L2, 32 MiB L3 |
| Memory | 65,396,760,576 bytes reported (60.9 GiB) |
| OS | Ubuntu 26.04 LTS, Linux 7.0.0-29-generic, x86_64 |
| Runtime | CPython 3.14.6; `numpy==2.4.2`; `gymnasium==1.2.2` |

The recorded one-minute system load was 2.476, below TurboBench's 6.0 threshold;
no diagnostic overrides were used.
