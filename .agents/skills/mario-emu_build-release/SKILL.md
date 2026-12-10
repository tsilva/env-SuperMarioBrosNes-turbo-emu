---
name: mario-emu_build-release
description: Launch and monitor an env-supermariobrosnes-turbo-emu PyPI release. Use when the user says /mario-emu_build-release, asks to cut a release, asks to tag/publish a version, asks whether a release made it to PyPI, or asks for env-supermariobrosnes-turbo-emu release artifacts.
---

# Build Release

Read and apply the shared `$private-skills_release-workflow` skill at
`/Users/tsilva/.agents/skills/private-skills_release-workflow/SKILL.md` before execution.
It owns common preflight, publication safeguards, `$private-skills_push` integration,
workflow monitoring, verification, and reporting. The rules below are this
project's adapter; they retain its invocation default and required gates.
If the shared skill is unavailable, stop and report the missing dependency.

A bare `$mario-emu_build-release` or `/mario-emu_build-release` invocation requests the full
publication flow. Explicitly local, dry-run, or inspection requests must not
launch `make release` or its publishing script.

Use this skill to launch the repo-owned `env-supermariobrosnes-turbo-emu` release flow
and monitor it until the package is visible on PyPI. The release implementation
lives in `scripts/release.py` and the `Makefile` `release` target. Prefer that
path over manually replaying version bumps, tags, wheel builds, validation, or
uploads.

This repo is not a fork, so versioning is owned here: use normal project
versions from `pyproject.toml` and `Cargo.toml`, not upstream-aligned `.postN`
versions unless the user explicitly asks for one.

`make release` runs the metadata-only Python operator. It requires no local
virtual environment and performs version/lock checks, the release commit,
annotated tag, and atomic push. All Rust checks, extension builds, source tests,
wheel/sdist builds, and artifact certification run only in GitHub Actions.
No checked-in changelog is required.
An untagged project version is treated as a pending release; otherwise the
default is the next patch version. Failed preparation restores the release
files it changed. The pushed tag triggers
`.github/workflows/release.yml`, which builds and audits Apple-silicon macOS
and Linux x86-64 wheels plus a source distribution. It publishes through PyPI
trusted publishing and then creates a GitHub Release with the audited
artifacts.

Do not upload to PyPI manually unless the user explicitly asks for a manual
recovery path after the GitHub Actions publish path fails. Never print or commit
PyPI tokens. Do not create or switch branches unless the user explicitly asks.

## Required certification

Before launching a publishing command, confirm the following existing
specification requirements in the repository-owned release path.

The root specification additionally requires the exact final canonical-host
wheel to pass immutable TurboBench parity for the canonical ROM and public
Level1-1 through Level1-4 corpus. Confirm that evidence and provider-owned
cross-platform consistency checks before publication; the CPython 3.9 feature
smoke and ROM-free ABI smoke do not replace parity certification.

## Flow

1. Launch the release command from the repo root:

```bash
make release
```

If the user explicitly requested a non-default bump or exact version, run the
script directly because the Make target does not pass arguments through. Choose
exactly one `scripts/release.py` invocation:

```bash
python3 scripts/release.py --to <version>
```

```bash
python3 scripts/release.py --part minor
```

```bash
python3 scripts/release.py --part major
```

For "next version" or no version preference, use `make release`; it defaults to
the next patch version. If the user typed `make releaes`, treat it as a typo and
use the actual `release` target.

2. Let the release script own the release gates.

Do not manually duplicate the old local wheel-building checklist. If
`make release` fails, report the failing stage and exact relevant error, then
stop. Common failures include a dirty worktree, unsynced upstream, an existing
PyPI version, formatting/test failures, tag collisions, or push failures.
No release-note preparation is required from the user. Follow the shared
release-note policy; the GitHub Release job generates the initial notes.

The parity environment also runs the fail-closed `smoke-feature-wheel`
helper against the exact macOS wheel on CPython 3.9, with its protected canonical
ROM, and uploads JSON evidence in the final bundle. Require both this feature
smoke and canonical parity before publication; ROM-free ABI smoke is insufficient.

For validation without version changes, tags, or publication:

```bash
python3 scripts/release.py --validate
```

This dispatches the exact pushed main SHA, permits unrelated dirty local work,
and exercises the complete source, cross-platform, feature-smoke, parity, and
artifact gates. Monitor that SHA and download/audit its final distribution
bundle, parity receipt, feature evidence, and SHA-256 hashes. Local pending files
are excluded. Explicit local build diagnosis remains available in the helper;
normal release and validation builds use only Actions.

3. Capture the released tag and version.

The command should end with output like:

```bash
Released v<version>: pushed <branch> and tag to <remote>.
GitHub Actions will build, validate, and publish the release distributions from the pushed tag.
```

If needed, confirm the tag after the command succeeds:

```bash
git describe --tags --exact-match HEAD
```

4. Follow the shared monitoring and verification procedure for the `release.yml`
tag-push run at the full `v<version>` commit SHA. A dispatch with just `ref`
validates artifacts without publishing. Verify PyPI project
`env-supermariobrosnes-turbo-emu` and the GitHub Release for the same tag.

If GitHub cannot retry a failed tag-push run, the authorized release operator
can dispatch the existing tag from main:

```bash
gh workflow run release.yml --ref main -f ref=FULL_SHA -f publish_tag=vVERSION
```

Confirm the tagged commit is on main, the annotated tag still resolves to
`FULL_SHA`, and the version is unused. The dispatch repeats all build, parity,
and artifact checks before trusted publication. Monitor the exact dispatch run
and its requested commit, since the run's head SHA identifies the workflow
revision on main.

Require the macOS arm64 and Linux x86_64 wheels plus one source distribution.
Allow 30 attempts at 20-second intervals for PyPI visibility, with a
20-second request timeout; report unresolved visibility before any bounded retry.

Keep `.agents/skills/mario-emu_build-release/scripts/release_build.py` as the workflow's
release helper and for narrow diagnostics. Use it directly only when inspecting
versions, PyPI presence, or workflow build failures; do not re-create the
release locally unless the user asks for manual recovery.

## Update GradLab after successful publication

After the release succeeds and the exact PyPI version and required GitHub
Release artifacts pass external verification, update GradLab to consume the
latest successfully published `env-supermariobrosnes-turbo-emu` version. Complete
this step as part of the full publication flow; local builds, dry runs, and
inspection-only requests do not trigger it.

Read `/Users/tsilva/repos/tsilva/gradlab/AGENTS.md` and its required
specifications before editing. Synchronize GradLab's current branch with its
configured upstream and preserve existing work. Update every matching exact
pin in `pyproject.toml`, including platform-specific project dependencies and
the `train-runtime` dependency group. Use the just-verified release version;
if GradLab already consumes a newer verified publication, do not downgrade it.
Once the new release is at least 24 hours old (GradLab's release-age window
has no per-package exceptions), regenerate `uv.lock` with
`uv lock --upgrade-package env-supermariobrosnes-turbo-emu`,
preserving unrelated pins and supply-chain constraints. Review the dependency diff, validate lock consistency,
and run GradLab's relevant provider compatibility checks.

Report the GradLab version/pin and lockfile update separately from release
success. If synchronization, resolution, or validation fails, preserve the
published release and report the downstream update as incomplete with its
blocker; do not repeat publication.
