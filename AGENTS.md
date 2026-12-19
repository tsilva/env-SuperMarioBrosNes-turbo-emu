# env-SuperMarioBrosNes-turbo-emu Codex Notes

## Product Specifications

When specifications exist, use `$private-skills_specs-author` for substantive work and
specification changes. Follow its shared read/reuse cadence, provisional-scenario
guidance, proportional detail, decision-based approval, and closing intent check.
The maintained procedure is `/Users/tsilva/.agents/skills/private-skills_specs-author/SKILL.md`.

- Use `/mario-emu_build-release` for local metadata-only tagging and GitHub Actions builds
  of the validated cross-platform
  PyPI wheel set plus source distribution. Skill:
  `.agents/skills/mario-emu_build-release/SKILL.md`.
- Use `/mario-emu_benchmark-latest-release` to benchmark the newest stable PyPI release
  with the canonical TurboBench workflow, publish verified official evidence
  to Hugging Face, and refresh the project benchmark documentation. Skill:
  `.agents/skills/mario-emu_benchmark-latest-release/SKILL.md`.
- Use `$mario-emu_autoresearch-speed` for iterative stepping-throughput improvements
  with TurboBench parity and paired measurements. Skill:
  `.agents/skills/mario-emu_autoresearch-speed/SKILL.md`.

## Shared release procedure

The project `mario-emu_build-release` skill composes `$private-skills_release-workflow` from
`/Users/tsilva/.agents/skills/private-skills_release-workflow/SKILL.md`.
Read both for release work; keep project commands, version policy, artifact
requirements, and approval gates in the project adapter.

## Private case study

<!-- private-devlogs:enabled -->
For authorized development, follow `../private-devlogs/AGENTS.md` from this
Git root. This checkout holds the shared Mario Turbo and TurboBench log.
Silently record only significant challenges in matching game behavior or
measuring and improving throughput, how they were addressed and the evidence
that changed the conclusion. Skip routine and read-only work. If the private
checkout is absent, skip capture. Keep logs out of this project's Git history.
