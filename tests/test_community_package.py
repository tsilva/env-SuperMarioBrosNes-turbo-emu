import importlib.util
import re
from pathlib import Path

import env_supermariobrosnes_turbo_emu


ROOT = Path(__file__).resolve().parents[1]


def _release_module():
    path = ROOT / "scripts" / "release.py"
    spec = importlib.util.spec_from_file_location("release_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_public_package_exposes_distribution_version():
    assert env_supermariobrosnes_turbo_emu.__version__ != "0+unknown"
    assert env_supermariobrosnes_turbo_emu.__version__ == (ROOT / "VERSION.txt").read_text().strip()


def test_project_policy_files_exist():
    expected = (
        "LICENSE",
        "CITATION.cff",
        "NOTICE.md",
        "SECURITY.md",
        "SUPPORT.md",
        "GOVERNANCE.md",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        ".github/CODEOWNERS",
        ".github/pull_request_template.md",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        ".github/workflows/ci.yml",
    )
    assert all((ROOT / relative).is_file() for relative in expected)


def test_installed_commands_cover_import_and_play():
    pyproject = (ROOT / "pyproject.toml").read_text()

    assert "[project.scripts]" in pyproject
    assert 'smb-turbo = "env_supermariobrosnes_turbo_emu.cli:main"' in pyproject
    assert "smb-turbo-import" not in pyproject
    assert "smb-turbo-play" not in pyproject
    assert "smb-turbo-train" not in pyproject


def test_readme_links_to_pinned_gradlab_recipes():
    readme = (ROOT / "README.md").read_text()
    api = (ROOT / "API.md").read_text()
    training = api.split("## GradLab training", maxsplit=1)[1]

    assert "blob/main/API.md#gradlab-training" in readme
    assert (
        "uvx --python 3.14 gradlab@0.2.4 train "
        "SuperMarioBros-Nes-v0/Level1-1/turbo-demo --rom-path "
        "/absolute/path/to/SuperMarioBros.nes"
    ) in training
    assert (
        "uvx --python 3.14 gradlab@0.2.4 train "
        "SuperMarioBros-Nes-v0/Level1-1/go-explore-20m --rom-path "
        "/absolute/path/to/SuperMarioBros.nes"
    ) in training
    assert "SuperMarioBros-Nes-v0/Level1-1/go-explore-jerk-20m" not in training
    assert "smb-turbo train" not in readme
    assert "train.py" not in readme


def test_readme_use_example_matches_action_batch_contract():
    readme = (ROOT / "README.md").read_text()
    use_section = readme.split("## Use from Python", maxsplit=1)[1].split(
        "## License", maxsplit=1
    )[0]

    assert "use_restricted_actions=Actions.ALL" in use_section
    assert 'action_batch("right", env.num_envs)' in use_section
    assert 'use_restricted_actions="basic"' not in use_section


def test_readme_leads_with_a_supported_first_run_path():
    readme = (ROOT / "README.md").read_text()
    pyproject = (ROOT / "pyproject.toml").read_text()

    assert readme.index("## Quick start") < readme.index("## Use from Python")
    assert "uv tool install env-supermariobrosnes-turbo-emu" in readme
    quick_start = readme.split("## Quick start", maxsplit=1)[1].split(
        "## Use from Python", maxsplit=1
    )[0]
    assert quick_start.index("smb-turbo import") < quick_start.index("smb-turbo play")
    assert "--rom" not in quick_start
    assert "discoverable SDL2 runtime" in readme
    assert "Windows PowerShell" not in readme
    assert '"Operating System :: Microsoft :: Windows"' not in pyproject


def test_readme_documents_turbo_scope_and_links_to_api():
    readme = (ROOT / "README.md").read_text()
    for term in (
        "batches emulation and image preprocessing",
        "selective resets",
        "emulator snapshots",
        "one-player Super Mario Bros on mapper 0/NROM",
        "image observations and separately accessible CPU RAM",
        "https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/API.md",
    ):
        assert term in " ".join(readme.split())


def test_api_info_table_matches_available_info_key_order():
    api = (ROOT / "API.md").read_text()
    info_section = api.split("## Research infos", maxsplit=1)[1].split(
        "The environment may also add lifecycle metadata", maxsplit=1
    )[0]
    documented_keys = tuple(
        re.findall(
            r"^\| `([^`]+)` \| (?:Legacy/default|Extra/opt-in) \|",
            info_section,
            re.MULTILINE,
        )
    )

    assert documented_keys == env_supermariobrosnes_turbo_emu.AVAILABLE_INFO_KEYS


def test_api_snapshot_example_encodes_before_closing_source():
    api = (ROOT / "API.md").read_text()
    snapshot_section = api.split("## Live snapshots", maxsplit=1)[1].split(
        "## Research infos", maxsplit=1
    )[0]

    assert "source = make_env()" in snapshot_section
    assert "destination = make_env()" in snapshot_section
    assert snapshot_section.index(
        "payloads = source.encode_snapshots"
    ) < snapshot_section.index(
        "source.close()"
    )


def test_api_documents_public_execution_and_diagnostic_controls():
    api = (ROOT / "API.md").read_text()
    execution = api.split("## Execution and episode controls", maxsplit=1)[1].split(
        "## States and selective reset", maxsplit=1
    )[0]
    profiling = api.split("## Profiling", maxsplit=1)[1]

    for term in (
        "step_async(actions)",
        "step_wait()",
        "num_threads=None",
        "noop_reset_max=N",
        "sticky_action_prob=p",
        "reward_clip=True",
    ):
        assert term in execution

    for term in (
        "enable_profiler()",
        "profiler_snapshot(top_n=64)",
        "reset_profiler()",
        "disable_profiler()",
    ):
        assert term in profiling


def test_benchmark_docs_pin_the_recorded_harness_and_current_results():
    readme = (ROOT / "README.md").read_text()
    benchmarks = (ROOT / "BENCHMARKS.md").read_text()
    commit = "917c3d70b04b54779a05f94055a748ceda524b20"
    tag_url = (
        "https://huggingface.co/datasets/tsilva/"
        "supermariobros-nes-turbo-benchmarks/tree/v0.6.4"
    )
    bundle_url = (
        f"{tag_url}/bundles/v0.6.4/vs-stable-retro-1.0.1/"
        "65eb59b9c84d0420483a051f09df08b57d334d817671cbac685a5cd1dd11fc21"
    )

    assert "https://github.com/tsilva/env-SuperMarioBrosNes-turbo-emu/blob/main/BENCHMARKS.md" in readme
    assert all(term in readme for term in ("v0.7.10", "19.39×", "13.07×"))
    demo = "media/mario-promo/mario-v0.7.10-vs-stable-retro.gif"
    assert f"/main/{demo}" in readme
    assert "17.99× speedup for one environment with max pooling off" in readme
    assert (ROOT / demo).is_file()
    current = benchmarks.split("## Historical benchmark", maxsplit=1)[0]
    assert "turbobench-cli==2.0.13" in current
    assert "world1-v1 world1-maxpool-v1" in current
    assert "--left env-supermariobrosnes-turbo-emu@0.7.10" in current
    assert "--right stable-retro@1.0.1 --python 3.14" in current
    assert "https://pypi.org/project/turbobench-cli/1.0.1/" in benchmarks
    assert "https://pypi.org/project/turbobench-cli/1.0.2/" in benchmarks
    assert "turbobench-cli==1.0.1" in benchmarks
    assert "--exclude-newer-package" not in benchmarks
    assert "turbobench-cli==1.0.2" in benchmarks
    assert tag_url in benchmarks
    assert bundle_url in benchmarks
    assert "--left supermariobrosnes-turbo@0.6.4" in benchmarks
    assert "https://pypi.org/project/supermariobrosnes-turbo/0.6.4/" in benchmarks
    assert "--left env-supermariobrosnes-turbo-emu@0.6.4" not in benchmarks
    assert f"git checkout --detach {commit}" in benchmarks
    assert "uv run turbobench compare supermario/canonical-v1" in benchmarks
    assert "independently verified" not in benchmarks
    assert "stable-retro-turbo" not in readme.lower()
    assert "stable-retro-turbo" not in benchmarks.lower()


def test_citation_metadata_describes_latest_release():
    citation = (ROOT / "CITATION.cff").read_text()

    assert "cff-version: 1.2.0" in citation
    assert 'title: "env-SuperMarioBrosNes-turbo-emu"' in citation
    assert "family-names: Silva" in citation
    assert "given-names: Tiago" in citation
    assert "license: MIT" in citation
    assert f"version: {(ROOT / 'VERSION.txt').read_text().strip()}" in citation


def test_imported_rom_is_ignored_and_excluded_from_distributions():
    gitignore = (ROOT / ".gitignore").read_text()
    pyproject = (ROOT / "pyproject.toml").read_text()

    assert "python/env_supermariobrosnes_turbo_emu/data/**/rom.nes" in gitignore
    assert 'exclude = ["python/env_supermariobrosnes_turbo_emu/data/**/rom.nes"]' in pyproject
