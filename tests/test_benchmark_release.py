from __future__ import annotations

import importlib.util
import io
import json
import runpy
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _benchmark_release_module():
    path = (
        ROOT
        / ".agents"
        / "skills"
        / "mario-emu_benchmark-latest-release"
        / "scripts"
        / "benchmark_release.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_release", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _payload(uploaded: datetime) -> dict:
    filename = (
        "env_supermariobrosnes_turbo_emu-0.6.4-cp39-abi3-"
        "manylinux_2_17_x86_64.whl"
    )
    artifact = {
        "filename": filename,
        "upload_time_iso_8601": uploaded.isoformat(),
        "yanked": False,
    }
    return {
        "info": {"version": "0.6.4"},
        "releases": {"0.6.4": [artifact]},
    }


def test_supermario_project_follows_the_24_hour_quarantine(monkeypatch) -> None:
    module = _benchmark_release_module()
    uploaded = datetime(2026, 8, 12, 12, 20, tzinfo=timezone.utc)
    monkeypatch.setattr(module, "_request_pypi", lambda project: _payload(uploaded))
    monkeypatch.setattr(
        module,
        "_now_utc",
        lambda: datetime(2026, 8, 13, 0, 20, tzinfo=timezone.utc),
    )

    with pytest.raises(ValueError, match="24-hour quarantine"):
        module.latest_release("env-supermariobrosnes-turbo-emu", require_eligible=True)


def test_release_is_eligible_after_24_hours(monkeypatch) -> None:
    module = _benchmark_release_module()
    uploaded = datetime(2026, 8, 12, 12, 20, tzinfo=timezone.utc)
    monkeypatch.setattr(module, "_request_pypi", lambda project: _payload(uploaded))
    monkeypatch.setattr(
        module,
        "_now_utc",
        lambda: datetime(2026, 8, 13, 12, 20, tzinfo=timezone.utc),
    )

    result = module.latest_release("env-supermariobrosnes-turbo-emu", require_eligible=True)

    assert result["eligible"] is True
    assert result["eligible_at"] == "2026-08-13T12:20:00Z"


def test_publication_uses_the_pinned_release_harness(tmp_path, monkeypatch) -> None:
    module = _benchmark_release_module()
    calls = []

    def fake_run(command):
        calls.append(command)
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, "turbobench 2.0.13\n", "")
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps(
                {
                    "passed": True,
                    "bundle_id": "a" * 64,
                    "artifact_count": 1,
                }
            ),
            "",
        )

    monkeypatch.setattr(module, "_run", fake_run)

    result = module._verify_with_turbobench(tmp_path, "turbobench")

    assert module.TURBOBENCH_VERSION == "2.0.13"
    assert result["passed"] is True
    assert calls == [
        ["turbobench", "--version"],
        ["turbobench", "verify", str(tmp_path)],
    ]


def test_staging_archives_the_full_bundle_and_verifies_it_after_download(
    tmp_path, monkeypatch
) -> None:
    module = _benchmark_release_module()
    bundle = tmp_path / "source"
    artifacts = {
        "report.md": b"# Evidence\n",
        "chart.svg": b"<svg />\n",
        "raw/trace.json": b'{"step": 42}\n',
        "manifest.json": b'{"bundle_id": "example"}\n',
    }
    for name, data in artifacts.items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    monkeypatch.setattr(module, "latest_release", lambda *args, **kwargs: {"version": "1.2.3"})

    def verify(path, version, command):
        assert {file.relative_to(path).as_posix(): file.read_bytes()
                for file in path.rglob("*") if file.is_file()} == artifacts
        entry = {
            "bundle_id": "a" * 64,
            "artifact_count": 3,
            "package_version": version,
            "profile": {"id": module.PROFILE},
            "tool": {"version": module.TURBOBENCH_VERSION},
            "shape_results": [],
        }
        return entry, {"bundle_id": entry["bundle_id"], "artifact_count": 3}

    monkeypatch.setattr(module, "_bundle_entry", verify)
    args = SimpleNamespace(
        bundle=bundle, output=tmp_path / "stage", existing_index=None,
        repo_id=module.HF_REPO_ID, version="1.2.3", turbobench_command="turbobench",
    )
    staged = module.stage(args)
    directory = args.output / staged["bundle_path"]
    assert {path.name for path in directory.iterdir()} == {
        "evidence.tar.gz", "report.md", "chart.svg",
    }
    card = (args.output / "README.md").read_text()
    assert "/evidence.tar.gz" in card and "tar -xzf " in card
    snapshot = SimpleNamespace(**vars(args), root=args.output)
    checked = module.verify_snapshot(snapshot)
    assert checked["passed"] and checked["bundle_id"] == staged["bundle_id"]

    (directory / "report.md").write_text("different report")
    with pytest.raises(ValueError, match="public report.md differs"):
        module.verify_snapshot(snapshot)


def test_archive_rejects_traversal(tmp_path) -> None:
    module = _benchmark_release_module()
    archive = tmp_path / "evidence.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("../outside.txt")
        member.size = 4
        tar.addfile(member, io.BytesIO(b"data"))
    destination = tmp_path / "unpacked"
    destination.mkdir()

    with pytest.raises(ValueError, match="unsafe benchmark archive member"):
        module._unpack_bundle(archive, destination, expected_files=1, expected_size=4)
    assert not (tmp_path / "outside.txt").exists()


def test_lfs_adapter_ignores_only_the_echoed_verify_authorization():
    script = (
        ROOT / ".agents" / "skills" / "mario-emu_benchmark-latest-release"
        / "scripts" / "hf_lfs_gateway.py"
    )
    normalize = runpy.run_path(str(script))["_without_verify_authorization"]
    upload = {"href": "https://storage.example/file?signature=fake"}
    href = "https://huggingface.co/datasets/owner/repo.git/info/lfs/objects/verify"
    verify = {"href": href, "header": {"Authorization": "synthetic"}}
    row = {"actions": {"upload": upload, "verify": verify}}
    batch = {"objects": [row]}

    updated = normalize(batch)

    assert updated["objects"][0]["actions"] == {
        "upload": upload,
        "verify": {"href": href, "header": {}},
    }
    assert batch["objects"][0]["actions"]["verify"]["header"] == {
        "Authorization": "synthetic",
    }
    verify["header"]["X-Extra"] = "reject"
    assert normalize(batch) == batch
