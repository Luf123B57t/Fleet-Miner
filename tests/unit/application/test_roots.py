from pathlib import Path

from fleet_miner.application import roots


def test_default_image_export_root_uses_development_project_parent(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv(roots.RELEASE_ROOT_ENV, raising=False)
    project = tmp_path / "Work" / "P-221"
    project.mkdir(parents=True)
    monkeypatch.setattr(roots, "project_root", lambda: project)
    monkeypatch.chdir(tmp_path)

    assert roots.default_image_export_root() == tmp_path / "Work"


def test_default_image_export_root_matches_the_actual_repository_layout(monkeypatch) -> None:
    monkeypatch.delenv(roots.RELEASE_ROOT_ENV, raising=False)

    assert roots.default_image_export_root() == Path(__file__).resolve().parents[3].parent


def test_default_image_export_root_uses_parent_of_portable_release(monkeypatch, tmp_path: Path) -> None:
    release_root = tmp_path / "Demo" / "FleetMiner_Release"
    (release_root / "System_Core").mkdir(parents=True)
    monkeypatch.setenv(roots.RELEASE_ROOT_ENV, str(release_root))

    assert roots.default_image_export_root() == release_root.parent.resolve()
