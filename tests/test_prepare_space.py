"""Space staging script: layout of the staged folder and its safety refusals (no docker, no network)."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("prepare_space", Path(__file__).resolve().parents[1] / "demo" / "prepare_space.py")
ps = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ps)


def test_staged_tree(tmp_path):
    out = ps.stage(tmp_path / "space", title="T")
    assert (out / "Dockerfile").is_file() and (out / "Dockerfile.dockerignore").is_file()
    df = (out / "Dockerfile").read_text(encoding="utf-8")
    assert "ENV DEMO_TRUST_PROXY=1" in df and df.count("EXPOSE 7860") == 1
    assert "COPY demo/backend/" in df and (out / "demo" / "backend" / "app.py").is_file()
    assert (out / "demo" / "frontend" / "package-lock.json").is_file() and (out / "demo" / "__init__.py").is_file()
    head = (out / "README.md").read_text(encoding="utf-8").split("---")[1]
    for line in ("title: T", "sdk: docker", "app_port: 7860", "pinned: false"):
        assert line in head
    names = {p.name for p in out.rglob("*")}
    assert not names & {"node_modules", "dist", "__pycache__", ".pytest_cache", ".git"}
    assert not (out / "demo" / "Dockerfile").exists()
    # every COPY source of the Dockerfile exists in the staged repo root (build context)
    for line in df.splitlines():
        if line.startswith("COPY ") and "--from" not in line:
            for src in line.split()[1:-1]:
                assert (out / src).exists(), src


def test_staging_does_not_pick_up_build_artifacts(tmp_path, monkeypatch):
    fake = tmp_path / "repo"
    (fake / "demo" / "backend").mkdir(parents=True)
    (fake / "demo" / "frontend" / "node_modules" / "x").mkdir(parents=True)
    (fake / "demo" / "frontend" / "dist").mkdir()
    (fake / "demo" / "backend" / "__pycache__").mkdir()
    (fake / "demo" / "backend" / "app.py").write_text("x")
    (fake / "demo" / "Dockerfile").write_text("FROM x\nEXPOSE 7860\n")
    (fake / "demo" / "Dockerfile.dockerignore").write_text("*\n")
    monkeypatch.setattr(ps, "DEMO", fake / "demo")
    monkeypatch.setattr(ps, "REPO_ROOT", fake)
    out = ps.stage(tmp_path / "out")
    assert (out / "demo" / "backend" / "app.py").is_file()
    assert not (out / "demo" / "frontend" / "node_modules").exists()
    assert not (out / "demo" / "frontend" / "dist").exists()
    assert not (out / "demo" / "backend" / "__pycache__").exists()


def test_refuses_nonempty_and_git_repo(tmp_path):
    full = tmp_path / "full"
    full.mkdir()
    (full / "f").write_text("x")
    with pytest.raises(SystemExit):
        ps.stage(full)
    with pytest.raises(SystemExit):
        ps.stage(ps.REPO_ROOT / "tmp_space_out")
    repo = tmp_path / "other_repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(SystemExit):
        ps.stage(repo / "sub")
    assert ps.stage(tmp_path / "ok").is_dir()  # empty/nonexistent is fine
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ps.stage(empty).is_dir()
