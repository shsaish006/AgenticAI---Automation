"""CLI integration tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from youtube_agent.cli.app import app

runner = CliRunner()


def test_cli_version_and_doctor(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert "youtube-agent v" in res_ver.stdout

    res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0
    assert "YouTube Agent Environment Check" in res_doc.stdout


def test_cli_create_project_projects_and_inspect(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "outputs" / "youtube_agent.db"))

    res_create = runner.invoke(app, ["create-project", "Agentic Video Lab"])
    assert res_create.exit_code == 0
    assert "agentic-video-lab" in res_create.stdout
    assert (tmp_path / "outputs" / "agentic-video-lab" / "thumbnails").is_dir()

    res_list = runner.invoke(app, ["projects"])
    assert res_list.exit_code == 0
    assert "agentic-video-lab" in res_list.stdout

    res_inspect = runner.invoke(app, ["inspect", "agentic-video-lab"])
    assert res_inspect.exit_code == 0
    assert "Agentic Video Lab" in res_inspect.stdout or "agentic-video-lab" in res_inspect.stdout


def test_cli_generate_script_without_api_key_fails_cleanly(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "outputs" / "youtube_agent.db"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    res = runner.invoke(app, ["generate-script", "Test Topic"])
    assert res.exit_code == 1
    assert "Configuration Required" in res.stdout or "GEMINI_API_KEY" in res.stdout
