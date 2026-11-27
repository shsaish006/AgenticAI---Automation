"""Tests for ProjectStorage and SQLite StateStore."""

from __future__ import annotations

from pathlib import Path

from youtube_agent.models.schemas import (
    InputType,
    ScriptSection,
    SEOPackage,
    TranscriptData,
    TranscriptSegment,
    VideoAnalysis,
    VideoMetadata,
    VideoScript,
    WorkflowState,
    WorkflowStatus,
)
from youtube_agent.services.storage import ProjectStorage, StateStore


def test_project_storage_writes_organized_assets(tmp_path: Path) -> None:
    storage = ProjectStorage(tmp_path / "outputs")
    slug, project_dir = storage.ensure_project_dir("Agentic Coding Guide")

    assert slug == "agentic-coding-guide"
    assert (project_dir / "thumbnails").is_dir()
    assert (project_dir / "media").is_dir()

    meta = VideoMetadata(video_id="abc12345678", url="https://youtu.be/abc12345678", title="Test")
    assert storage.save_metadata(project_dir, meta).exists()

    transcript = TranscriptData(
        video_id="abc12345678",
        segments=[TranscriptSegment(start=0.0, duration=2.5, text="Hello world")],
        full_text="Hello world",
    )
    j_path, t_path = storage.save_transcript(project_dir, transcript)
    assert j_path.exists() and "[0000.00s] Hello world" in t_path.read_text(encoding="utf-8")

    analysis = VideoAnalysis(
        executive_summary="Concise summary.",
        core_topic="AI Agents",
        target_audience="Developers",
        tone_and_style="Direct",
        key_takeaways=["Point 1"],
    )
    aj, am = storage.save_analysis(project_dir, analysis)
    assert aj.exists() and "# Video Analysis: AI Agents" in am.read_text(encoding="utf-8")

    script = VideoScript(
        topic="AI Agents",
        working_title="Build Real CLI Agents",
        target_audience="Devs",
        tone="Practical",
        hook="Stop writing brittle scripts.",
        intro="Welcome back.",
        sections=[ScriptSection(heading="Architecture", narration="Use tools.")],
        outro_cta="Subscribe.",
    )
    sj, sm = storage.save_script(project_dir, script)
    assert sj.exists() and "# Build Real CLI Agents" in sm.read_text(encoding="utf-8")

    seo = SEOPackage(
        title_options=["Build Real CLI Agents"],
        description="Full walkthrough.",
        tags=["ai", "python"],
        hashtags=["#ai"],
    )
    seoj, seom = storage.save_seo(project_dir, seo)
    assert seoj.exists() and "# YouTube SEO & Packaging" in seom.read_text(encoding="utf-8")


def test_sqlite_state_store_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "youtube_agent.db"
    store = StateStore(db_path)

    state = WorkflowState(
        run_id="run-001",
        project_slug="demo-project",
        project_dir=str(tmp_path / "outputs" / "demo-project"),
        input_value="AI CLI Agents",
        input_type=InputType.TOPIC,
        goal="Generate script and thumbnails",
        status=WorkflowStatus.RUNNING,
        current_step=2,
    )
    store.save_state(state)

    loaded = store.get_run("run-001")
    assert loaded is not None
    assert loaded.project_slug == "demo-project"
    assert loaded.current_step == 2

    state.status = WorkflowStatus.COMPLETED
    state.current_step = 4
    store.save_state(state)

    latest = store.get_latest_for_project("demo-project")
    assert latest is not None
    assert latest.status == WorkflowStatus.COMPLETED
    assert store.count_by_status()["completed"] == 1
    assert len(store.list_runs()) == 1
