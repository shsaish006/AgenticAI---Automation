"""Organized project storage and SQLite workflow state persistence."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from youtube_agent.models.schemas import (
    SEOPackage,
    ThumbnailConcept,
    TranscriptData,
    VideoAnalysis,
    VideoMetadata,
    VideoScript,
    WorkflowState,
    WorkflowStatus,
)
from youtube_agent.utils.logging import get_logger
from youtube_agent.utils.text import slugify

logger = get_logger("services.storage")


class ProjectStorage:
    """Manages structured asset directories and human-readable + JSON exports per project."""

    def __init__(self, base_output_dir: Path) -> None:
        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)

    def ensure_project_dir(self, name_or_slug: str) -> tuple[str, Path]:
        """Create and return (slug, project_path) with standard subdirectories."""
        slug = slugify(name_or_slug)
        project_dir = self.base_output_dir / slug
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "thumbnails").mkdir(exist_ok=True)
        (project_dir / "media").mkdir(exist_ok=True)
        return slug, project_dir

    def get_project_dir(self, project_slug: str) -> Path:
        """Return path for an existing or new project slug."""
        _, project_dir = self.ensure_project_dir(project_slug)
        return project_dir

    def save_metadata(self, project_dir: Path, metadata: VideoMetadata) -> Path:
        path = project_dir / "metadata.json"
        path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        return path

    def save_transcript(self, project_dir: Path, transcript: TranscriptData) -> tuple[Path, Path]:
        json_path = project_dir / "transcript.json"
        txt_path = project_dir / "transcript.txt"
        json_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        lines = [
            f"[{seg.start:07.2f}s] {seg.text}" for seg in transcript.segments
        ] or [transcript.full_text]
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        return json_path, txt_path

    def save_analysis(self, project_dir: Path, analysis: VideoAnalysis) -> tuple[Path, Path]:
        json_path = project_dir / "analysis.json"
        md_path = project_dir / "analysis.md"
        json_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

        md_lines = [
            f"# Video Analysis: {analysis.core_topic}",
            "",
            "## Executive Summary",
            analysis.executive_summary,
            "",
            f"**Target Audience:** {analysis.target_audience}",
            f"**Tone & Style:** {analysis.tone_and_style}",
            "",
            "## Key Takeaways",
            *[f"- {item}" for item in analysis.key_takeaways],
            "",
            "## Hooks & Retention Patterns",
            *[f"- {item}" for item in analysis.hooks_and_retention_patterns],
            "",
            "## Content Gaps & Differentiation Angles",
            *[f"- {item}" for item in analysis.content_gaps_and_angles],
            "",
            "## Recommended Chapters",
            *[f"- {item}" for item in analysis.recommended_chapters],
            "",
            "## Next Video Ideas",
            *[f"- {item}" for item in analysis.next_video_ideas],
            "",
        ]
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        return json_path, md_path

    def save_script(self, project_dir: Path, script: VideoScript) -> tuple[Path, Path]:
        json_path = project_dir / "script.json"
        md_path = project_dir / "script.md"
        json_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

        md_lines = [
            f"# {script.working_title}",
            "",
            f"- **Topic:** {script.topic}",
            f"- **Target Audience:** {script.target_audience}",
            f"- **Tone:** {script.tone}",
            f"- **Estimated Duration:** ~{script.estimated_duration_minutes:.1f} min",
            "",
            "## Hook (0:00 - 0:20)",
            script.hook,
            "",
            "## Intro",
            script.intro,
            "",
            "## Main Sections",
        ]
        for idx, section in enumerate(script.sections, start=1):
            md_lines.extend(
                [
                    f"### {idx}. {section.heading} (~{section.duration_seconds}s)",
                    section.narration,
                    "",
                    f"- **Visual Cue:** {section.visual_cue or 'N/A'}",
                    f"- **On-Screen Text:** {section.on_screen_text or 'N/A'}",
                    "",
                ]
            )
        md_lines.extend(
            [
                "## Outro & Call to Action",
                script.outro_cta,
                "",
                "## B-Roll & Asset Checklist",
                *[f"- [ ] {item}" for item in script.b_roll_checklist],
                "",
            ]
        )
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        return json_path, md_path

    def save_seo(self, project_dir: Path, seo: SEOPackage) -> tuple[Path, Path]:
        json_path = project_dir / "seo.json"
        md_path = project_dir / "seo.md"
        json_path.write_text(seo.model_dump_json(indent=2), encoding="utf-8")

        md_lines = [
            "# YouTube SEO & Packaging",
            "",
            "## Title Options",
            *[f"{i}. {t}" for i, t in enumerate(seo.title_options, start=1)],
            "",
            "## Description",
            seo.description,
            "",
            "## Tags",
            ", ".join(seo.tags),
            "",
            "## Hashtags",
            " ".join(seo.hashtags),
            "",
            "## Pinned Comment Idea",
            seo.pinned_comment,
            "",
        ]
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        return json_path, md_path

    def save_thumbnail_concepts(
        self, project_dir: Path, concepts: list[ThumbnailConcept]
    ) -> Path:
        path = project_dir / "thumbnail_prompts.json"
        payload = [c.model_dump(mode="json") for c in concepts]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def save_workflow_state(self, state: WorkflowState) -> Path:
        project_dir = Path(state.project_dir)
        project_dir.mkdir(parents=True, exist_ok=True)
        path = project_dir / "workflow_state.json"
        path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        return path

    def list_projects(self) -> list[dict[str, str]]:
        """List discovered project directories and their latest status if available."""
        projects: list[dict[str, str]] = []
        if not self.base_output_dir.exists():
            return projects
        for entry in sorted(self.base_output_dir.iterdir()):
            if not entry.is_dir():
                continue
            state_file = entry / "workflow_state.json"
            status = "created"
            goal = ""
            updated_at = ""
            if state_file.exists():
                try:
                    data = json.loads(state_file.read_text(encoding="utf-8"))
                    status = str(data.get("status", "unknown"))
                    goal = str(data.get("goal", ""))
                    updated_at = str(data.get("updated_at", ""))
                except (OSError, json.JSONDecodeError):
                    status = "corrupt"
            projects.append(
                {
                    "slug": entry.name,
                    "path": str(entry),
                    "status": status,
                    "goal": goal,
                    "updated_at": updated_at,
                }
            )
        return projects


class StateStore:
    """SQLite persistence for workflow runs and tool execution history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    project_slug TEXT NOT NULL,
                    project_dir TEXT NOT NULL,
                    input_value TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_step INTEGER NOT NULL DEFAULT 0,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_slug ON workflow_runs(project_slug);
                CREATE INDEX IF NOT EXISTS idx_runs_updated ON workflow_runs(updated_at DESC);
                """
            )

    def save_state(self, state: WorkflowState) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_runs (
                    run_id, project_slug, project_dir, input_value, input_type,
                    goal, status, current_step, state_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    current_step = excluded.current_step,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (
                    state.run_id,
                    state.project_slug,
                    state.project_dir,
                    state.input_value,
                    state.input_type.value,
                    state.goal,
                    state.status.value,
                    state.current_step,
                    state.model_dump_json(),
                    state.created_at.isoformat(),
                    state.updated_at.isoformat(),
                ),
            )

    def get_run(self, run_id: str) -> WorkflowState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM workflow_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if not row:
            return None
        return WorkflowState.model_validate_json(row["state_json"])

    def get_latest_for_project(self, project_slug: str) -> WorkflowState | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT state_json FROM workflow_runs
                WHERE project_slug = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (project_slug,),
            ).fetchone()
        if not row:
            return None
        return WorkflowState.model_validate_json(row["state_json"])

    def list_runs(self, limit: int = 20) -> list[dict[str, str | int]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, project_slug, input_type, status, current_step, updated_at, goal
                FROM workflow_runs
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_by_status(self) -> dict[str, int]:
        counts = {s.value: 0 for s in WorkflowStatus}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM workflow_runs GROUP BY status"
            ).fetchall()
        for row in rows:
            counts[row["status"]] = row["cnt"]
        return counts
