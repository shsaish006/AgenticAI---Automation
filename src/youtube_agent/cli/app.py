"""Typer CLI entrypoint for YouTube Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from youtube_agent import __version__
from youtube_agent.models.schemas import WorkflowState
from youtube_agent.services.ffmpeg_service import FFmpegNotAvailableError
from youtube_agent.services.image_service import ImageConfigurationError
from youtube_agent.services.llm_service import LLMConfigurationError
from youtube_agent.services.storage import ProjectStorage, StateStore
from youtube_agent.services.tts_service import TTSServiceError
from youtube_agent.utils.config import Settings, reload_settings
from youtube_agent.utils.logging import setup_logging
from youtube_agent.utils.text import extract_video_id
from youtube_agent.workflows.engine import WorkflowEngine

app = typer.Typer(
    name="youtube-agent",
    help="Agentic CLI platform for YouTube research, scripting, thumbnails, and media workflows.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _init_runtime(verbose: bool = False) -> tuple[Settings, WorkflowEngine]:
    settings = reload_settings()
    setup_logging("DEBUG" if verbose else settings.log_level)
    engine = WorkflowEngine(settings)
    return settings, engine


def _render_state_summary(state: WorkflowState) -> None:
    """Print a structured Rich summary of the workflow outcome and generated files."""
    table = Table(title=f"Project Summary: {state.project_slug}", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Details", style="white")

    table.add_row("Run ID", state.run_id)
    table.add_row("Status", f"[bold green]{state.status.value}[/]" if state.status.value == "completed" else f"[bold yellow]{state.status.value}[/]")
    table.add_row("Project Dir", state.project_dir)
    if state.metadata:
        table.add_row("Source Video", f"{state.metadata.title} ({state.metadata.channel})")
    if state.transcript:
        table.add_row(
            "Transcript",
            f"{len(state.transcript.segments)} segments ({state.transcript.language}, {state.transcript.source})",
        )
    if state.analysis:
        table.add_row("Analysis Topic", state.analysis.core_topic)
    if state.script:
        table.add_row(
            "Script",
            f"{state.script.working_title} (~{state.script.estimated_duration_minutes:.1f} min, {len(state.script.sections)} sections)",
        )
    if state.seo and state.seo.title_options:
        table.add_row("Top SEO Title", state.seo.title_options[0])
    if state.thumbnails:
        paths = "\n".join(t.final_image_path for t in state.thumbnails)
        table.add_row("Thumbnails", paths)
    if state.voiceover:
        table.add_row(
            "Voiceover",
            f"{state.voiceover.audio_path} ({state.voiceover.provider}/{state.voiceover.voice})",
        )
    if state.short_clips:
        clips_txt = "\n".join(
            f"#{c.clip_index} [{c.start_seconds:.1f}s-{c.end_seconds:.1f}s] {c.hook_title}"
            for c in state.short_clips
        )
        table.add_row("Short Selections", clips_txt)
    if state.media_artifacts:
        media_lines = "\n".join(f"[{a.kind}] {a.file_path}" for a in state.media_artifacts)
        table.add_row("Media Artifacts", media_lines)
    if state.errors:
        table.add_row("Warnings / Errors", "\n".join(state.errors))

    console.print(table)

    if state.history:
        trace = Table(title="Agent Tool Trace", show_header=True)
        trace.add_column("Step", style="dim", justify="right")
        trace.add_column("Tool", style="magenta")
        trace.add_column("Outcome", style="white")
        trace.add_column("Time", style="dim", justify="right")
        for rec in state.history:
            badge = "[green]OK[/]" if rec.success else "[red]FAIL[/]"
            trace.add_row(
                str(rec.step),
                rec.tool_name,
                f"{badge} {rec.output_summary}",
                f"{rec.duration_ms}ms",
            )
        console.print(trace)

    if state.final_summary:
        console.print(Panel(state.final_summary, title="Summary", border_style="green"))


def _handle_error(exc: Exception) -> None:
    title = "Error"
    hint = str(exc)
    if isinstance(exc, (LLMConfigurationError, ImageConfigurationError)):
        title = "Configuration Required"
    elif isinstance(exc, FFmpegNotAvailableError):
        title = "FFmpeg Not Found"
    elif isinstance(exc, TTSServiceError):
        title = "Media / TTS Error"
    console.print(Panel(hint, title=title, border_style="red"))
    raise typer.Exit(code=1)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"youtube-agent v{__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            help="Show youtube-agent version and exit.",
            is_eager=True,
        ),
    ] = False,
) -> None:
    """YouTube Agent CLI root callback."""


def _format_seconds(seconds: float | int | None) -> str:
    if seconds is None:
        return "Unknown"
    sec = round(seconds)
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


@app.command("studio")
@app.command("transcribe")
def studio(
    video_url: Annotated[
        str | None,
        typer.Argument(help="Optional YouTube video URL. If omitted, prompts interactively."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Number of transcript snippets to preview in terminal (0 for all)."),
    ] = 40,
    project: Annotated[
        str | None,
        typer.Option("--project", "-p", help="Custom project folder name."),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable debug logging."),
    ] = False,
) -> None:
    """Interactively paste any YouTube video URL to print its transcript, metadata, and control the video."""
    _, engine = _init_runtime(verbose)

    if not video_url or not video_url.strip():
        console.print(
            Panel.fit(
                "[bold cyan]YouTube Agent — Interactive Video Studio[/]\n"
                "[dim]Paste any YouTube link to extract its transcript into your terminal and control actions.[/]",
                border_style="cyan",
            )
        )
        video_url = Prompt.ask("[bold yellow]Paste your YouTube video URL[/]")

    url = video_url.strip()
    video_id = extract_video_id(url)
    if not video_id:
        console.print(
            f"[bold red]Invalid YouTube URL:[/] '{url}'. "
            "Please provide a valid youtube.com or youtu.be link."
        )
        raise typer.Exit(code=1)

    slug, project_dir = engine.storage.ensure_project_dir(project or f"video-{video_id}")

    with console.status("[cyan]Extracting video details & transcript...[/]") as status:
        try:
            status.update("[cyan]1/2: Extracting video metadata...[/]")
            metadata = engine.youtube.fetch_metadata(url)
            engine.storage.save_metadata(project_dir, metadata)
        except Exception as exc:
            from youtube_agent.models.schemas import VideoMetadata
            metadata = VideoMetadata(video_id=video_id, url=url, title=f"YouTube Video {video_id}")
            console.print(f"[dim yellow]Notice:[/] Could not fetch full metadata ({exc}); proceeding with ID.")

        try:
            status.update("[cyan]2/2: Extracting transcript segments...[/]")
            transcript = engine.youtube.extract_transcript(url)
            engine.storage.save_transcript(project_dir, transcript)
        except Exception as exc:
            console.print(
                Panel(
                    f"Could not retrieve transcript for {url}:\n{exc}\n\n"
                    "The video might not have captions enabled.",
                    title="Transcript Unavailable",
                    border_style="red",
                )
            )
            raise typer.Exit(code=1) from None

    # 1. Video Overview Table
    v_table = Table(title=f"Video Overview: {metadata.title}", show_header=True)
    v_table.add_column("Field", style="cyan", no_wrap=True)
    v_table.add_column("Details", style="white")

    v_table.add_row("Title", metadata.title)
    v_table.add_row("Channel", f"{metadata.channel} (ID: {metadata.channel_id or 'N/A'})")
    v_table.add_row("Duration", _format_seconds(metadata.duration_seconds))
    if metadata.view_count is not None:
        v_table.add_row("Views", f"{metadata.view_count:,}")
    if metadata.upload_date:
        v_table.add_row("Uploaded", str(metadata.upload_date))
    if metadata.tags:
        v_table.add_row("Tags", ", ".join(metadata.tags[:10]))
    v_table.add_row("Project Directory", str(project_dir))
    v_table.add_row("Transcript File", str(project_dir / "transcript.txt"))
    console.print(v_table)

    # 2. Terminal Transcript Viewer
    words = len(transcript.full_text.split())
    read_mins = round(words / 150.0, 1)

    t_table = Table(
        title=(
            f"Transcript ({len(transcript.segments)} segments | ~{words} words | "
            f"~{read_mins}m reading time | lang={transcript.language})"
        ),
        show_header=True,
    )
    t_table.add_column("Time", style="bold cyan", no_wrap=True, justify="right")
    t_table.add_column("Spoken Text", style="white")

    display_segments = transcript.segments if limit <= 0 else transcript.segments[:limit]
    for seg in display_segments:
        ts = _format_seconds(seg.start)
        t_table.add_row(f"[{ts}]", seg.text)

    console.print(t_table)
    if 0 < limit < len(transcript.segments):
        remaining = len(transcript.segments) - limit
        console.print(
            f"[dim]Showing first {limit} segments ({remaining} more available). "
            f"Complete transcript saved to [bold cyan]{project_dir / 'transcript.txt'}[/][/]\n"
        )

    # 3. Interactive Video Control Menu
    while True:
        console.print("[bold cyan]Video Control Menu — Choose an action:[/]")
        console.print("  [1] 📋 Print entire full transcript text to terminal")
        console.print("  [2] ✂️  Create 9:16 vertical Short (.mp4) with auto-captions")
        console.print("  [3] 🎵 Extract audio (.mp3)")
        console.print("  [4] 📥 Download source video (.mp4)")
        console.print("  [5] 📝 Generate high-retention script + SEO metadata")
        console.print("  [6] 🎬 Render 1080p faceless video simulation with AI voiceover")
        console.print("  [0] 🚪 Exit")

        choice = Prompt.ask(
            "Choose an action",
            choices=["0", "1", "2", "3", "4", "5", "6"],
            default="0",
        )
        if choice == "0":
            console.print(f"[green]Exited studio. All files saved in:[/] {project_dir}")
            break
        elif choice == "1":
            for seg in transcript.segments:
                console.print(f"[bold cyan][{_format_seconds(seg.start)}][/] {seg.text}")
        elif choice == "2":
            clips = int(Prompt.ask("How many Shorts clips?", choices=["1", "2", "3"], default="2"))
            with console.status("[cyan]Rendering vertical Shorts with captions...[/]") as s:
                state = engine.create_shorts(
                    url,
                    max_clips=clips,
                    project_name=slug,
                    progress_hook=lambda m: s.update(f"[cyan]{m}[/]"),
                )
            _render_state_summary(state)
        elif choice == "3":
            with console.status("[cyan]Extracting MP3 audio...[/]"):
                state = engine.process_video(url, audio_only=True, project_name=slug)
            _render_state_summary(state)
        elif choice == "4":
            with console.status("[cyan]Downloading MP4 video...[/]"):
                state = engine.process_video(url, audio_only=False, project_name=slug)
            _render_state_summary(state)
        elif choice == "5":
            dur = float(Prompt.ask("Target script duration (minutes)", default="5.0"))
            with console.status("[cyan]Generating script and SEO...[/]") as s:
                state = engine.generate_script(
                    topic=metadata.title,
                    duration_minutes=dur,
                    project_name=slug,
                    progress_hook=lambda m: s.update(f"[cyan]{m}[/]"),
                )
            _render_state_summary(state)
        elif choice == "6":
            with console.status("[cyan]Rendering 1080p video simulation...[/]") as s:
                state = engine.render_faceless_video(
                    url,
                    duration_minutes=2.0,
                    project_name=slug,
                    progress_hook=lambda m: s.update(f"[cyan]{m}[/]"),
                )
            _render_state_summary(state)


@app.command()
def analyze(
    video_url: Annotated[str, typer.Argument(help="YouTube video URL to analyze.")],
    project: Annotated[str | None, typer.Option("--project", "-p", help="Custom project folder name.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Extract metadata & transcript from a YouTube URL and generate AI analysis."""
    _, engine = _init_runtime(verbose)
    try:
        with console.status("[cyan]Starting video analysis...[/]") as status:
            state = engine.analyze_video(
                video_url,
                project_name=project,
                progress_hook=lambda msg: status.update(f"[cyan]{msg}[/]"),
            )
        _render_state_summary(state)
    except Exception as exc:
        _handle_error(exc)


@app.command("generate-script")
def generate_script(
    topic: Annotated[str, typer.Argument(help="Topic or working title for the video script.")],
    duration: Annotated[float, typer.Option("--duration", "-d", help="Target duration in minutes.")] = 8.0,
    tone: Annotated[str, typer.Option("--tone", help="Narrative tone of the script.")] = "engaging, insightful, and practical",
    audience: Annotated[str, typer.Option("--audience", help="Target audience description.")] = "tech and creator audience",
    no_seo: Annotated[bool, typer.Option("--no-seo", help="Skip generating SEO titles/tags/description.")] = False,
    project: Annotated[str | None, typer.Option("--project", "-p", help="Custom project folder name.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Generate a structured YouTube script and SEO metadata package for a topic."""
    _, engine = _init_runtime(verbose)
    try:
        with console.status("[cyan]Generating script...[/]") as status:
            state = engine.generate_script(
                topic=topic,
                duration_minutes=duration,
                tone=tone,
                audience=audience,
                include_seo=not no_seo,
                project_name=project,
                progress_hook=lambda msg: status.update(f"[cyan]{msg}[/]"),
            )
        _render_state_summary(state)
    except Exception as exc:
        _handle_error(exc)


@app.command("generate-thumbnail")
def generate_thumbnail(
    topic: Annotated[str, typer.Argument(help="Video topic or title for thumbnail generation.")],
    variations: Annotated[int, typer.Option("--variations", "-n", min=1, max=4, help="Number of thumbnail variations.")] = 2,
    text_overlay: Annotated[str | None, typer.Option("--text-overlay", "-t", help="Explicit bold overlay text for variation 1.")] = None,
    style: Annotated[str | None, typer.Option("--style", "-s", help="Visual art direction style.")] = None,
    no_overlay: Annotated[bool, typer.Option("--no-overlay", help="Save clean generated artwork without Pillow text overlay.")] = False,
    project: Annotated[str | None, typer.Option("--project", "-p", help="Custom project folder name.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Craft thumbnail prompts and generate real YouTube thumbnail images locally."""
    _, engine = _init_runtime(verbose)
    try:
        with console.status("[cyan]Designing and rendering thumbnails...[/]") as status:
            state = engine.generate_thumbnails(
                topic=topic,
                variations=variations,
                overlay_text=text_overlay,
                style=style,
                apply_overlay=not no_overlay,
                project_name=project,
                progress_hook=lambda msg: status.update(f"[cyan]{msg}[/]"),
            )
        _render_state_summary(state)
    except Exception as exc:
        _handle_error(exc)


@app.command("process-video")
def process_video(
    video_url: Annotated[str, typer.Argument(help="YouTube video URL to download and process.")],
    audio_only: Annotated[bool, typer.Option("--audio-only", help="Download best audio stream only.")] = False,
    extract_audio: Annotated[bool, typer.Option("--extract-audio", help="Extract MP3 audio via FFmpeg.")] = False,
    clip_start: Annotated[float | None, typer.Option("--clip-start", help="Optional clip start time (seconds).")] = None,
    clip_duration: Annotated[float | None, typer.Option("--clip-duration", help="Optional clip duration (seconds).")] = None,
    normalize: Annotated[bool, typer.Option("--normalize", help="Normalize audio loudness via FFmpeg.")] = False,
    project: Annotated[str | None, typer.Option("--project", "-p", help="Custom project folder name.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Download YouTube media via yt-dlp and optionally process clips/audio via FFmpeg."""
    _, engine = _init_runtime(verbose)
    try:
        with console.status("[cyan]Processing video media...[/]") as status:
            state = engine.process_video(
                url=video_url,
                audio_only=audio_only,
                extract_audio=extract_audio,
                clip_start=clip_start,
                clip_duration=clip_duration,
                normalize=normalize,
                project_name=project,
                progress_hook=lambda msg: status.update(f"[cyan]{msg}[/]"),
            )
        _render_state_summary(state)
    except Exception as exc:
        _handle_error(exc)


@app.command("create-project")
def create_project(
    topic: Annotated[str, typer.Argument(help="Project topic or name.")],
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Initialize an organized output project directory and register it in SQLite."""
    _, engine = _init_runtime(verbose)
    state = engine.create_project(topic)
    _render_state_summary(state)


@app.command()
def run(
    topic_or_url: Annotated[str, typer.Argument(help="YouTube URL or video topic to automate.")],
    variations: Annotated[int, typer.Option("--variations", "-n", min=1, max=4, help="Thumbnail variations to generate.")] = 2,
    no_overlay: Annotated[bool, typer.Option("--no-overlay", help="Disable Pillow text overlay on thumbnails.")] = False,
    include_media: Annotated[bool, typer.Option("--include-media", help="Also download media & extract MP3 (for YouTube URLs).")] = False,
    render_video: Annotated[bool, typer.Option("--render-video", help="Also synthesize TTS voiceover and render 1080p MP4.")] = False,
    create_shorts: Annotated[bool, typer.Option("--create-shorts", help="Also create 9:16 vertical Shorts (for YouTube URLs).")] = False,
    project: Annotated[str | None, typer.Option("--project", "-p", help="Custom project folder name.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Autonomously orchestrate the full YouTube automation workflow from a URL or topic."""
    _, engine = _init_runtime(verbose)
    try:
        with console.status("[cyan]Orchestrator initializing...[/]") as status:
            state = engine.run_autonomous(
                topic_or_url=topic_or_url,
                variations=variations,
                apply_overlay=not no_overlay,
                include_media=include_media,
                render_video=render_video,
                create_shorts=create_shorts,
                project_name=project,
                progress_hook=lambda msg: status.update(f"[cyan]{msg}[/]"),
            )
        _render_state_summary(state)
    except Exception as exc:
        _handle_error(exc)


@app.command("render-video")
def render_video_cmd(
    topic_or_url: Annotated[str, typer.Argument(help="Topic or YouTube URL to render into a faceless MP4.")],
    variations: Annotated[int, typer.Option("--variations", "-n", min=1, max=4, help="Scene/thumbnail variations.")] = 2,
    duration: Annotated[float, typer.Option("--duration", "-d", help="Target script duration in minutes.")] = 4.0,
    voice: Annotated[str | None, typer.Option("--voice", help="Override TTS voice name.")] = None,
    no_subtitles: Annotated[bool, typer.Option("--no-subtitles", help="Disable burned-in SRT subtitles.")] = False,
    project: Annotated[str | None, typer.Option("--project", "-p", help="Custom project folder name.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Generate script, visuals, TTS voiceover, captions, and render a 1080p faceless MP4."""
    _, engine = _init_runtime(verbose)
    try:
        with console.status("[cyan]Running faceless video pipeline...[/]") as status:
            state = engine.render_faceless_video(
                topic_or_url=topic_or_url,
                variations=variations,
                duration_minutes=duration,
                voice=voice,
                burn_subtitles=not no_subtitles,
                project_name=project,
                progress_hook=lambda msg: status.update(f"[cyan]{msg}[/]"),
            )
        _render_state_summary(state)
    except Exception as exc:
        _handle_error(exc)


@app.command("create-shorts")
def create_shorts_cmd(
    video_url: Annotated[str, typer.Argument(help="YouTube video URL to clip into 9:16 Shorts.")],
    max_clips: Annotated[int, typer.Option("--clips", "-c", min=1, max=3, help="Number of Shorts to generate.")] = 2,
    no_subtitles: Annotated[bool, typer.Option("--no-subtitles", help="Disable burned-in transcript captions.")] = False,
    project: Annotated[str | None, typer.Option("--project", "-p", help="Custom project folder name.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Select viral moments with AI and render 9:16 vertical captioned YouTube Shorts."""
    _, engine = _init_runtime(verbose)
    try:
        with console.status("[cyan]Creating vertical Shorts...[/]") as status:
            state = engine.create_shorts(
                url=video_url,
                max_clips=max_clips,
                burn_subtitles=not no_subtitles,
                project_name=project,
                progress_hook=lambda msg: status.update(f"[cyan]{msg}[/]"),
            )
        _render_state_summary(state)
    except Exception as exc:
        _handle_error(exc)


@app.command()
def projects(
    limit: Annotated[int, typer.Option("--limit", "-l", help="Maximum runs to display.")] = 15,
) -> None:
    """List saved projects and recent agent workflow runs."""
    settings = reload_settings()
    storage = ProjectStorage(settings.output_dir)
    store = StateStore(settings.database_path)

    runs = store.list_runs(limit=limit)
    if runs:
        table = Table(title="Recent Workflow Runs")
        table.add_column("Run ID", style="cyan", no_wrap=True)
        table.add_column("Project", style="white", no_wrap=True)
        table.add_column("Type", style="dim")
        table.add_column("Status")
        table.add_column("Steps", justify="right")
        table.add_column("Updated", style="dim")
        for r in runs:
            table.add_row(
                str(r["run_id"]),
                str(r["project_slug"]),
                str(r["input_type"]),
                str(r["status"]),
                str(r["current_step"]),
                str(r["updated_at"])[:19],
            )
        console.print(table)
    else:
        discovered = storage.list_projects()
        if not discovered:
            console.print("[yellow]No projects or runs found yet.[/]")
            return
        for item in discovered:
            console.print(f"- {item['slug']} ({item['status']}) -> {item['path']}")


@app.command()
def inspect(
    project_slug: Annotated[str, typer.Argument(help="Project folder slug to inspect.")],
) -> None:
    """Inspect workflow state and generated artifacts for a project."""
    settings = reload_settings()
    store = StateStore(settings.database_path)
    state = store.get_latest_for_project(project_slug)
    if state is None:
        state_file = Path(settings.output_dir) / project_slug / "workflow_state.json"
        if not state_file.exists():
            console.print(f"[red]Project '{project_slug}' not found.[/]")
            raise typer.Exit(code=1)
        state = WorkflowState.model_validate_json(state_file.read_text(encoding="utf-8"))
    _render_state_summary(state)


@app.command()
def doctor() -> None:
    """Check environment configuration, API credentials, and external tools."""
    settings = reload_settings()
    table = Table(title="YouTube Agent Environment Check")
    table.add_column("Component", style="cyan")
    table.add_column("Status")
    table.add_column("Details", style="dim")

    llm_ok = settings.has_llm_credentials()
    img_ok = settings.has_image_credentials()
    ffmpeg_bin = settings.resolve_ffmpeg()
    ffprobe_bin = settings.resolve_ffprobe()

    table.add_row(
        "LLM Provider",
        "[green]Ready[/]" if llm_ok else "[red]Missing Key[/]",
        f"provider={settings.llm_provider}, model={settings.gemini_model if settings.llm_provider == 'gemini' else settings.openai_model}",
    )
    table.add_row(
        "Image Provider",
        "[green]Ready[/]" if img_ok else "[red]Missing Key[/]",
        f"provider={settings.image_provider}, model={settings.gemini_image_model if settings.image_provider in ('gemini', 'imagen') else settings.openai_image_model}",
    )
    table.add_row(
        "FFmpeg",
        "[green]Available[/]" if ffmpeg_bin else "[yellow]Not Found[/]",
        ffmpeg_bin or "Optional unless running video/audio processing (`winget install Gyan.FFmpeg`)",
    )
    table.add_row(
        "FFprobe",
        "[green]Available[/]" if ffprobe_bin else "[yellow]Not Found[/]",
        ffprobe_bin or "Bundled with FFmpeg",
    )
    table.add_row(
        "TTS Voiceover",
        "[green]Ready[/]" if settings.tts_provider == "edge" or settings.openai_api_key else "[red]Missing Key[/]",
        f"provider={settings.tts_provider}, voice={settings.tts_voice if settings.tts_provider == 'edge' else settings.openai_tts_voice}",
    )
    table.add_row("Output Directory", "[green]Ready[/]", str(settings.output_dir.resolve()))
    table.add_row("SQLite State DB", "[green]Ready[/]", str(settings.database_path.resolve()))
    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
