# YouTube Agent

An independent, CLI-driven **agentic YouTube video automation platform** built from scratch in Python. Give it a YouTube URL or a topic, and it autonomously plans and executes research, transcript extraction, AI analysis, scriptwriting, SEO packaging, real AI thumbnail generation, and FFmpeg media processing—storing every asset in an organized project folder with SQLite workflow state tracking.

## Architecture

```
youtube-agent/
├── src/youtube_agent/
│   ├── cli/          # Typer CLI commands & Rich terminal UI
│   ├── agents/       # OrchestratorAgent (tool-calling loop) + specialized agents
│   ├── tools/        # ToolRegistry & BaseTool wrappers exposed to the orchestrator
│   ├── workflows/    # WorkflowEngine coordinating autonomous & targeted runs
│   ├── services/     # YouTube (yt-dlp + transcripts), LLM, ImageGen + Pillow, FFmpeg, Storage/SQLite
│   ├── models/       # Pydantic v2 schemas for metadata, transcripts, scripts, SEO, thumbnails, state
│   └── utils/        # Settings (pydantic-settings), Rich logging, URL/JSON helpers
├── assets/           # Optional static assets (fonts, branding)
├── outputs/          # Per-project output folders + youtube_agent.db
└── tests/            # Pytest unit, service, orchestrator, and CLI integration tests
```

### How the Agentic Loop Works

1. `WorkflowEngine.run_autonomous()` initializes a `WorkflowState` and project folder (`outputs/<project_slug>/`), persisted in SQLite (`outputs/youtube_agent.db`).
2. `OrchestratorAgent` inspects the current state (which artifacts already exist, recent tool calls, and any errors) and queries the configured LLM's native function/tool-calling API (`Gemini` or `OpenAI`).
3. The agent selects and executes tools from `ToolRegistry`:
   - `fetch_video_metadata` (`yt-dlp`)
   - `extract_transcript` (`youtube-transcript-api` with `yt-dlp` subtitle fallback)
   - `analyze_video_content` (`VideoResearchAgent`)
   - `generate_script` (`ContentWriterAgent`)
   - `generate_seo_metadata` (`ContentWriterAgent`)
   - `craft_thumbnail_prompts` (`ThumbnailDirectorAgent`)
   - `generate_thumbnail_image` (Google Imagen / Gemini Image or OpenAI `gpt-image-1` / `dall-e-3` + 1280x720 Pillow compositor)
   - `download_media` (`yt-dlp`)
   - `process_video_media` (`FFmpeg`)
4. If a non-critical tool fails (for example, captions are disabled on a video), the agent logs the failure, adapts on the next step (e.g., analyzes from metadata/description), and avoids infinite retry loops.

## Setup & Installation

### 1. Create a virtual environment & install

```powershell
cd youtube-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

*(On macOS/Linux: `source .venv/bin/activate`)*

### 2. Configure API Keys (`.env`)

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Set at least one LLM + Image provider:

- **Google Gemini + Imagen (Default)**:
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your-gemini-api-key
  GEMINI_MODEL=gemini-3.8-flash

  IMAGE_PROVIDER=gemini
  GEMINI_IMAGE_MODEL=gemini-3.1-flash-image
  ```
- **OpenAI**:
  ```env
  LLM_PROVIDER=openai
  OPENAI_API_KEY=sk-...
  OPENAI_MODEL=gpt-4o-mini

  IMAGE_PROVIDER=openai
  OPENAI_IMAGE_MODEL=gpt-image-1
  ```

### 3. Optional: Install FFmpeg (for `process-video` media operations)

- Windows: `winget install Gyan.FFmpeg`
- macOS: `brew install ffmpeg`
- Linux: `sudo apt install ffmpeg`

Verify everything with:

```bash
youtube-agent doctor
```

## CLI Commands

```bash
# Interactive studio: paste any YouTube link, view transcript in terminal, and control video
youtube-agent studio
# or pass the URL directly:
youtube-agent transcribe "https://www.youtube.com/watch?v=VIDEO_ID"

# Full autonomous agentic pipeline from a topic or YouTube URL
youtube-agent run "How AI Agents Automate Video Production"
youtube-agent run "https://www.youtube.com/watch?v=VIDEO_ID" --variations 2

# Analyze a YouTube video (metadata + transcript + strategic breakdown)
youtube-agent analyze "https://www.youtube.com/watch?v=VIDEO_ID"

# Generate a production-ready script + SEO titles/description/tags
youtube-agent generate-script "Building Agentic CLIs in Python" --duration 10 --tone "practical and crisp"

# Generate real AI thumbnails (1280x720 PNG) with optional bold text overlays
youtube-agent generate-thumbnail "Python AI Agents" --variations 2 --text-overlay "BUILD REAL AGENTS"

# Full faceless 1080p MP4 video assembly (script + visuals + neural TTS + captions + FFmpeg)
youtube-agent render-video "How AI Agents Work in Python" --duration 4

# Repurpose an existing YouTube video into 9:16 vertical captioned Shorts
youtube-agent create-shorts "https://www.youtube.com/watch?v=VIDEO_ID" --clips 2

# Download & process media with yt-dlp + FFmpeg
youtube-agent process-video "https://www.youtube.com/watch?v=VIDEO_ID" --extract-audio --clip-start 10 --clip-duration 30

# Project & state inspection
youtube-agent create-project "AI Documentary Series"
youtube-agent projects
youtube-agent inspect ai-documentary-series
```

## Running Tests & Linting

```bash
pytest
ruff check src tests
```
