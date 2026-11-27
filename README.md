# 🎬 YouTube Agent Automation

> **Autonomous AI Video Intelligence, Content Synthesis, and Media Production Platform**  
> *Transform any YouTube video or topic prompt into transcripts, strategic breakdowns, scripts, SEO metadata, AI thumbnails, and rendered 1080p MP4 videos & 9:16 Shorts—completely from your terminal.*

[![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://python.org)
[![CLI](https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-purple.svg)](https://typer.tiangolo.com/)
[![FFmpeg](https://img.shields.io/badge/Media-FFmpeg%20%2B%20yt--dlp-green.svg)](https://ffmpeg.org)
[![AI Orchestration](https://img.shields.io/badge/Agent-Autonomous%20Tool--Calling-orange.svg)](#how-the-agentic-loop-works)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

---

## 📌 What Is This Platform For?

Creating, analyzing, and repurposing video content is notoriously slow:
- **Watching and taking notes** on 30-to-60-minute technical videos or podcasts takes hours.
- **Transcribing and formatting** timestamps manually is tedious.
- **Repurposing long-form videos into vertical Shorts** requires video editing suites, manual cutting, and subtitle burning.
- **Producing faceless video explainers** requires writing scripts, recording voiceovers, designing slides, syncing audio, and rendering MP4s with complex video editors.
- **Designing high-CTR thumbnails and writing SEO metadata** requires switching between multiple paid SaaS tools.

### 💡 The Solution: `youtube-agent`
`youtube-agent` is an all-in-one, local-first **Python Agentic CLI Platform** that automates the entire video lifecycle through autonomous tool-calling AI agents and an interactive terminal studio:

1. **Interactive Terminal Studio (`youtube-agent studio`)**: Paste any YouTube link to immediately extract metadata, display full timestamped transcripts, view key takeaways, and access a 6-option interactive control menu directly in your shell.
2. **Autonomous Tool-Calling Orchestrator (`youtube-agent run`)**: Give the agent an open-ended goal (e.g., `"Analyze https://... and produce a 10-minute script with SEO and thumbnails"`). The agent autonomously plans, selects tools, inspects intermediate outputs, self-heals around API quota/caption limitations, and saves all deliverables into a project folder.
3. **Faceless 1080p MP4 Video Assembly (`youtube-agent render-video`)**: Generates structured scripts, renders high-contrast 1080p slide cards, synthesizes human-like neural voiceovers with Microsoft Edge TTS, auto-generates `.srt` subtitle files, and multiplexes audio/video into a ready-to-publish MP4 using FFmpeg.
4. **Automated 9:16 Shorts Generation (`youtube-agent create-shorts`)**: Downloads source videos, detects highlight chapters or intervals, crops to a 9:16 vertical canvas (1080x1920), and renders captioned vertical clips ready for YouTube Shorts, Instagram Reels, and TikTok.
5. **AI Thumbnail Studio (`youtube-agent generate-thumbnail`)**: Crafts visual hierarchy concepts and generates 1280x720 PNG thumbnails with high-contrast text overlays using Imagen/OpenAI or automated Pillow graphical canvas generation.

---

## 🏗️ Architecture & How It Works

```
youtube-agent/
├── src/youtube_agent/
│   ├── cli/             # Interactive Terminal Studio & Typer CLI Commands
│   ├── agents/          # OrchestratorAgent (LLM function-calling loop) + Specialized Sub-Agents
│   ├── tools/           # ToolRegistry (metadata, transcripts, scripts, SEO, thumbnails, TTS, FFmpeg)
│   ├── workflows/       # WorkflowEngine (autonomous state execution & targeted flows)
│   ├── services/        # YouTubeService, LLMService (Gemini/OpenAI), FFmpegService, TTSService, Storage
│   ├── models/          # Strict Pydantic v2 schemas for all payloads, artifacts & database states
│   └── utils/           # Settings loader, dynamic FFmpeg PATH discovery, Rich formatting
├── assets/              # Branding assets & fonts
├── outputs/             # Organized project folders (<project-slug>/) & SQLite workflow state (youtube_agent.db)
└── tests/               # 27 comprehensive unit, service, orchestrator & CLI tests
```

### 🧠 The Autonomous Tool-Calling Agent Loop

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Shell
    participant CLI as Typer CLI
    participant Engine as WorkflowEngine
    participant Orchestrator as OrchestratorAgent
    participant LLM as LLMService (Gemini / OpenAI)
    participant Registry as ToolRegistry
    participant Tools as Production Tools (yt-dlp, FFmpeg, TTS, Pillow)
    participant DB as SQLite Storage (youtube_agent.db)

    User->>CLI: youtube-agent run "Topic or Video URL"
    CLI->>Engine: run_autonomous(goal)
    Engine->>DB: create_project() & initialize WorkflowState
    loop Up to max_steps (default 15)
        Engine->>Orchestrator: plan_and_execute(state)
        Orchestrator->>LLM: plan_next_action(system_prompt, context_prompt, tool_schemas)
        LLM-->>Orchestrator: ToolCallDecision(action, tool, parameters, thought)
        alt action == "tool_call"
            Orchestrator->>Registry: get(tool).execute(**parameters)
            Registry->>Tools: Run underlying service (yt-dlp, TTS, FFmpeg, etc.)
            Tools-->>Registry: ToolResult(success, output, error, artifacts)
            Registry-->>Orchestrator: Result
            Orchestrator->>DB: update_step_state() & persist artifacts
        else action == "finish"
            Orchestrator-->>Engine: Completed!
        end
    end
    Engine->>User: Render final summary table & file links
```

---

## ⚡ Quickstart & Installation

### 1. Prerequisites
- **Python**: 3.11, 3.12, 3.13, or 3.14
- **FFmpeg**: Required for media operations, video rendering, and audio normalization:
  - **Windows**: `winget install Gyan.FFmpeg` *(Auto-discovered from WinGet packages & registry paths)*
  - **macOS**: `brew install ffmpeg`
  - **Linux**: `sudo apt install ffmpeg`

### 2. Setup Virtual Environment

```powershell
# Navigate into the project directory
cd youtube-agent

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# Install dependencies in editable mode
pip install -e ".[dev]"
```

### 3. Configure Credentials (`.env`)

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env     # Windows PowerShell
# cp .env.example .env          # macOS / Linux
```

Add your API key (Google Gemini is configured by default):

```env
# ==========================================
# LLM Provider Configuration
# ==========================================
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-gemini-api-key-here
GEMINI_MODEL=gemini-3.8-flash

# Automatic model fallback cascade handles rate limits:
# gemini-3.8-flash -> gemini-3.7-flash -> gemini-3.6-flash -> gemini-3.5-flash

# ==========================================
# Image Generation Provider
# ==========================================
IMAGE_PROVIDER=gemini
GEMINI_IMAGE_MODEL=gemini-3.1-flash-image

# (Optional: Use OpenAI instead)
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...
# OPENAI_MODEL=gpt-4o-mini
# IMAGE_PROVIDER=openai
# OPENAI_IMAGE_MODEL=gpt-image-1
```

Verify your setup with the diagnostic tool:

```powershell
youtube-agent doctor
```

---

## 🚀 Complete CLI Command Reference

### 1. Interactive Studio & Transcriber (`studio` / `transcribe`)
The fastest way to inspect and control any YouTube video from your terminal:

```powershell
# Launch interactive mode (prompts for URL)
youtube-agent studio

# Or provide the URL directly
youtube-agent transcribe "https://www.youtube.com/watch?v=JRcZPHOg7lE"
```

**Features provided in terminal:**
- Formatted video metadata (Channel, duration, view count, published date, tags)
- Full timestamped transcript (`[00:00 - 00:08] In this video...`)
- Executive summary & key concept bullets
- **Interactive Action Menu**:
  1. `[1] View Full Formatted Transcript`
  2. `[2] Run Autonomous AI Agent on this video`
  3. `[3] Generate a New Script & SEO derived from this video`
  4. `[4] Create 9:16 Vertical Shorts Clips with FFmpeg`
  5. `[5] Download Audio / Video Stream`
  6. `[6] Open Video in Browser`

---

### 2. Autonomous Multi-Step Agent (`run`)
Runs the full autonomous orchestrator on any topic or existing YouTube URL:

```powershell
# Autonomous pipeline from an idea
youtube-agent run "How AI Agents Automate Video Production in Python"

# Autonomous pipeline from a source video
youtube-agent run "https://www.youtube.com/watch?v=JRcZPHOg7lE" --variations 2 --max-steps 15
```

**Output Artifacts Generated (`outputs/<project-slug>/`):**
- `analysis.json`: Deep strategic content breakdown
- `script.md`: Production-ready script with timestamps and visual cues
- `seo.md`: Optimized titles, descriptions, chapters, and hashtags
- `thumbnail_prompts.json`: Visual composition concepts and prompt designs
- `thumbnail_1.png`: 1280x720 rendered thumbnail with bold text overlay
- `workflow_state.json`: Complete execution log and artifact registry

---

### 3. Faceless 1080p MP4 Video Assembly (`render-video`)
Synthesizes a full faceless 1080p video from scratch without needing a camera or manual editing:

```powershell
youtube-agent render-video "Understanding Agentic AI Workflows" --duration 5 --voice "en-US-ChristopherNeural"
```

**How It Assembles the Video:**
1. Generates a multi-section script with timing estimates.
2. Synthesizes crystal-clear neural narration using Microsoft Edge TTS.
3. Generates synchronized `.srt` subtitle captions.
4. Renders 1920x1080 high-contrast title and section slide cards via Pillow.
5. Multiplexes video slides, audio narration, and subtitles into a broadcast-ready 1080p MP4 file using FFmpeg.

---

### 4. Vertical 9:16 Shorts Generator (`create-shorts`)
Transforms any long-form video into vertical clips for YouTube Shorts, Reels, and TikTok:

```powershell
youtube-agent create-shorts "https://www.youtube.com/watch?v=JRcZPHOg7lE" --clips 2 --clip-duration 30
```

- Downloads highest-quality stream via `yt-dlp`.
- Crops to 9:16 vertical ratio (`1080x1920`) with center framing.
- Normalizes audio loudness to standard EBU R128 levels.
- Generates subtitle overlays burned directly into the clip.

---

### 5. Research & Scriptwriting Tools (`analyze` & `generate-script`)

```powershell
# Extract transcript, metadata, and strategic insights from any video
youtube-agent analyze "https://www.youtube.com/watch?v=JRcZPHOg7lE"

# Generate a high-retention script with custom duration and tone
youtube-agent generate-script "Building Autonomous Agents with Python" --duration 8 --tone "practical and fast-paced"
```

---

### 6. AI Thumbnail Studio (`generate-thumbnail`)

```powershell
# Generate 1280x720 thumbnails with bold text overlays
youtube-agent generate-thumbnail "Python AI Agents" --variations 2 --text-overlay "BUILD REAL AGENTS"
```

- Synthesizes image backgrounds via Google Imagen or OpenAI image models.
- **Smart Quota Fallback**: If the API key is on an unbilled free tier (where cloud image models return 429 quota limits), the tool automatically creates a high-resolution dark-mode visual slide card via Pillow so your pipeline never fails.
- Automatically composites bold, high-contrast, centered typography with drop-shadows.

---

### 7. Media Processing & FFmpeg Utilities (`process-video`)

```powershell
# Extract 320kbps MP3 audio from any YouTube video
youtube-agent process-video "https://www.youtube.com/watch?v=JRcZPHOg7lE" --extract-audio

# Cut a specific highlight clip from a video
youtube-agent process-video "https://www.youtube.com/watch?v=JRcZPHOg7lE" --clip-start 45 --clip-duration 30
```

---

### 8. Project & Database Inspection (`projects` & `inspect`)

```powershell
# List all generated projects and execution steps
youtube-agent projects

# Inspect artifacts and execution trace for a specific project
youtube-agent inspect how-ai-agents-use-tools-in-python
```

---

## 📋 Command Matrix Summary

| Command | Purpose | Key Flags | Default Output |
|---|---|---|---|
| `studio` | Interactive URL prompt, transcript viewer & control menu | None | Terminal UI + interactive actions |
| `transcribe` | Print formatted transcript & metadata directly for a URL | `URL` | Terminal transcript display |
| `run` | End-to-end autonomous agent workflow | `--max-steps`, `--variations` | `outputs/<project>/` complete package |
| `render-video` | Assemble 1080p faceless MP4 with TTS & captions | `--duration`, `--voice` | `outputs/<project>/faceless_video.mp4` |
| `create-shorts` | Crop & caption long-form video into 9:16 vertical clips | `--clips`, `--clip-duration` | `outputs/<project>/short_*.mp4` |
| `analyze` | Video transcript extraction & strategic analysis | `URL` | `outputs/<project>/analysis.json` |
| `generate-script` | Production script & SEO metadata | `--duration`, `--tone` | `outputs/<project>/script.md` |
| `generate-thumbnail`| 1280x720 AI thumbnail + text overlay | `--variations`, `--text-overlay` | `outputs/<project>/thumbnail_*.png` |
| `process-video` | Download, trim, or extract audio via FFmpeg | `--extract-audio`, `--clip-start`| `outputs/<project>/` audio/clip file |
| `doctor` | Diagnose Python, FFmpeg, and API key environment | None | Diagnostic status table |

---

## 🛠️ Testing & Code Quality

The codebase includes an exhaustive test suite covering all services, SQLite storage, CLI commands, and orchestrator planning loops:

```powershell
# Run the complete test suite (27 passing tests)
pytest

# Run linter checks
ruff check src tests
```

---

## 🔒 Security & Privacy

- **Zero Secret Leakage**: API keys and environment configurations are read strictly from local `.env` files or system environment variables.
- **Git Protection**: `.gitignore` strictly excludes `.env`, virtual environments (`.venv/`), local project outputs (`outputs/`), and SQLite databases (`*.db`).
- **No Third-Party Publishing Required**: Video publishing via OAuth is not required; all assets are rendered directly to your local disk.
