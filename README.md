# AutoReel Studio v2.0

Lightweight, GitHub-ready **Streamlit + FFmpeg + Pillow** AI Story Director & multi-track social reel generator engineered for **Streamlit Community Cloud** (2 CPU cores, 2.7 GB RAM, zero headless browser dependencies).

v2.0 inspects **all** uploaded media first — keyframes, rotation/aspect flags, dark/lens-block and blur defects, silence dead-air, optional transcripts, and reference BPM/palette — drafts an editable **JSON Edit Plan**, and renders strictly from the approved plan with a **decoupled continuous A-Roll audio spine**, **muted B-roll cutaways**, **mandatory ducked music (-14 LUFS)**, real darkened `boxblur=20:5` media backdrops, and **zero hardcoded placeholder text**.

---

## 5-Step Workflow

| Step | Tab | Core Module(s) | Purpose |
| :--- | :--- | :--- | :--- |
| 1 | **Upload & Triage** | `core/probe.py` | Upload raw videos, photos, logo, music, optional voiceover & reference reel. Preview 3-frame keyframe strips, rotation/blur warnings, and assign `Auto / A-Roll / B-Roll / Skip` roles. |
| 2 | **AI Director Plan** | `core/ai_director.py`, `core/reference_analyzer.py` | Run defect & trim scanning + reference BPM/palette analysis. Generate a strict JSON Edit Plan via **Gemini (`gemini-2.5-flash`)**, **OpenAI-compatible API** (OpenAI / Groq / OpenRouter / Ollama), or **deterministic fallback** when no key is provided. |
| 3 | **Review & Fine-Tune** | `core/caption_engine.py` | Edit story titles, credits, audio spine trim/speed, timeline segments, per-segment badges, and Hinglish caption pills with live RGBA pill + safe-zone preview over an uploaded frame. |
| 4 | **Audio & Render** | `core/audio_engine.py`, `core/composer.py` | Confirm music duck (`0.12`), swell (`0.65`), LPF (`1400 Hz`), target LUFS (`-14.0`), resolution, FPS, and transitions. Execute the approved JSON Edit Plan sequentially in a self-cleaning temp workspace. |
| 5 | **QA & Export** | `core/qa_report.py` | Preview final MP4, review automated QA scorecard (`blackdetect`, `freezedetect`, `silencedetect`, `ebur128`, `ffprobe` container check), and download MP4 + final JSON Edit Plan. |

---

## Repository Structure

```text
autoreel-studio/
├── app.py                     # 5-tab Streamlit Studio UI
├── packages.txt               # System dependency for Streamlit Cloud: ffmpeg
├── requirements.txt           # CPU-only Python dependencies + google-genai & openai
├── .streamlit/
│   └── config.toml            # Upload limit (200 MB), XSRF protection & dark theme
├── .gitignore                 # Ignores .venv/, temp/, out/, __pycache__/, *.mp4
├── README.md
├── core/
│   ├── __init__.py            # Binary lookup, safe-zone math & color helpers
│   ├── probe.py               # ffprobe metadata, rotation guard & blur triage
│   ├── reference_analyzer.py  # librosa BPM/beat tracking & Pillow palette extraction
│   ├── ai_director.py         # Multimodal Edit Plan generator, defect scan & validator
│   ├── audio_engine.py        # Decoupled voice spine, filter_complex ducking & 2-pass loudnorm
│   ├── caption_engine.py      # Lazy faster-whisper & Pillow RGBA pill / overlay renderers
│   ├── composer.py            # Plan-driven multi-track FFmpeg assembler (-an B-roll, blurred backdrops)
│   └── qa_report.py           # black/freeze/silence/ebur128 + container verification
├── assets/
│   └── fonts/                 # Inter Regular/Bold & Playfair Display Italic TTFs
├── temp/                      # Ephemeral workspace (gitignored, auto-cleaned)
└── out/                       # Rendered MP4s & JSON Edit Plans (gitignored)
```

---

## Local Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Ensure `ffmpeg` and `ffprobe` are installed on `PATH` (`winget install Gyan.FFmpeg` / `brew install ffmpeg` / `sudo apt install ffmpeg`).

---

## Optional AI Director API Keys (Streamlit Secrets)

AutoReel Studio works **without any API key** using its deterministic rule-based planner. To enable multimodal Gemini or OpenAI-compatible Edit Planning, add secrets via **Streamlit Cloud → App Settings → Secrets** (or paste them into Tab 2):

```toml
GEMINI_API_KEY = "your-gemini-key"
# Or OpenAI-compatible (Groq / OpenRouter / OpenAI / local Ollama):
# OPENAI_API_KEY = "your-key"
# OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
# OPENAI_MODEL = "llama-3.3-70b-versatile"
```

---

## Deploy to Streamlit Community Cloud

1. Push to GitHub on branch `main`.
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Select repository `Ansh397/autoreel-studio`, branch `main`, main file `app.py`, and click **Deploy**.
4. Subsequent pushes to `main` trigger automatic redeploys.

---

## Fonts & Licensing

Bundled static fonts in `assets/fonts/` (SIL Open Font License 1.1):
- `Inter-Regular.ttf` & `Inter-Bold.ttf`
- `PlayfairDisplay-Italic.ttf`
