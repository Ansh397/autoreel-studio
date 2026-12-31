# AutoReel Studio

Lightweight, GitHub-ready **Streamlit + FFmpeg + Pillow** social reel generator designed for **Streamlit Community Cloud** (2 CPU cores, 2.7 GB RAM, zero headless browser dependencies).

Upload raw video clips (A-Roll & B-Roll), photos, background music, and an optional reference reel to output a deterministic **CFR H.264 (`yuv420p`) + AAC 48 kHz stereo MP4** complete with blurred ambient backdrops, beat-synced photo collages, ducked warm audio mastered to `-14 LUFS`, Hinglish-safe RGBA caption pills locked inside the 9:16 social safe zone, and an automated post-render QA scorecard.

---

## Features

- **Asset Triage & Metadata (`core/probe.py`)** — Deterministic `ffprobe` JSON inspection, smartphone `90°`/`270°` rotation guard, aspect-ratio mismatch detection, optional OpenCV Laplacian blur triage, and actionable warnings (`<1.5s`, missing audio, `>1080p` downscale offer).
- **Reference Reel Dissection (`core/reference_analyzer.py`)** — Extracts audio to 22,050 Hz mono WAV for `librosa` BPM/beat tracking, builds a quantized 160×90 keyframe color palette with Pillow, detects scene-cut cadence via FFmpeg `select='gt(scene,0.35)'`, and exports a reusable JSON style blueprint (graceful fallback: `92 BPM`, `#F5B731` marigold gold).
- **Audio Mixing, Ducking & Mastering (`core/audio_engine.py`)** — Pitch-preserving `atempo` chaining, `-15 LUFS` speech normalization, looped/faded music bed with optional `1400 Hz` low-pass filter under speech, smooth dynamic ducking (`0.12` speech / `0.65` intro-outro), and 2-pass `loudnorm` (`-14.0 LUFS`, `TP=-1.2`, `LRA=7`) at `48 kHz` stereo.
- **Hinglish-Safe Subtitles (`core/caption_engine.py`)** — Optional lazy `faster-whisper` (`tiny`/`base`, CPU `int8`) wrapped in `@st.cache_resource` (never loaded on startup), editable `st.data_editor` table, crisp Pillow RGBA rounded pill overlays (`rgba(15,23,42,220)`), and proportional 9:16 safe-zone locking (`x=120–780 px`, `y=1126–1245 px` on `1080×1920`).
- **Low-RAM Multi-Track Composer (`core/composer.py`)** — Sequential temp-file rendering inside `tempfile.TemporaryDirectory()` (auto-cleaned after every render). Modular 3-Act blueprint (hook card + beat-synced photo collage, A-Roll/B-Roll story with blurred ambient backdrop, branded outro card), `xfade` crossfade/dip-to-black transitions, Ken Burns `zoompan`, top context badges, and watermark toggle.
- **Automated QA Gate (`core/qa_report.py`)** — Runs `blackdetect`, `freezedetect`, `silencedetect`, `ebur128=peak=true`, and `ffprobe` container verification into a `PASS / WARN / FAIL` scorecard.

---

## Repository Structure

```text
autoreel-studio/
├── app.py                     # 4-tab Streamlit UI
├── packages.txt               # System dependency for Streamlit Cloud: ffmpeg
├── requirements.txt           # Python dependencies (no headless browser deps)
├── .streamlit/
│   └── config.toml            # Upload limit (200 MB), XSRF protection & dark theme
├── .gitignore                 # Ignores .venv/, temp/, out/, __pycache__/, *.mp4
├── README.md
├── core/
│   ├── __init__.py            # Binary lookup, safe-zone math & color helpers
│   ├── probe.py               # ffprobe metadata, rotation guard & blur triage
│   ├── reference_analyzer.py  # BPM/beat tracking & palette extraction
│   ├── audio_engine.py        # atempo, ducking envelope, LPF & 2-pass loudnorm
│   ├── caption_engine.py      # Lazy faster-whisper & Pillow RGBA pill renderer
│   ├── composer.py            # Sequential low-RAM 3-Act FFmpeg assembler
│   └── qa_report.py           # black/freeze/silence/ebur128 + container QA
├── assets/
│   └── fonts/                 # Inter Regular/Bold & Playfair Display Italic TTFs
├── temp/                      # Ephemeral workspace (gitignored, auto-cleaned)
└── out/                       # Rendered MP4s & JSON blueprints (gitignored)
```

---

## Local Setup (Windows / macOS / Linux)

1. **System requirement**: Install **FFmpeg** (includes `ffprobe`) and ensure both are on `PATH`:
   - Windows: `winget install Gyan.FFmpeg`
   - macOS: `brew install ffmpeg`
   - Ubuntu/Debian: `sudo apt update && sudo apt install -y ffmpeg`

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run AutoReel Studio**:
   ```bash
   streamlit run app.py
   ```

---

## Deploy to Streamlit Community Cloud

1. Commit and push this repository to GitHub (make sure `assets/fonts/*.ttf`, `packages.txt`, `requirements.txt`, and `.streamlit/config.toml` are committed; `.venv/`, `temp/`, and `out/` stay ignored via `.gitignore`).
   ```bash
   git add .
   git commit -m "Initial AutoReel Studio build"
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Configure deployment:
   - **Repository**: `<your-username>/<your-repo>`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. Click **Deploy!** Streamlit Community Cloud automatically installs `ffmpeg` from `packages.txt` and Python packages from `requirements.txt`.

> **Resource Notes (Community Cloud Free Tier)**  
> - Keep **Auto-downscale clips above 1080p** enabled to stay comfortably within the 2.7 GB RAM ceiling.  
> - Choose `720×1280` for fastest preview renders or `1080×1920` for final HD export.  
> - Whisper (`tiny` recommended) downloads once lazily on first click of **Auto-Transcribe Audio**.

---

## Fonts & Licensing

Bundled static fonts in `assets/fonts/` ensure identical typography across Windows, macOS, and Linux Streamlit Cloud:
- `Inter-Regular.ttf` & `Inter-Bold.ttf` (SIL Open Font License 1.1)
- `PlayfairDisplay-Italic.ttf` (SIL Open Font License 1.1)
