# TubeShield AI

TubeShield AI is an open-source YouTube Channel Health and Monetization Policy Risk Analyzer.

> Analysis is advisory and informational. TubeShield AI is not an official YouTube system and cannot predict YouTube's monetization, demonetization, strike, or enforcement decisions.

## Capabilities (Milestones 1–7)

- **Channel & Video Metadata (official YouTube Data API v3):** handles, URLs, IDs, recent 1–50 videos, tags, categories, audio languages, ISO-8601 durations, caption flags, `madeForKids` status, and Shorts detection.
- **Public & Manual Transcripts:** YouTube Transcript API with optional fallback language selection, timestamp-preserving VTT/SRT uploads, and pasted transcripts.
- **Transcript Structure & Repetition:** hook/middle/ending splitting, exact repeated n-grams, TF-IDF cosine similarity, hook classification, and opening-to-ending overlap checks.
- **Visual & Thumbnail Intelligence:** perceptual/difference hashes, dominant color palettes, RGB histograms, composition features, optional Tesseract OCR, and template clustering.
- **Metadata, Format & Upload Cadence Intelligence:** title template/prefix similarity, sensationalism formatting cues, title-to-transcript mismatch cues, boilerplate descriptions, >15 hashtag warnings, keyword stuffing, external link density, tag hygiene, Shorts ratio, and 24-hour upload burst detection.
- **Semantic & Template Similarity:** local LSA (character + word TF-IDF + `TruncatedSVD`) and rhetorical/structural template comparison to catch paraphrased scripts, speaking-rate uniformity cues, AI/template cliché density, and lexical diversity — plus optional `GEMINI_API_KEY` neural embeddings (`text-embedding-004`).
- **YouTube Policy Knowledge & Signal Scanner:** dated, source-linked catalog of official YouTube policy URLs (`inauthentic_content`, `reused_content`, `spam_deceptive_practices`, `advertiser_friendly`, `community_guidelines`, `copyright_and_ai_disclosure`), deterministic rule scanning, and optional `GEMINI_API_KEY` contextual review (`gemini-2.5-flash`).
- **Combined Channel Risk Engine:** unified qualitative indicator breakdown (Low / Moderate / Elevated / NOT ASSESSED), deterministic `evidence_id`s, correlated evidence grouping, visual-only safeguard, and `reused_content` explicitly marked `NOT ASSESSED` without external provenance.
- **Report Export:** one-click Markdown and JSON downloads from the Streamlit dashboard.
- **Evaluation Benchmark & CI:** synthetic channel-archetype benchmark suite (`tests/test_risk_benchmark.py`) and GitHub Actions workflow (`.github/workflows/ci.yml`).

## Setup

1. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy the environment template and add your own YouTube API key (and optionally `GEMINI_API_KEY` for AI-assisted contextual policy review and neural embeddings):

   ```powershell
   Copy-Item .env.example .env
   ```

4. Start the application:

   ```powershell
   streamlit run app.py
   ```

5. Run tests:

   ```powershell
   python -m pytest -q
   ```

Do not commit `.env` or API keys.

## Local database

TubeShield AI stores runtime and cached analysis data in `data/tubeshield.db` (excluded from Git). Initialization and additive migrations are idempotent via `CREATE TABLE IF NOT EXISTS` and `PRAGMA table_info` checks, covering `channel_analyses`, `fetched_videos` (including tags, duration, Shorts flag, `made_for_kids`, and category), `analysis_results`, and `thumbnail_metadata`.

## Limitations & Advisory Scope

- Similarity scores, pacing cues, and keyword matches are descriptive heuristics — not probabilities or enforcement predictions.
- Raw video frames and audio tracks (footage reuse, stock-video slideshows, TTS waveforms) are **NOT ASSESSED**.
- External source provenance and ownership are **NOT ASSESSED**, so reused-content status always remains `NOT ASSESSED`.
- Official YouTube guidance can change; always review the linked sources and current review dates:
  - [Channel monetization policies](https://support.google.com/youtube/answer/1311392?hl=en)
  - [Spam, deceptive practices & scams](https://support.google.com/youtube/answer/2801973?hl=en)
  - [Advertiser-friendly content guidelines](https://support.google.com/youtube/answer/6162278?hl=en)
  - [Community Guidelines](https://support.google.com/youtube/answer/9288567?hl=en)
  - [Altered or synthetic content disclosure](https://support.google.com/youtube/answer/14328491?hl=en)
