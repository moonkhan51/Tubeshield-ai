# TubeShield AI

TubeShield AI is an open-source YouTube Channel Health and Monetization Policy Risk Analyzer.

> Analysis is informational and cannot predict YouTube's final monetization, demonetization, or enforcement decisions.

## Features in this development slice

- Streamlit channel analysis interface
- YouTube handle, channel URL, custom URL, and channel ID input
- Official YouTube Data API v3 channel and recent-video metadata retrieval
- Public transcript collection through the YouTube Transcript API
- Uploaded and pasted transcript support
- Hook, middle, and ending transcript section comparison
- Exact repeated-phrase, N-gram, TF-IDF, and pairwise similarity analysis
- Evidence excerpts and explainable originality recommendations
- SQLite persistence of channel metadata and content-analysis reports
- SQLite storage foundation
- Pytest coverage

## Milestone 2: transcript structure analysis

TubeShield AI compares available transcript text between videos. Timestamped
transcripts use the first and final 30 seconds. Untimestamped transcripts use
clearly labeled proportional estimates.

The dashboard displays:

- Number of videos with usable transcripts
- Missing transcripts
- Hook types and repeated openings
- Repeated middle passages
- Repeated endings and calls to action
- Video-to-video TF-IDF similarity scores
- Opening-to-ending textual-overlap review
- Evidence excerpts and improvement recommendations

Similarity is descriptive and explainable. It is not proof of copied content,
monetization policy infringement, or an audience-retention measurement.

## Setup

1. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy the environment template and add your own YouTube API key:

   ```powershell
   Copy-Item .env.example .env
   ```

4. Start the application:

   ```powershell
   streamlit run app.py
   ```

Do not commit `.env` or API keys.

## Local database

TubeShield AI stores runtime and cached analysis data in
`data/tubeshield.db`. SQLite database files and SQLite sidecar files are
generated locally and are intentionally excluded from Git.

The application creates `data/tubeshield.db` automatically if it does not
exist. Starting the app or calling `initialize_database` is safe for an
existing database because table creation uses `CREATE TABLE IF NOT EXISTS`.

## Milestone 3: visual and thumbnail intelligence

TubeShield AI can compare public YouTube thumbnails using:

- Perceptual and difference hashes
- Dominant color palette comparisons
- Brightness, contrast, edge-density and composition features
- OCR text extraction when Tesseract is available
- OCR headline and repeated-phrase comparisons
- Side-by-side visual evidence in Streamlit

Thumbnail images are downloaded once per unique public URL in each analysis
run into `data/thumbnails/`. Downloads are restricted to HTTPS YouTube image
CDN hosts and bounded by response size, dimensions, redirects and timeout.
Invalid, missing and unavailable thumbnails are reported without fabricated
results.

Visual scores are descriptive evidence. They do not prove copied content,
policy infringement or monetization outcome. Consistent channel branding can
produce similar scores and should be reviewed separately from repeated
production templates.

### OCR setup

Python package dependencies are included in `requirements.txt`. OCR additionally
requires a Tesseract executable on the host system. If Tesseract is unavailable,
TubeShield AI continues image, color and composition analysis while clearly
marking OCR text as unavailable.

Thumbnail images are limited to 5 MB each and 20 megapixels. Streamlit upload
requests are capped at 10 MB per file.

### Visual score interpretation

- **Perceptual/difference hash:** structure and edge arrangement similarity
- **Color:** normalized 8-by-8-by-8 RGB histogram similarity; dominant colors are also listed
- **Composition:** brightness, contrast, edge density and left/right/top/bottom balance
- **OCR:** headline text sequence and normalized placement similarity
- **Overall:** weighted visual evidence score, not a policy or copying determination
