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
