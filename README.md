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

## Milestone 4: channel risk intelligence

The channel-level risk report combines the existing transcript and thumbnail
reports. It adds evidence-linked context without changing the existing SQLite
schema or replacing either analysis report.

### Evidence considered

- Repeated exact transcript phrases in openings, middle sections, or endings
- Pairwise hook, middle, ending, and full-transcript similarity, with short
  excerpts and video IDs when available
- Thumbnail-pair similarity and repeated OCR phrases from the visual report
- Shared transcript vocabulary as topic context when no repeated passage or
  high section match was found

Evidence from multiple measurements of the same transcript passage or
thumbnail pair is grouped as correlated evidence; the measurements are not
counted as independent findings. Shared topics are shown as context, not as
evidence that content was copied. Missing or insufficient input is labeled
**NOT ASSESSED**, separately from **NO ISSUE DETECTED IN AVAILABLE EVIDENCE**.

### Indicator interpretation

Indicators are qualitative review cues, not probabilities of demonetization or
policy violations. Repeated substantive middle passages can raise the
transcript indicator; repeated openings and endings are treated as contextual
unless substantive overlap is also present. The visual indicator describes
thumbnail patterns and does not by itself raise the overall channel indicator.
Consistent branding and recurring formats can produce similarity findings and
are not problems by themselves. Recommendations are generated from observed
evidence and link back to its evidence IDs.

The reused-content assessment is always **NOT ASSESSED** in this milestone:
within-channel similarity cannot establish external source provenance,
ownership, or the creator's commentary and transformation. The report does not
determine whether content is inauthentic, mass-produced, eligible for
monetization, or in violation of YouTube policy. It also cannot assess viewer
value or audience retention from transcript and thumbnail data.

For official guidance, see [YouTube channel monetization policies](https://support.google.com/youtube/answer/1311392?hl=en).
YouTube policies may change; consult the current official source for decisions.
