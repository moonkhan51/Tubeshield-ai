# Contributing to TubeShield AI

Thank you for helping improve **TubeShield AI**! This guide covers local setup, coding standards, and how to submit changes cleanly.

## Advisory Philosophy (Non-Negotiable)

TubeShield AI is an **advisory** channel-health and policy-risk review tool. Contributors must preserve these core rules:

- Never present similarity scores, keyword matches, or indicators as definitive YouTube policy verdicts or enforcement predictions.
- Keep findings evidence-linked (`evidence_id`, affected `video_ids`/`video_titles`, excerpts, metrics).
- Clearly distinguish **NOT ASSESSED** (missing/insufficient inputs) from **NO ISSUE DETECTED IN AVAILABLE EVIDENCE**.
- Keep `reused_content` marked **NOT ASSESSED** unless verified external source provenance is introduced.
- Never commit API keys, `.env`, `data/tubeshield.db`, or cached thumbnails.

## Local Setup

```powershell
git clone https://github.com/moonkhan51/Tubeshield-ai.git
cd Tubeshield-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your own `YOUTUBE_API_KEY` (and optional `GEMINI_API_KEY`) to `.env`. For thumbnail OCR, install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki).

Run the app locally:

```powershell
streamlit run app.py
```

## Development Workflow

1. Sync `main` and create a descriptive feature branch (`git checkout -b feature/your-change`). Never push directly to `main`.
2. Keep tests isolated using `tmp_path` and mocked network calls — never point tests at `data/tubeshield.db`.
3. Run the full verification suite before opening a PR:

```powershell
python -m pytest -q
python -m pip check
git diff --check
```

4. Open a Pull Request targeting `main` and fill out the PR checklist. All GitHub Actions CI checks (`test`) must pass before merge.
