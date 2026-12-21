<div align="center">

# 🛡️ TubeShield AI

### Open-Source YouTube Channel Health & Monetization Policy-Risk Analyzer

[![Live App](https://img.shields.io/badge/Live%20App-tubeshield--ai.streamlit.app-ef4444?style=for-the-badge&logo=streamlit&logoColor=white)](https://tubeshield-ai.streamlit.app/)
[![CI](https://github.com/moonkhan51/Tubeshield-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/moonkhan51/Tubeshield-ai/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-97%20Passing-22c55e)](#testing--benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Enter any YouTube handle, URL, or channel ID to run an evidence-linked pre-flight review across transcripts, paraphrased templates, metadata hygiene, thumbnail repetition, and official YouTube policy signals.**

[🚀 Launch Live Web App](https://tubeshield-ai.streamlit.app/) · [📖 How It Works](#-what-tubeshield-ai-checks) · [⚙️ Local Setup](#-local-setup) · [🤝 Contributing](CONTRIBUTING.md)

</div>

---

> **Advisory Disclaimer:** TubeShield AI is an independent, informational pre-flight review tool for creators. It is **not** an official YouTube system, does **not** determine monetization eligibility, and **cannot** predict YouTube strikes, demonetization, or enforcement outcomes.

---

## ✨ Live Preview

### Instant Signal Intelligence Banner
Get a clear, color-coded signal (`NO RISK DETECTED`, `MODERATE RISK SIGNAL`, `HIGH RISK SIGNAL`, or `NOT ASSESSED`) right after analysis completes—backed by deterministic evidence IDs and transparent caveats.

<p align="center">
  <img src="docs/signal-hero.png" alt="TubeShield AI Signal Intelligence Hero Banner" width="85%" />
</p>

### Multi-Dimension Channel Risk Dashboard
Drill into Transcript Repetition, Semantic & Template Structure, Metadata Hygiene, Policy Signals, and Visual Thumbnails—then export a clean **Markdown** or **JSON** report in one click.

<p align="center">
  <img src="docs/risk-dashboard.png" alt="TubeShield AI Channel Risk Intelligence Dashboard" width="85%" />
</p>

---

## 🔍 What TubeShield AI Checks

| Pillar | What It Analyzes | Key Signals |
| :--- | :--- | :--- |
| **📝 Transcript Structure** | Public captions (with language fallback) + manual `.vtt`/`.srt`/pasted transcripts | Repeated openings, middles & endings, exact n-grams, TF-IDF cosine similarity, hook classification |
| **🧠 Semantic & Template Similarity** | Local char+word TF-IDF + `TruncatedSVD` LSA & rhetorical skeleton (optional Gemini embeddings) | Paraphrased/reworded faceless templates, speaking-rate uniformity (`CV < 0.18`), generic AI clichés, lexical diversity |
| **🏷️ Metadata & Format Hygiene** | Titles, descriptions, tags, ISO-8601 durations, `madeForKids`, upload timestamps | Repeated title formulas, `>15` hashtags, keyword stuffing (excluding credits), non-attribution link spam, Shorts ratio, 24h upload bursts |
| **📜 YouTube Policy Signals** | Official dated policy catalog (`inauthentic`, `reused`, `spam`, `advertiser-friendly`, `community`, `copyright/AI`) | Profanity density, scam/deceptive income cues, medical misinfo/harm cues, reupload disclaimers, optional Gemini contextual review |
| **🖼️ Visual Thumbnail Intelligence** | Public thumbnails (bounded, SSRF-safe downloads) + Tesseract OCR | pHash/dHash structure, dominant colors, RGB histograms, composition balance, repeated templates & OCR text |
| **📦 Combined Risk & Export** | Unified qualitative indicators without double-counting correlated pairs | Dimension breakdown, visual-only safeguard, `reused_content` honestly marked `NOT ASSESSED`, Markdown & JSON exports |

---

## 🚀 Try It Online (One-Tap Web App)

Visit **[https://tubeshield-ai.streamlit.app/](https://tubeshield-ai.streamlit.app/)**, paste any YouTube channel handle (e.g. `@kurzgesagt`, `@zackdfilms`) and click **Analyze Channel**—no installation or user API key required.

---

## ⚙️ Local Setup

### Prerequisites
- Python 3.11+
- A free [YouTube Data API v3 key](https://console.cloud.google.com/apis/library/youtube.googleapis.com)
- *(Optional)* [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) for reading text inside thumbnails (auto-detected on Windows & Linux)
- *(Optional)* `GEMINI_API_KEY` for AI-assisted contextual policy review (`gemini-2.5-flash`) and neural embeddings (`text-embedding-004`)

### Install & Run

```powershell
git clone https://github.com/moonkhan51/Tubeshield-ai.git
cd Tubeshield-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Add your YOUTUBE_API_KEY inside .env (never commit .env!)
streamlit run app.py
```

The app opens at `http://localhost:8501` and stores local analysis history in `data/tubeshield.db` (automatically created and excluded from Git).

---

## 🧪 Testing & Benchmarks

TubeShield AI includes **97 automated tests**, including a 5-archetype accuracy benchmark (`tests/test_risk_benchmark.py`) covering healthy original creators, mass-produced faceless templates, metadata spam, policy-risk channels, and insufficient-data edge cases.

```powershell
python -m pytest -q
python -m pip check
git diff --check
```

Every push and pull request is automatically verified by GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## ⚠️ Scope & Honest Limitations

- **Heuristics, not verdicts:** Similarity scores, pacing uniformity, and keyword matches are review cues—never proof of a violation or a prediction of YouTube enforcement.
- **No raw audio/video inspection:** Video footage reuse, stock-video slideshows, and raw audio TTS waveforms are **NOT ASSESSED**.
- **Reused content:** External source provenance and transformation cannot be established from within-channel comparisons alone, so `reused_content` always remains **NOT ASSESSED**.
- **Official YouTube Policy Sources** *(reviewed 2026-12-21)*:
  - [Channel Monetization Policies (Inauthentic & Reused Content)](https://support.google.com/youtube/answer/1311392?hl=en)
  - [Spam, Deceptive Practices & Scams](https://support.google.com/youtube/answer/2801973?hl=en)
  - [Advertiser-Friendly Content Guidelines](https://support.google.com/youtube/answer/6162278?hl=en)
  - [Community Guidelines](https://support.google.com/youtube/answer/9288567?hl=en)
  - [Altered or Synthetic Content Disclosure](https://support.google.com/youtube/answer/14328491?hl=en)

---

## 🤝 Contributing

Contributions are welcome! Read [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, branch rules, and our advisory-first engineering checklist.
