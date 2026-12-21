# TubeShield AI - Agent Handoff

Last verified: 2026-12-20 (local time). This document records the repository
and GitHub state before the handoff document itself is committed. That commit
will become the next feature-branch commit after the recorded pre-handoff tip.

## 1. Project overview

**TubeShield AI** is an open-source YouTube channel health and monetization
policy-risk analysis tool for creators. Its purpose is to help creators review
public channel metadata, transcripts, and thumbnails for patterns that may
warrant human review, including repetitive openings, endings, explanations,
video structures, thumbnail templates, and potential inauthentic or reused
content signals.

The application is advisory. It is not an official YouTube system, does not
determine monetization eligibility, does not predict enforcement, and must not
claim that similarity proves a policy violation. Within-channel comparisons
cannot establish external source provenance, ownership, or whether a creator
added sufficient commentary or transformation.

## 2. Development environment and workflow

- Python application with a Streamlit dashboard, SQLite persistence, and Pytest
  coverage.
- Repository: <https://github.com/moonkhan51/Tubeshield-ai>
- The owner develops on Windows 11 with Python, Git, VS Code, and a local
  `.venv`. GitHub Copilot Agent is the coding agent.
- Dependencies are declared in `requirements.txt`. API configuration is read
  from the local environment; `.env.example` contains only the
  `YOUTUBE_API_KEY` placeholder.
- `modules/config.py` places the default SQLite database at
  `data/tubeshield.db` and thumbnail cache at `data/thumbnails/`. Running the
  app normally initializes that local database. Never point tests at the
  owner's runtime database.

Typical Windows setup and local checks from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Add the owner's YouTube Data API key to the local .env file if metadata
# fetching is needed. Never commit .env or the key.
streamlit run app.py
python -m pytest -q
python -m pip check
git diff --check
```

Basic Git workflow:

1. Inspect `git status`, current branch, local commits, remote refs, and the
   relevant PR before editing. Fetch from `origin` before relying on old state.
2. Work only on a feature branch; do not develop directly on `main`.
3. Keep changes scoped, preserve existing milestones and local data, and use
   `tmp_path` or another isolated temporary directory for database tests.
4. Run targeted tests while iterating and the complete regression suite before
   handoff. Inspect the complete diff, ignored/tracked sensitive paths, and
   `git diff --check`.
5. Commit and push only to the appropriate feature branch. Update the existing
   PR when one exists; do not create a duplicate. Never merge without explicit
   user authorization.

## 3. Completed milestones

Milestones 1-3 are integrated into `main`. Milestone 4 is implemented on
`feature/milestone4-risk-intelligence` and remains in open PR #5; it has not
been merged.

### Milestone 1 - application foundation and channel data

- Established the Python/Streamlit application, modular `modules/` package,
  SQLite persistence, `.env.example`, and Pytest suite.
- Added official YouTube Data API v3 channel and recent-video metadata
  retrieval, including channel URLs, handles, and IDs.
- Added public transcript retrieval, timestamped transcript segments, manual
  VTT/SRT parsing, transcript upload and paste workflows, and channel/video
  persistence.
- Channel analysis requests and fetched video metadata are stored in SQLite.
- Limitations: YouTube metadata requires the owner's own API key. Public
  transcripts may be unavailable, disabled, or restricted. Missing data must be
  reported as unavailable, never synthesized.

### Milestone 2 - transcript structure and similarity

- Builds per-video transcript profiles and compares hook/opening, middle,
  ending, and full-transcript sections.
- Timestamped transcripts use the first and last 30 seconds. Untimestamped
  transcripts use clearly labeled proportional estimates; short transcripts
  do not receive a fabricated middle section.
- Uses exact repeated n-grams/phrases, TF-IDF cosine similarity, hook-type
  heuristics, and opening-to-ending textual overlap checks.
- Reports pairwise evidence and short excerpts. The opening/ending overlap is
  not proof that a promise was or was not fulfilled.
- Limitations: similarity is descriptive; it does not measure viewer value,
  audience retention, or policy compliance. Untimestamped section boundaries
  are estimates.

### Milestone 3 - thumbnail and visual intelligence

- Collects public thumbnails and associates each image with its stable video ID.
- Computes perceptual and difference hashes, dominant colors, normalized RGB
  histograms, composition features, OCR text, and normalized OCR text placement.
- Compares thumbnail pairs, groups likely repeated templates, finds repeated OCR
  phrases, and displays visual evidence in the dashboard.
- Downloads are restricted to permitted HTTPS YouTube image-host domains,
  validated redirects, supported image formats, bounded time/size, and a
  20-megapixel image limit. Thumbnail download payloads are capped at 5 MB.
  Streamlit uploads are capped at 10 MB per file.
- Tesseract must be installed on the host for OCR. If it is unavailable, the
  application continues non-OCR image analysis and marks OCR unavailable.
- Limitations: visual matching is heuristic. Consistent branding or recurring
  formats can produce similarity findings and require contextual review.

### Milestone 4 - channel-level risk intelligence

- `modules/risk_intelligence.py` combines the existing transcript report and
  visual report; it does not replace either underlying analysis.
- Produces a channel summary, separate qualitative transcript and visual
  indicators, coverage, evidence records, affected videos, confidence labels,
  limitations, topic context, and evidence-linked recommendations.
- Evidence IDs are deterministic hashes of category/type and the underlying
  video/pattern identity. Pairwise evidence retains the relevant video IDs,
  titles, per-pair metrics, and excerpts.
- Related measurements of one passage or thumbnail pair are grouped as
  correlated evidence. Repeated-middle risk counts distinct underlying
  evidence IDs rather than every pair formed from the same phrase.
- The risk report is inserted additively under `risk_intelligence` in the
  existing transcript `result_json`. The visual report remains in its
  existing `visual_result_json` field. Milestone 4 made no schema changes.
- Risk levels are Low, Moderate, Elevated, or NOT ASSESSED; they are not
  probabilities. In the current heuristic, repeated substantive middle
  evidence can raise the transcript indicator, whereas repeated openings or
  endings alone are treated as contextual. Visual similarity alone does not
  raise the overall channel indicator.
- The reused-content assessment is deliberately **NOT ASSESSED** because the
  available reports contain no external provenance evidence.

## 4. Current architecture

### Application flow

`app.py` initializes Streamlit and SQLite, validates channel input, fetches
channel/video metadata, obtains available public transcripts, and calls the
transcript analyzer. It then collects and compares thumbnails, persists the
visual report, calls the risk orchestrator, stores that result additively, and
renders the channel dashboard with evidence and limitations.

The dashboard also has separate manual transcript and thumbnail workflows.
Manual transcripts and manually uploaded thumbnails are currently analyzed in
their own sections; do not assume they are automatically associated with
fetched channel videos or included in the channel-level risk report.

### Important modules

- `app.py` - Streamlit UI and orchestration. It calls the modules below and
  renders channel, transcript, visual, and risk intelligence sections.
- `modules/youtube_fetcher.py` - Official YouTube Data API v3 integration.
  Resolves channel references, retrieves channel metadata, reads the uploads
  playlist up to the configured video limit, and fetches available video
  statistics. The UI limit is 1-50 recent videos.
- `modules/transcripts.py` - Public transcript retrieval, timestamp-preserving
  `TranscriptSegment`, VTT/SRT parsing, and readable segment formatting.
  Unavailable transcripts raise `TranscriptUnavailableError`.
- `modules/content_similarity.py` - Text cleanup, section splitting, hook
  classification, transcript profiles, TF-IDF pairwise comparisons, exact
  repeated phrases, excerpts, and transcript recommendations.
- `modules/thumbnail_intelligence.py` - Thumbnail URL/download/image
  validation, caching, pHash/dHash, color and composition features, OCR,
  pairwise comparisons, visual groups, repeated OCR, and visual reports.
- `modules/risk_intelligence.py` - Evidence normalization, stable evidence IDs,
  transcript/visual correlation grouping, distinct-finding indicators,
  topic context, reused-content status, limitations, and recommendations.
- `modules/database.py` - SQLite connection and persistence helpers. Enables
  foreign keys on each connection, initializes tables idempotently, performs
  additive migrations for existing visual fields, and serializes analysis
  reports as JSON.
- `modules/validators.py` - Normalizes and validates supported YouTube channel
  URLs, handles, and IDs.
- `modules/config.py` - Defines repository-relative data, database, and
  thumbnail-cache paths.

### Persistence and tests

SQLite currently uses `channel_analyses`, `fetched_videos`,
`analysis_results`, and `thumbnail_metadata`. `analysis_results` stores
`result_json` and the existing `visual_result_json` column. Initialization
uses `CREATE TABLE IF NOT EXISTS` and additive column checks; foreign-key
enforcement is enabled by `_connect`.

The test suite covers validators, YouTube fetching, transcript parsing and
analysis, thumbnail security and similarity, risk evidence/deduplication,
database migration/foreign keys, dashboard flows, and persistence. App tests
mock external channel/transcript/image calls and patch the database path to
pytest's temporary directory. Continue this isolation pattern.

## 5. Non-negotiable risk-engine rules

- Similarity does not prove a YouTube policy violation, copied content, or
  monetization outcome.
- Consistent branding, shared greetings/sign-offs, recurring formats, and
  similar topics are not automatically problems.
- Do not inflate independent evidence by counting every video-pair comparison
  when the pairs all arise from one underlying phrase/passage/template.
- Keep each excerpt and metric attached to the correct video IDs and pair.
  Use IDs whenever available; do not invent IDs when absent.
- Reused-content assessment remains **NOT ASSESSED** without external source
  provenance evidence.
- Do not fabricate transcripts, evidence, confidence, recommendations, or
  policy requirements. Recommendations must link to actual observed evidence.
- Distinguish **NOT ASSESSED** (insufficient/unavailable inputs) from **NO
  ISSUE DETECTED IN AVAILABLE EVIDENCE** (the available inputs were assessed
  without a finding).
- Keep indicators qualitative and explain their heuristic basis and limits.
- Official YouTube guidance can change. Cite current official sources and
  review dates; do not present this tool as an enforcement authority.

## 6. Current Git and GitHub state

This state was inspected after fetching `origin/main` and
`origin/feature/milestone4-risk-intelligence`, immediately before creating this
handoff file:

- Current branch: `feature/milestone4-risk-intelligence`.
- Pre-handoff local HEAD and remote feature tip:
  `5262eca0fdcb2c33d1ceb6e193abafaedd1de961`.
- `main`, `origin/main`, and `origin/HEAD` point to
  `3a608b739744319d332b2f2a4311af04e1854a1e`, the merge commit for PR #4.
- The worktree was clean before this document was added. This handoff will add
  a new commit on top of the recorded feature tip; inspect `git log` for the
  latest post-handoff commit.
- PR #4, “Add thumbnail and visual repetition intelligence engine,” is closed
  and merged into `main`:
  <https://github.com/moonkhan51/Tubeshield-ai/pull/4>
- PR #5, “Milestone 4: Evidence-Based Content Risk Intelligence Engine,” is
  **open and unmerged**, from `feature/milestone4-risk-intelligence` to
  `main`: <https://github.com/moonkhan51/Tubeshield-ai/pull/5>. At inspection,
  its head was `5262eca0fdcb2c33d1ceb6e193abafaedd1de961`.
- PR #5 has **not** had its description updated with the latest verification.
  It still says the homepage AppTest hit a 10-second timeout and that the
  standalone HTTP check was not performed. Both statements are stale.
- GitHub reported **zero statuses and zero check runs** for PR #5. Do not say
  that remote CI passed.
- Another open PR exists: PR #1, “Establish initial project foundation for
  TubeShield AI,” is a draft PR from `agents/tubeshield-ai-integration` to
  `main`. Its head/base refs are older than the current Milestone 4 branch.
  Do not alter or close it without investigating and authorization.

The handoff document itself must be committed and pushed on the current
feature branch as requested. Do not merge PR #5 or modify `main`.

## 7. Milestone 4 validation history

The following results are from the immediately preceding final-verification
work on 2026-12-20, before this handoff-document task. This handoff authoring
turn inspected repository/GitHub state but did **not** rerun the tests:

- Full suite: **68 passed**.
- Homepage AppTest: passed after its test timeout was raised from 10 to 20
  seconds. A standalone isolated AppTest run took about 11 seconds with a
  30-second timeout, showing that the earlier failure was a cold-start timeout,
  not an application hang.
- Dashboard-flow and persistence coverage passed in the full suite using
  temporary test databases and mocked external calls.
- Standalone Streamlit smoke test from an isolated temporary project returned
  **HTTP 200**. Its database and copied project were removed after the check.
- `python -m pip check`: passed.
- `git diff --check`: passed.
- The application was not run against the owner's runtime database during
  these checks.
- The tracked-file review found no committed runtime database, thumbnail
  cache, or credentials. `.env.example` contains a placeholder only; `.env`
  and `.streamlit/secrets.toml` are ignored.
- The standalone AppTest emitted Streamlit's standard bare-mode
  `ScriptRunContext` warning. The full pytest run had no reported warnings.
- GitHub reported zero status checks and zero check runs; no remote CI result
  was observed.

## 8. Proposed future roadmap

These are planned milestones, not implemented features.

### Milestone 5 - YouTube policy knowledge and interpretation engine

- Build a dated, source-linked reference layer from current official YouTube
  policy materials, including monetization, inauthentic content, and reused
  content guidance.
- Keep quoted/source requirements distinct from the application's own
  interpretations and from channel evidence. Store source URLs, reviewed
  dates, and changes so policies can be refreshed.
- Explain relevant guidance in plain language and link it to specific evidence
  without asserting violations or predicting enforcement.
- Current official policy source referenced by the application:
  <https://support.google.com/youtube/answer/1311392?hl=en>

### Milestone 6 - combined channel health scoring

- Combine transcript, visual, metadata, and future policy-context indicators
  with transparent, documented weighting and coverage handling.
- Preserve qualitative, explainable outputs; do not frame scores as
  probabilities of demonetization or policy violations.
- Avoid double-counting correlated signals and clearly show missing evidence.

### Milestone 7 - AI recommendations and reports

- Generate practical, creator-facing recommendations tied to evidence IDs and
  specific videos/sections.
- Add readable report/export workflows with methodology, source dates,
  confidence, coverage, and limitations.
- Use AI only where it adds value; keep generated content traceable to real
  evidence and do not invent transcript or provenance claims.

### Milestone 5–7 implementation status (branch `feature/milestone5-policy-and-metadata-intelligence`)

Implemented on top of merged Milestones 1–4:

- `modules/youtube_fetcher.py`: added `parse_iso8601_duration` and expanded `videos().list` to `part="statistics,snippet,contentDetails,status"` (tags, category, language, duration, caption availability, `made_for_kids`, `is_short`).
- `modules/database.py`: added idempotent migrations on `fetched_videos` for `tags_json`, `duration_seconds`, `is_short`, `made_for_kids`, and `category_id`.
- `modules/transcripts.py`: added optional `allow_fallback_language=True` fallback listing/fetching when primary language captions are unavailable.
- `modules/metadata_intelligence.py`: title template/prefix similarity, sensational formatting cues, title-to-transcript mismatch cues, boilerplate descriptions, >15 hashtags, keyword stuffing, external link density, tag hygiene, Shorts ratio, and 24h upload-burst detection.
- `modules/policy_knowledge.py`: dated `POLICY_CATALOG` (`2026-12-21`), deterministic policy signal scanner (`advertiser_friendly`, `spam_deceptive_practices`, `community_guidelines`, `copyright_and_ai_disclosure`), and optional `GEMINI_API_KEY` REST review (`run_optional_llm_policy_review`).
- `modules/semantic_similarity.py`: local char+word TF-IDF + `TruncatedSVD` LSA embeddings, rhetorical/structural template comparison, speaking-rate uniformity cues, AI/template cliché density, lexical diversity, and optional `GEMINI_API_KEY` neural embeddings (`text-embedding-004`).
- `modules/risk_intelligence.py`: backward-compatible combined scoring across transcript, semantic, visual, metadata, and policy dimensions with `dimension_breakdown` and `policy_references`. Visual-only similarity never raises the overall indicator; `reused_content` remains `NOT ASSESSED`.
- `modules/report_exporter.py`: Markdown and JSON report exporters wired to Streamlit download buttons in `app.py`.
- `tests/test_risk_benchmark.py`: 5 synthetic channel-archetype evaluation benchmarks.
- `.github/workflows/ci.yml`: GitHub Actions CI running `pip check`, `pytest -q`, and `git diff --check`.
- `.env.example`: documents optional `GEMINI_API_KEY`.

### Milestone 8 - production readiness and launch

- Harden configuration, error handling, privacy/data retention, accessibility,
  deployment, observability, and operational documentation.
- Verify dependency/security posture and end-to-end behavior in an isolated
  environment. Define support and policy-source refresh practices.
- Prepare an open-source release only after user review and explicit merge or
  launch authorization.

## 9. Development rules for the next agent

1. Read this `AGENT_HANDOFF.md` first, then inspect the repository, current
   branch, worktree, remotes, and PR state. Do not assume this snapshot remains
   current.
2. Preserve Milestones 1-4 and all existing user/runtime data.
3. Work on feature branches; never modify `main` directly or merge a PR
   automatically.
4. Use temporary databases for all tests and app smoke tests. Do not run
   validation against `data/tubeshield.db`.
5. Avoid unnecessary dependencies and unrelated refactors.
6. Run targeted tests during development, then the complete regression suite.
   Report passed, failed, not verified, and not applicable results separately.
7. Review the complete diff, check secrets/credentials and generated data, and
   run `git diff --check` before committing.
8. Commit and push only when appropriate. Keep the existing PR if the work
   belongs to it; do not create duplicate PRs.
9. Include the repository-standard Copilot co-author trailer on commits unless
   the user explicitly says otherwise.
10. Never imply that YouTube policy findings, confidence, or scores are
    definitive enforcement decisions.

## 10. Immediate next actions

1. Inspect this handoff commit, current branch/worktree, and PR #5 again.
2. Update the existing PR #5 description to remove stale validation text:
   state that the homepage AppTest passes with a 20-second limit and that an
   isolated standalone Streamlit smoke test returned HTTP 200. Preserve the
   factual note that GitHub has no check runs/statuses unless that changes.
   The prior session could push commits but could not edit the PR description
   through its unauthenticated GitHub session; use an authorized write-capable
   GitHub session.
3. Review the complete PR #5 diff and regression coverage. Confirm PR #5 still
   targets `main`, is open, and has the expected head. Do not claim CI passed
   unless checks are observed.
4. Wait for explicit user authorization before merging PR #5. This task does
   not authorize a merge, and no merge has occurred.
5. Only after the user authorizes and the merge is complete, fetch and
   synchronize local `main` with `origin/main`, verify the result, and create
   a new feature branch for Milestone 5. Do not start Milestone 5 before then.
