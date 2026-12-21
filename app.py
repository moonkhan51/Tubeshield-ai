"""TubeShield AI Streamlit application."""

from dataclasses import asdict
import os

from dotenv import load_dotenv
import streamlit as st

from modules.config import DATABASE_PATH, THUMBNAIL_CACHE_DIR
from modules.database import (
    create_analysis,
    initialize_database,
    save_videos,
    save_analysis_result,
    save_thumbnail_metadata,
    save_visual_analysis_result,
)
from modules.content_similarity import analyze_channel_content
from modules.metadata_intelligence import analyze_channel_metadata
from modules.policy_knowledge import (
    analyze_policy_signals,
    run_optional_llm_policy_review,
)
from modules.report_exporter import export_report_json, export_report_markdown
from modules.risk_intelligence import analyze_channel_risk
from modules.semantic_similarity import analyze_semantic_similarity
from modules.transcripts import (
    TranscriptSegment,
    TranscriptUnavailableError,
    fetch_public_transcript,
    parse_vtt_or_srt,
    segments_to_text,
)
from modules.validators import normalize_channel_input
from modules.thumbnail_intelligence import (
    analyze_uploaded_thumbnail,
    analyze_visual_channel,
    collect_and_analyze_thumbnails,
)
from modules.youtube_fetcher import (
    YouTubeConfigurationError,
    YouTubeFetchError,
    YouTubeFetcher,
)

load_dotenv()


def _load_streamlit_secrets_into_env() -> None:
    """Populate API keys from Streamlit Cloud secrets when not already in env."""
    try:
        secrets_dict = st.secrets.to_dict()
    except Exception:
        # Local runs without .streamlit/secrets.toml safely fall back to .env.
        return

    flat: dict[str, str] = {}
    for k, v in secrets_dict.items():
        if isinstance(v, dict):
            for nested_k, nested_v in v.items():
                if not isinstance(nested_v, dict):
                    flat[str(nested_k).upper()] = str(nested_v).strip()
        else:
            flat[str(k).upper()] = str(v).strip()

    for key in ("YOUTUBE_API_KEY", "GEMINI_API_KEY"):
        if not os.getenv(key) and flat.get(key):
            os.environ[key] = flat[key]


_load_streamlit_secrets_into_env()
initialize_database(DATABASE_PATH)

st.set_page_config(page_title="TubeShield AI", page_icon="T", layout="wide")

def _format_compact_number(value: int | float | None) -> str:
    if value is None:
        return "Unavailable"
    num = float(value)
    abs_num = abs(num)
    if abs_num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    if abs_num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M"
    if abs_num >= 10_000:
        return f"{num / 1_000:.1f}K"
    return f"{int(round(num)):,}"


def _hero_signal_config(level: str, status: str) -> dict[str, str]:
    """Return display label, colors, and advisory subtitle for the top signal banner."""
    if level == "Elevated":
        return {
            "label": "HIGH RISK SIGNAL",
            "badge": "ELEVATED",
            "accent": "#ef4444",
            "bg": "rgba(239, 68, 68, 0.12)",
            "border": "rgba(239, 68, 68, 0.55)",
            "subtitle": (
                "Multiple strong risk, metadata, or policy cues were detected in "
                "available evidence. Review the flagged items below carefully."
            ),
        }
    if level == "Moderate":
        return {
            "label": "MODERATE RISK SIGNAL",
            "badge": "MODERATE",
            "accent": "#f59e0b",
            "bg": "rgba(245, 158, 11, 0.12)",
            "border": "rgba(245, 158, 11, 0.55)",
            "subtitle": (
                "Some pattern or policy review cues were detected in available "
                "evidence. Inspect the affected videos below."
            ),
        }
    if level == "Low" and status != "NOT ASSESSED":
        return {
            "label": "NO RISK DETECTED",
            "badge": "LOW RISK",
            "accent": "#22c55e",
            "bg": "rgba(34, 197, 94, 0.12)",
            "border": "rgba(34, 197, 94, 0.55)",
            "subtitle": (
                "No elevated repetition or policy-risk signal was detected in the "
                "available evidence. Missing inputs remain NOT ASSESSED."
            ),
        }
    return {
        "label": "NOT ASSESSED",
        "badge": "INSUFFICIENT DATA",
        "accent": "#94a3b8",
        "bg": "rgba(148, 163, 184, 0.12)",
        "border": "rgba(148, 163, 184, 0.5)",
        "subtitle": (
            "Not enough transcript, metadata, or thumbnail data was available to "
            "produce a channel signal."
        ),
    }


st.markdown(
    """
    <style>
        .block-container { max-width: 1080px; padding-top: 2rem; }
        .brand-mark {
            display: inline-flex; align-items: center; justify-content: center;
            width: 44px; height: 44px; border-radius: 12px;
            background: #ef4444; color: white; font-weight: 800; font-size: 22px;
        }
        .brand-row { display: flex; align-items: center; gap: 12px; }
        .placeholder {
            border: 1px dashed rgba(148, 163, 184, 0.55); border-radius: 14px;
            padding: 2rem 1.5rem; text-align: center;
            color: inherit; background: rgba(148, 163, 184, 0.08);
        }
        .signal-hero {
            border-radius: 18px;
            padding: 2rem 1.75rem;
            text-align: center;
            margin: 1.25rem 0 1rem 0;
        }
        .signal-badge {
            display: inline-block;
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.75rem;
        }
        .signal-headline {
            font-size: 2.6rem;
            font-weight: 900;
            letter-spacing: -0.02em;
            line-height: 1.1;
            margin: 0.15rem 0 0.65rem 0;
        }
        .signal-channel-meta {
            font-size: 0.95rem;
            opacity: 0.85;
            margin-bottom: 0.6rem;
        }
        .signal-subtitle {
            font-size: 1rem;
            max-width: 720px;
            margin: 0 auto 0.65rem auto;
            opacity: 0.92;
        }
        .signal-disclaimer {
            font-size: 0.8rem;
            opacity: 0.7;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.4rem;
        }
        .stButton > button {
            min-height: 46px; border-radius: 10px;
            background: #ef4444; color: white; border: none; font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand-row">
        <div class="brand-mark">T</div>
        <div>
            <div style="font-size:1.55rem;font-weight:800;">TubeShield AI</div>
            <div style="color:#6b7280;">YouTube Channel Health &amp; Policy Risk Analyzer</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

with st.container(border=True):
    st.subheader("Analyze a YouTube channel")
    channel_reference = st.text_input(
        "Channel URL, handle, or channel ID",
        placeholder="https://www.youtube.com/@channelname",
    )
    video_limit = st.slider("Recent videos to retrieve", 1, 50, 12)
    analyze = st.button("Analyze Channel", use_container_width=True)

    if analyze:
        lookup = normalize_channel_input(channel_reference)
        if not lookup:
            st.error("Enter a valid YouTube channel URL, handle, or channel ID.")
        else:
            try:
                fetcher = YouTubeFetcher()
                channel, videos = fetcher.fetch_channel(
                    channel_reference,
                    video_limit,
                )
            except YouTubeConfigurationError as exc:
                st.warning(str(exc))
            except YouTubeFetchError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(
                    "YouTube could not be reached. Check the API key and network connection."
                )
                st.caption(f"Technical detail: {type(exc).__name__}")
            else:
                with st.status(
                    f"Analyzing {channel.title} ({len(videos)} videos)...",
                    expanded=True,
                ) as run_status:
                    analysis_id = create_analysis(
                        DATABASE_PATH,
                        channel_reference,
                        channel.channel_id,
                    )
                    save_videos(DATABASE_PATH, analysis_id, videos)
                    transcript_videos = []
                    missing_video_titles = []
                    st.write("Checking public transcripts and comparing video sections...")
                    for video in videos:
                        try:
                            segments = fetch_public_transcript(video["video_id"])
                        except TranscriptUnavailableError:
                            segments = []
                            missing_video_titles.append(video["title"])
                        transcript_videos.append(
                            {
                                "video_id": video["video_id"],
                                "title": video["title"],
                                "segments": segments,
                            }
                        )

                    content_report = analyze_channel_content(transcript_videos)
                    content_report["missing_transcripts"] = sorted(
                        set(content_report["missing_transcripts"])
                        | set(missing_video_titles)
                    )

                    st.write("Downloading public thumbnails and comparing visual patterns...")
                    visual_records, missing_thumbnails, download_failures = (
                        collect_and_analyze_thumbnails(
                            videos,
                            THUMBNAIL_CACHE_DIR,
                        )
                    )
                    visual_report = analyze_visual_channel(
                        visual_records,
                        missing_thumbnails,
                        download_failures,
                    )
                    save_thumbnail_metadata(
                        DATABASE_PATH,
                        analysis_id,
                        [asdict(record) for record in visual_records],
                    )
                    save_visual_analysis_result(
                        DATABASE_PATH,
                        analysis_id,
                        visual_report,
                    )

                    st.write("Running metadata, semantic, policy & risk intelligence...")
                    metadata_report = analyze_channel_metadata(videos, transcript_videos)
                    semantic_report = analyze_semantic_similarity(transcript_videos)
                    policy_report = analyze_policy_signals(
                        videos,
                        transcript_videos,
                        metadata_report,
                    )
                    llm_policy_review = run_optional_llm_policy_review(
                        videos,
                        transcript_videos,
                    )
                    risk_report = analyze_channel_risk(
                        content_report,
                        visual_report,
                        metadata_report=metadata_report,
                        policy_report=policy_report,
                        semantic_report=semantic_report,
                    )
                    content_report["metadata_intelligence"] = metadata_report
                    content_report["semantic_intelligence"] = semantic_report
                    content_report["policy_intelligence"] = policy_report
                    content_report["llm_policy_review"] = llm_policy_review
                    content_report["risk_intelligence"] = risk_report
                    save_analysis_result(DATABASE_PATH, analysis_id, content_report)
                    run_status.update(
                        label=f"Analysis complete for {channel.title}",
                        state="complete",
                        expanded=False,
                    )

                channel_info = {
                    "channel_id": channel.channel_id,
                    "title": channel.title,
                    "subscriber_count": getattr(channel, "subscriber_count", None),
                    "view_count": getattr(channel, "view_count", None),
                    "video_count": getattr(channel, "video_count", None),
                    "description": getattr(channel, "description", ""),
                }
                st.session_state["last_analysis"] = {
                    "channel_info": channel_info,
                    "videos": videos,
                    "content_report": content_report,
                    "visual_records": visual_records,
                    "visual_report": visual_report,
                    "metadata_report": metadata_report,
                    "semantic_report": semantic_report,
                    "policy_report": policy_report,
                    "llm_policy_review": llm_policy_review,
                    "risk_report": risk_report,
                    "markdown_export": export_report_markdown(
                        channel_info,
                        risk_report,
                        metadata_report=metadata_report,
                        policy_report=policy_report,
                        semantic_report=semantic_report,
                    ),
                    "json_export": export_report_json(
                        channel_info,
                        content_report,
                        visual_report,
                        metadata_report=metadata_report,
                        policy_report=policy_report,
                        semantic_report=semantic_report,
                        risk_report=risk_report,
                    ),
                }

last_analysis = st.session_state.get("last_analysis")
if last_analysis:
    channel_info = last_analysis["channel_info"]
    videos = last_analysis["videos"]
    content_report = last_analysis["content_report"]
    visual_records = last_analysis["visual_records"]
    visual_report = last_analysis["visual_report"]
    metadata_report = last_analysis["metadata_report"]
    semantic_report = last_analysis["semantic_report"]
    policy_report = last_analysis["policy_report"]
    llm_policy_review = last_analysis["llm_policy_review"]
    risk_report = last_analysis["risk_report"]
    markdown_export = last_analysis["markdown_export"]
    json_export = last_analysis["json_export"]

    st.success(f"Analysis complete for {channel_info['title']}")
    signal = _hero_signal_config(
        risk_report["summary"]["level"],
        risk_report["summary"]["status"],
    )
    subs_str = _format_compact_number(channel_info.get("subscriber_count"))
    views_str = _format_compact_number(channel_info.get("view_count"))
    vids_str = _format_compact_number(channel_info.get("video_count"))
    safe_title = (
        str(channel_info.get("title") or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    st.markdown(
        f"""
        <div class="signal-hero" style="background:{signal['bg']};border:2px solid {signal['border']};">
            <div class="signal-badge" style="background:{signal['accent']};color:#ffffff;">
                SIGNAL INTELLIGENCE &middot; {signal['badge']}
            </div>
            <div class="signal-headline" style="color:{signal['accent']};">
                {signal['label']}
            </div>
            <div class="signal-channel-meta">
                <strong>{safe_title}</strong> &middot; {subs_str} subscribers &middot; {views_str} views &middot; {vids_str} videos
            </div>
            <div class="signal-subtitle">
                {signal['subtitle']}
            </div>
            <div class="signal-disclaimer">
                Advisory signal based on {len(videos)} analyzed videos (confidence: {risk_report['summary']['confidence']}). Not an official YouTube policy or monetization verdict.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, middle, right = st.columns(3)
    left.metric("Subscribers", subs_str)
    middle.metric("Channel views", views_str)
    right.metric("Public videos", vids_str)

    st.write("**Channel ID:**", channel_info["channel_id"])
    if channel_info.get("description"):
        with st.expander("Channel description"):
            st.write(channel_info["description"])

    st.divider()
    st.subheader("Channel Risk Intelligence")
    st.caption(
        "Qualitative evidence indicators only; similarity and keyword cues "
        "do not prove a policy violation or predict a YouTube decision."
    )
    risk_row_1 = st.columns(3)
    risk_row_1[0].metric(
        "Overall indicator",
        risk_report["summary"]["level"],
    )
    risk_row_1[1].metric(
        "Transcript indicator",
        risk_report["indicators"]["transcript"]["level"],
    )
    risk_row_1[2].metric(
        "Semantic indicator",
        risk_report["indicators"]["semantic"]["level"],
    )
    risk_row_2 = st.columns(3)
    risk_row_2[0].metric(
        "Metadata indicator",
        risk_report["indicators"]["metadata"]["level"],
    )
    risk_row_2[1].metric(
        "Policy signal indicator",
        risk_report["indicators"]["policy"]["level"],
    )
    risk_row_2[2].metric(
        "Visual indicator",
        risk_report["indicators"]["visual"]["level"],
    )
    st.write(risk_report["summary"]["text"])
    if risk_report.get("dimension_breakdown"):
        st.dataframe(
            risk_report["dimension_breakdown"],
            use_container_width=True,
            hide_index=True,
        )
    export_cols = st.columns(2)
    export_cols[0].download_button(
        "Download Markdown Report",
        data=markdown_export,
        file_name=f"tubeshield-{channel_info['channel_id']}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    export_cols[1].download_button(
        "Download JSON Report",
        data=json_export,
        file_name=f"tubeshield-{channel_info['channel_id']}.json",
        mime="application/json",
        use_container_width=True,
    )
    st.write(
        "**Transcript assessment:** "
        + risk_report["indicators"]["transcript"]["status"]
    )
    st.caption(risk_report["indicators"]["transcript"]["summary"])
    st.write(
        "**Visual assessment:** "
        + risk_report["indicators"]["visual"]["status"]
    )
    st.caption(risk_report["indicators"]["visual"]["summary"])
    st.info(
        "**Reused-content assessment: NOT ASSESSED.** "
        + risk_report["reused_content"]["reason"]
    )
    st.caption(
        risk_report["branding_and_recurring_formats"]["interpretation"]
    )

    if risk_report["evidence"]:
        st.markdown("**Evidence and affected videos**")
        for evidence in risk_report["evidence"]:
            title = evidence["type"].replace("_", " ").title()
            with st.expander(
                f"{evidence['category'].title()}: {title} "
                f"({evidence['evidence_id']})"
            ):
                affected_titles = evidence["video_titles"]
                if affected_titles:
                    st.write("Affected videos: " + ", ".join(affected_titles))
                if evidence["video_ids"]:
                    st.code(", ".join(evidence["video_ids"]))
                if evidence.get("phrase"):
                    st.text("Repeated text: " + evidence["phrase"])
                for excerpt in evidence["excerpts"]:
                    label = excerpt.get("video_title") or excerpt.get("section")
                    st.text(f"{label}: {excerpt['text']}")
                if evidence["similarity_metrics"]:
                    st.json(evidence["similarity_metrics"])
                if evidence.get("pairwise_metrics"):
                    st.json(evidence["pairwise_metrics"])
                if evidence.get("repeated_ocr_phrases"):
                    st.write(
                        "Repeated thumbnail text: "
                        + ", ".join(evidence["repeated_ocr_phrases"])
                    )
                st.caption(
                    f"Confidence: {evidence['confidence']}. "
                    + evidence["why_it_matters"]
                )
    else:
        st.info(
            "No repetitive-content finding was detected in available "
            "evidence; missing inputs remain NOT ASSESSED."
        )

    if risk_report["shared_topic_context"]:
        with st.expander("Similar topics without repeated-passage findings"):
            for item in risk_report["shared_topic_context"]:
                st.write(
                    "Topic/vocabulary context: "
                    + ", ".join(item["video_titles"])
                )
                st.caption(item["interpretation"])
                for excerpt in item["excerpts"]:
                    st.text(
                        f"{excerpt.get('video_title') or excerpt['section']}: "
                        f"{excerpt['text']}"
                    )

    if risk_report["recommendations"]:
        st.markdown("**Evidence-linked recommendations**")
        for recommendation in risk_report["recommendations"]:
            st.write(
                f"- {recommendation['text']} "
                f"(evidence: {', '.join(recommendation['evidence_ids'])})"
            )

    with st.expander("Assessment coverage and limitations"):
        st.write(
            "Transcripts: "
            + risk_report["coverage"]["transcripts"]["status"]
            + f" ({risk_report['coverage']['transcripts']['videos_analyzed']} analyzed)"
        )
        st.write(
            "Thumbnails: "
            + risk_report["coverage"]["visual"]["status"]
            + f" ({risk_report['coverage']['visual']['thumbnails_analyzed']} analyzed)"
        )
        for limitation in risk_report["limitations"]:
            st.write("- " + limitation)

    st.write("")
    st.subheader("YouTube Policy Signal Review")
    st.caption(policy_report["caution"])
    st.dataframe(
        policy_report["categories_summary"],
        use_container_width=True,
        hide_index=True,
    )
    if policy_report["evidence"]:
        for p_item in policy_report["evidence"]:
            with st.expander(
                f"{p_item['policy_title']}: "
                f"{p_item['type'].replace('_', ' ').title()} "
                f"({p_item['severity_cue']})"
            ):
                st.write("Affected videos: " + ", ".join(p_item["video_titles"]))
                st.write(
                    f"Official source: {p_item['policy_url']} "
                    f"(reviewed {p_item['policy_reviewed_on']})"
                )
                for excerpt in p_item["excerpts"]:
                    st.text(
                        f"{excerpt.get('video_title') or excerpt.get('section')}: "
                        f"{excerpt['text']}"
                    )
                st.caption(f"{p_item['why_it_matters']} {p_item['context_caveat']}")
    else:
        st.info("No policy-risk signal was detected in available text evidence.")

    with st.expander(f"Optional AI-assisted policy review ({llm_policy_review['status']})"):
        st.write(llm_policy_review.get("note", ""))
        if llm_policy_review.get("findings"):
            st.dataframe(
                llm_policy_review["findings"],
                use_container_width=True,
                hide_index=True,
            )

    st.write("")
    st.subheader("Metadata & Format Intelligence")
    st.caption(metadata_report["caution"])
    fmt = metadata_report["format_summary"]
    fmt_cols = st.columns(4)
    fmt_cols[0].metric("Shorts", fmt["shorts_count"])
    fmt_cols[1].metric("Long-form", fmt["long_form_count"])
    fmt_cols[2].metric("Made for kids", fmt["made_for_kids_count"])
    fmt_cols[3].metric("Peak uploads / 24h", fmt["max_uploads_in_24h"])
    if metadata_report["evidence"]:
        for m_item in metadata_report["evidence"]:
            with st.expander(
                f"{m_item['type'].replace('_', ' ').title()} ({m_item['evidence_id']})"
            ):
                st.write("Affected videos: " + ", ".join(m_item["video_titles"]))
                for excerpt in m_item["excerpts"]:
                    st.text(f"{excerpt.get('section', 'metadata')}: {excerpt['text']}")
                st.caption(m_item["why_it_matters"])
    else:
        st.info("No metadata repetition or spam cue was detected in available metadata.")

    st.write("")
    st.subheader("Semantic & Template Similarity")
    st.caption(semantic_report["caution"])
    st.write(f"**Embedding method:** `{semantic_report['embedding_method']}`")
    if semantic_report["pairwise"]:
        st.dataframe(
            semantic_report["pairwise"],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("At least two videos with transcripts are needed for semantic comparison.")
    if semantic_report["evidence"]:
        for s_item in semantic_report["evidence"]:
            with st.expander(
                f"{s_item['type'].replace('_', ' ').title()} ({s_item['evidence_id']})"
            ):
                st.write("Affected videos: " + ", ".join(s_item["video_titles"]))
                if s_item.get("similarity_metrics"):
                    st.json(s_item["similarity_metrics"])
                st.caption(s_item["why_it_matters"])

    st.write("")
    st.subheader("Content Structure Analysis")
    st.caption(
        "This is transcript-based structural comparison, not audience "
        "retention or an automated policy determination."
    )
    overview_left, overview_middle, overview_right = st.columns(3)
    overview_left.metric("Videos analyzed", content_report["videos_analyzed"])
    overview_middle.metric(
        "Repeated opening patterns",
        len(content_report["repeated_openings"]),
    )
    overview_right.metric(
        "Repeated ending patterns",
        len(content_report["repeated_endings"]),
    )

    if content_report["missing_transcripts"]:
        st.warning(
            "Missing transcripts: "
            + ", ".join(content_report["missing_transcripts"])
        )

    st.markdown("**Most repeated opening patterns**")
    if content_report["repeated_openings"]:
        for finding in content_report["repeated_openings"]:
            with st.container(border=True):
                st.write(f"Phrase: `{finding['phrase']}`")
                st.caption("Appears in " + ", ".join(finding["video_titles"]))
                st.write(finding["evidence_excerpt"])
    else:
        st.info("No exact repeated opening phrase was found.")

    st.markdown("**Repeated transcript passages**")
    if content_report["repeated_middle"]:
        for finding in content_report["repeated_middle"]:
            with st.container(border=True):
                st.write(f"Repeated middle passage: `{finding['phrase']}`")
                st.caption("Appears in " + ", ".join(finding["video_titles"]))
                st.write(finding["evidence_excerpt"])
    else:
        st.info("No exact repeated middle passage was found.")

    st.markdown("**Ending similarity overview**")
    if content_report["repeated_endings"]:
        for finding in content_report["repeated_endings"]:
            with st.container(border=True):
                st.write(f"Repeated ending: `{finding['phrase']}`")
                st.caption("Appears in " + ", ".join(finding["video_titles"]))
                st.write(finding["evidence_excerpt"])
    else:
        st.info("No exact repeated ending phrase was found.")

    st.markdown("**Opening-to-ending promise review**")
    if content_report["ending_promise_resolution"]:
        st.dataframe(
            content_report["ending_promise_resolution"],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No transcript is available for opening-to-ending review.")

    st.markdown("**Video-to-video comparison**")
    if content_report["pairwise"]:
        st.dataframe(
            content_report["pairwise"],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("At least two videos with transcripts are needed.")

    st.markdown("**Recommendations**")
    for recommendation in content_report["recommendations"]:
        st.write("- " + recommendation)
    st.caption(content_report["caution"])

    st.write("")
    st.subheader("Visual Thumbnail Intelligence")
    st.caption(
        "Visual similarity is descriptive evidence based on public "
        "thumbnail images, not an assessment of policy compliance."
    )
    visual_left, visual_middle, visual_right = st.columns(3)
    visual_left.metric("Thumbnails analyzed", visual_report["thumbnails_analyzed"])
    visual_middle.metric(
        "Repeated visual groups",
        len(visual_report["repeated_templates"]),
    )
    visual_right.metric(
        "Repeated OCR phrases",
        len(visual_report["repeated_ocr_phrases"]),
    )

    if visual_report["missing_thumbnails"]:
        st.warning(
            "Missing thumbnails: "
            + ", ".join(visual_report["missing_thumbnails"])
        )
    if visual_report["download_failures"]:
        for failure in visual_report["download_failures"]:
            st.warning(f"{failure['video_title']}: {failure['reason']}")

    st.markdown("**Most similar thumbnail pairs**")
    if visual_report["most_similar_pairs"]:
        records_by_id = {record.video_id: record for record in visual_records}
        for pair in visual_report["most_similar_pairs"][:5]:
            with st.container(border=True):
                st.write(
                    f"{pair['video_a']} vs {pair['video_b']} "
                    f"- {pair['overall_similarity']:.1%}"
                )
                st.caption(pair["evidence"])
                columns = st.columns(2)
                record_a = records_by_id.get(pair["video_a_id"])
                record_b = records_by_id.get(pair["video_b_id"])
                if record_a:
                    columns[0].image(
                        record_a.cached_path,
                        caption=record_a.title,
                        use_container_width=True,
                    )
                if record_b:
                    columns[1].image(
                        record_b.cached_path,
                        caption=record_b.title,
                        use_container_width=True,
                    )
    else:
        st.info("At least two valid thumbnails are needed for pair comparison.")

    st.markdown("**Repeated visual templates**")
    if visual_report["repeated_templates"]:
        for group in visual_report["repeated_templates"]:
            st.write("- " + ", ".join(group["video_titles"]))
    else:
        st.info("No repeated visual template reached the 78% group threshold.")

    st.markdown("**Repeated OCR text**")
    if visual_report["repeated_ocr_phrases"]:
        for finding in visual_report["repeated_ocr_phrases"]:
            st.write(
                f"`{finding['phrase']}` appears in "
                + ", ".join(finding["video_titles"])
            )
    else:
        st.info("No repeated OCR phrase was found.")

    st.markdown("**Dominant color analysis**")
    if visual_report["dominant_colors"]:
        st.dataframe(
            visual_report["dominant_colors"],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No valid thumbnail palette was available.")

    st.markdown("**Visual recommendations**")
    for recommendation in visual_report["recommendations"]:
        st.write("- " + recommendation)
    st.caption(visual_report["caution"])

    with st.expander(f"Recent public videos ({len(videos)})"):
        for video in videos:
            with st.container(border=True):
                st.markdown(f"**{video['title']}**")
                st.caption(
                    f"Published: {video.get('published_at') or 'Unavailable'}"
                )
                cols = st.columns(3)
                cols[0].metric(
                    "Views",
                    _format_compact_number(video.get("view_count")),
                )
                cols[1].metric(
                    "Likes",
                    _format_compact_number(video.get("like_count")),
                )
                cols[2].metric(
                    "Comments",
                    _format_compact_number(video.get("comment_count")),
                )
else:
    st.write("")
    st.subheader("Analysis Results")
    st.markdown(
        """
        <div class="placeholder">
            <strong>Ready for channel analysis</strong><br>
            Enter a YouTube channel above to run an advisory health, metadata,
            and policy-risk review.
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("Add a transcript manually"):
    uploaded = st.file_uploader(
        "Upload one or more WebVTT or SRT transcripts",
        type=["vtt", "srt"],
        accept_multiple_files=True,
    )
    manual_segments = []
    for index, uploaded_file in enumerate(uploaded):
        try:
            segments = parse_vtt_or_srt(
                uploaded_file.name,
                uploaded_file.getvalue(),
            )
            st.success(
                f"Parsed {len(segments)} timestamped segments from "
                f"{uploaded_file.name}"
            )
            st.text_area(
                "Transcript preview",
                value=segments_to_text(segments),
                height=180,
                disabled=True,
                key=f"preview-{index}",
            )
            manual_segments.append(
                {
                    "video_id": f"manual-{index}",
                    "title": uploaded_file.name,
                    "segments": segments,
                }
            )
        except ValueError as exc:
            st.error(str(exc))

    pasted = st.text_area("Or paste one transcript")
    if pasted.strip():
        manual_segments.append(
            {
                "video_id": "pasted-1",
                "title": "Pasted transcript",
                "segments": [
                    TranscriptSegment(
                        start=0.0,
                        duration=0.0,
                        text=pasted,
                    )
                ],
            }
        )
        st.success("Pasted transcript received.")

    if len(manual_segments) >= 1:
        manual_report = analyze_channel_content(manual_segments)
        st.subheader("Manual Transcript Comparison")
        st.metric("Videos analyzed", manual_report["videos_analyzed"])
        st.write(
            "Repeated openings:",
            len(manual_report["repeated_openings"]),
        )
        st.write(
            "Repeated endings:",
            len(manual_report["repeated_endings"]),
        )
        if manual_report["pairwise"]:
            st.dataframe(
                manual_report["pairwise"],
                use_container_width=True,
                hide_index=True,
            )
        for recommendation in manual_report["recommendations"]:
            st.write("- " + recommendation)
        st.caption(manual_report["caution"])

with st.expander("Add thumbnails manually"):
    uploaded_thumbnails = st.file_uploader(
        "Upload one or more thumbnail images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="manual-thumbnails",
    )
    manual_records = []
    for index, uploaded_image in enumerate(uploaded_thumbnails):
        try:
            record = analyze_uploaded_thumbnail(
                f"manual-thumbnail-{index}",
                uploaded_image.name,
                uploaded_image.getvalue(),
                THUMBNAIL_CACHE_DIR,
            )
            manual_records.append(record)
            st.image(
                record.cached_path,
                caption=f"{record.title} - OCR: {record.ocr_text or 'No text detected'}",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(
                f"{uploaded_image.name}: invalid or unavailable image "
                f"({type(exc).__name__})"
            )

    if len(manual_records) >= 1:
        manual_visual_report = analyze_visual_channel(
            manual_records,
            [],
            [],
        )
        st.subheader("Manual Thumbnail Comparison")
        st.metric(
            "Thumbnails analyzed",
            manual_visual_report["thumbnails_analyzed"],
        )
        if manual_visual_report["most_similar_pairs"]:
            st.dataframe(
                manual_visual_report["most_similar_pairs"],
                use_container_width=True,
                hide_index=True,
            )
        for recommendation in manual_visual_report["recommendations"]:
            st.write("- " + recommendation)
        st.caption(manual_visual_report["caution"])
