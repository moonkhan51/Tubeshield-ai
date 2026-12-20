"""TubeShield AI Streamlit application."""

from dotenv import load_dotenv
import streamlit as st

from modules.config import DATABASE_PATH
from modules.database import (
    create_analysis,
    initialize_database,
    save_videos,
    save_analysis_result,
)
from modules.content_similarity import analyze_channel_content
from modules.transcripts import (
    TranscriptSegment,
    TranscriptUnavailableError,
    fetch_public_transcript,
    parse_vtt_or_srt,
    segments_to_text,
)
from modules.validators import normalize_channel_input
from modules.youtube_fetcher import (
    YouTubeConfigurationError,
    YouTubeFetchError,
    YouTubeFetcher,
)

load_dotenv()
initialize_database(DATABASE_PATH)

st.set_page_config(page_title="TubeShield AI", page_icon="T", layout="wide")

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
            border: 1px dashed #d1d5db; border-radius: 14px;
            padding: 2.5rem 1.5rem; text-align: center;
            color: #6b7280; background: #fafafa;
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
                analysis_id = create_analysis(
                    DATABASE_PATH,
                    channel_reference,
                    channel.channel_id,
                )
                save_videos(DATABASE_PATH, analysis_id, videos)
                transcript_videos = []
                missing_video_titles = []
                with st.spinner("Checking public transcripts and comparing video sections..."):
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
                save_analysis_result(DATABASE_PATH, analysis_id, content_report)

                st.success(f"Fetched public metadata for {channel.title}")
                left, middle, right = st.columns(3)
                left.metric(
                    "Subscribers",
                    f"{channel.subscriber_count:,}"
                    if channel.subscriber_count is not None
                    else "Unavailable",
                )
                middle.metric(
                    "Channel views",
                    f"{channel.view_count:,}"
                    if channel.view_count is not None
                    else "Unavailable",
                )
                right.metric(
                    "Public videos",
                    f"{channel.video_count:,}"
                    if channel.video_count is not None
                    else "Unavailable",
                )

                st.write("**Channel ID:**", channel.channel_id)
                if channel.description:
                    with st.expander("Channel description"):
                        st.write(channel.description)

                st.subheader("Recent public videos")
                for video in videos:
                    with st.container(border=True):
                        st.markdown(f"**{video['title']}**")
                        st.caption(
                            f"Published: {video.get('published_at') or 'Unavailable'}"
                        )
                        cols = st.columns(3)
                        cols[0].metric(
                            "Views",
                            f"{video['view_count']:,.0f}"
                            if video["view_count"] is not None
                            else "Unavailable",
                        )
                        cols[1].metric(
                            "Likes",
                            f"{video['like_count']:,.0f}"
                            if video["like_count"] is not None
                            else "Unavailable",
                        )
                        cols[2].metric(
                            "Comments",
                            f"{video['comment_count']:,.0f}"
                            if video["comment_count"] is not None
                            else "Unavailable",
                        )

                st.write("")
                st.subheader("Content Structure Analysis")
                st.caption(
                    "This is transcript-based structural comparison, not audience "
                    "retention or an automated policy determination."
                )

                overview_left, overview_middle, overview_right = st.columns(3)
                overview_left.metric(
                    "Videos analyzed",
                    content_report["videos_analyzed"],
                )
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
                            st.caption(
                                "Appears in "
                                + ", ".join(finding["video_titles"])
                            )
                            st.write(finding["evidence_excerpt"])
                else:
                    st.info("No exact repeated opening phrase was found.")

                st.markdown("**Repeated transcript passages**")
                if content_report["repeated_middle"]:
                    for finding in content_report["repeated_middle"]:
                        with st.container(border=True):
                            st.write(f"Repeated middle passage: `{finding['phrase']}`")
                            st.caption(
                                "Appears in "
                                + ", ".join(finding["video_titles"])
                            )
                            st.write(finding["evidence_excerpt"])
                else:
                    st.info("No exact repeated middle passage was found.")

                st.markdown("**Ending similarity overview**")
                if content_report["repeated_endings"]:
                    for finding in content_report["repeated_endings"]:
                        with st.container(border=True):
                            st.write(f"Repeated ending: `{finding['phrase']}`")
                            st.caption(
                                "Appears in "
                                + ", ".join(finding["video_titles"])
                            )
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
st.subheader("Analysis Results")
st.markdown(
    """
    <div class="placeholder">
        <strong>Health and policy-risk analysis is not available yet</strong><br>
        TubeShield AI only shows retrieved public metadata until evidence-based
        analysis rules are implemented.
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
