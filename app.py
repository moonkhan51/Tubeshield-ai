"""TubeShield AI Streamlit application."""

from dotenv import load_dotenv
import streamlit as st

from modules.config import DATABASE_PATH
from modules.database import initialize_database
from modules.validators import is_youtube_channel_url

load_dotenv()
initialize_database(DATABASE_PATH)

st.set_page_config(
    page_title="TubeShield AI",
    page_icon="T",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1080px;
            padding-top: 3rem;
        }
        .brand-mark {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: #ef4444;
            color: white;
            font-weight: 800;
            font-size: 22px;
        }
        .brand-row {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 0.25rem;
        }
        .results-placeholder {
            border: 1px dashed #d1d5db;
            border-radius: 14px;
            padding: 2.5rem 1.5rem;
            text-align: center;
            color: #6b7280;
            background: #fafafa;
        }
        .stButton > button {
            min-height: 46px;
            border-radius: 10px;
            background: #ef4444;
            color: white;
            border: none;
            font-weight: 700;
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
            <div style="font-size: 1.55rem; font-weight: 800;">TubeShield AI</div>
            <div style="color: #6b7280;">YouTube Channel Health Analyzer</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

with st.container(border=True):
    st.subheader("Analyze a YouTube channel")
    channel_url = st.text_input(
        "YouTube channel URL",
        placeholder="https://www.youtube.com/@channelname",
    )

    analyze = st.button("Analyze Channel", use_container_width=True)

    if analyze:
        if not is_youtube_channel_url(channel_url):
            st.error("Please enter a valid YouTube channel URL.")
        else:
            st.info("Channel analysis will be available in a future update.")

st.write("")
st.subheader("Analysis Results")
st.markdown(
    """
    <div class="results-placeholder">
        <strong>Results will appear here</strong><br>
        Enter a YouTube channel URL above to begin.
    </div>
    """,
    unsafe_allow_html=True,
)
