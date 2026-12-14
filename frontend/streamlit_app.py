import hashlib
import html
import json
import re
from pathlib import Path

import requests
import streamlit as st
import yaml


# ==================================================
# Configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

API_URL = "http://127.0.0.1:8000"

IMAGE_METADATA_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "images.jsonl"
)

CATEGORIES_PATH = PROJECT_ROOT / "config" / "categories.yaml"


# ==================================================
# Page Configuration
# ==================================================

st.set_page_config(
    page_title="SpaceVerse AI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# Styling
# ==================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp {
        background:
            radial-gradient(ellipse at 15% 10%, rgba(103,80,164,.24), transparent 38%),
            radial-gradient(ellipse at 85% 75%, rgba(39,111,160,.20), transparent 40%),
            linear-gradient(135deg,#080d1b,#11152b 55%,#101b32);
        color: #f1f2ff;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: rgba(15,20,42,.88);
        border-right: 1px solid rgba(255,255,255,.10);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 1250px;
    }

    .hero {
        padding: 28px;
        margin-bottom: 25px;
        border: 1px solid rgba(255,255,255,.15);
        border-radius: 22px;
        background: linear-gradient(
            135deg,
            rgba(120,100,190,.20),
            rgba(50,110,160,.12)
        );
        backdrop-filter: blur(18px);
        box-shadow: 0 8px 32px rgba(0,0,0,.20);
    }

    .hero h1 {
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        color: white;
    }

    .hero p {
        color: #c2c8e5;
        margin-top: 8px;
    }

    .section-title {
        color: #e8eaff;
        font-size: 1.35rem;
        font-weight: 700;
        margin: 18px 0;
    }

    [data-testid="stChatMessage"] {
        background: rgba(255,255,255,.055);
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 18px;
        padding: 16px;
        margin-bottom: 14px;
        backdrop-filter: blur(12px);
    }

    div[data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,.13);
        border-radius: 14px;
        background: rgba(255,255,255,.035);
    }

    div.stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(180,170,255,.30);
        background: rgba(120,100,190,.16);
        color: white;
    }

    div.stButton > button:hover {
        border-color: #b9a7e8;
        background: rgba(120,100,190,.30);
        color: white;
    }

    [data-testid="stAudioInput"] {
        border: 1px solid rgba(185,167,232,.30);
        border-radius: 14px;
        background: rgba(120,100,190,.12);
        padding: 4px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# Load Data
# ==================================================

@st.cache_data
def load_categories():
    if not CATEGORIES_PATH.exists():
        return {}

    with CATEGORIES_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    return data.get("categories", {})


@st.cache_data
def load_images():
    if not IMAGE_METADATA_PATH.exists():
        return []

    records = []

    with IMAGE_METADATA_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                relative_path = record.get("local_path")

                if not relative_path:
                    continue

                image_path = (
                    PROJECT_ROOT / relative_path
                ).resolve()

                if image_path.is_file():
                    record["_resolved_path"] = str(image_path)
                    records.append(record)

            except (json.JSONDecodeError, OSError, TypeError):
                continue

    return records


categories = load_categories()
images = load_images()


# ==================================================
# Image Helpers
# ==================================================

def get_topic_name(topic_id):
    return categories.get(topic_id, {}).get(
        "name",
        topic_id.replace("_", " ").title(),
    )


def detect_topic(text):
    normalized_text = text.lower()
    scores = {}

    for topic_id, category in categories.items():
        keywords = category.get("keywords", [])

        matched = [
            keyword
            for keyword in keywords
            if keyword.lower() in normalized_text
        ]

        if matched:
            scores[topic_id] = len(matched)

    return max(scores, key=scores.get) if scores else None


def user_requested_images(question):
    """
    Detect explicit image requests in English and Arabic.
    """

    normalized = question.lower().strip()

    image_patterns = [
        r"\bimage\b",
        r"\bimages\b",
        r"\bpicture\b",
        r"\bpictures\b",
        r"\bphoto\b",
        r"\bphotos\b",
        r"\bshow\s+me\s+(?:an?\s+)?(?:image|picture|photo)",
        r"\bshow\s+(?:an?\s+)?(?:image|picture|photo)",
        r"\bdisplay\s+(?:an?\s+)?(?:image|picture|photo)",
        r"صورة",
        r"صور",
        r"الصورة",
        r"الصور",
        r"وريني\s+(?:صورة|صور)",
        r"اعرض\s+(?:لي\s+)?(?:صورة|صور)",
        r"أعرض\s+(?:لي\s+)?(?:صورة|صور)",
        r"عايز(?:ة)?\s+(?:صورة|صور)",
        r"ممكن\s+(?:صورة|صور)",
        r"هات\s+(?:صورة|صور)",
        r"ابعت\s+(?:لي\s+)?(?:صورة|صور)",
        r"أبعت\s+(?:لي\s+)?(?:صورة|صور)",
        r"ابعث\s+(?:لي\s+)?(?:صورة|صور)",
        r"اظهر\s+(?:صورة|صور)",
        r"أظهر\s+(?:صورة|صور)",
    ]

    return any(
        re.search(pattern, normalized)
        for pattern in image_patterns
    )


def infer_image_topic(question, conversation_history=None):
    """
    Infer the image topic from the current question or
    the most recent relevant user question.
    """

    # Explicit sidebar selection has highest priority.
    if selected_topic != "all":
        return selected_topic

    # First, inspect the current question.
    detected = detect_topic(question)

    if detected:
        return detected

    # Explicit Arabic references to the Sun.
    normalized = question.lower()

    sun_patterns = [
        "الشمس",
        "الشمسية",
        "الشمس؟",
        "sun",
        "solar",
    ]

    if any(term in normalized for term in sun_patterns):
        return "solar_system"

    if not conversation_history:
        return None

    # Search previous user questions, newest first.
    for message in reversed(conversation_history):

        if message.get("role") != "user":
            continue

        previous_question = message.get("content", "").strip()

        if not previous_question:
            continue

        # Skip previous image requests.
        if user_requested_images(previous_question):
            continue

        detected = detect_topic(previous_question)

        if detected:
            return detected

        previous_normalized = previous_question.lower()

        if any(
            term in previous_normalized
            for term in sun_patterns
        ):
            return "solar_system"

    return None

def get_topic_images(topic_id, limit=None):
    matching = [
        image
        for image in images
        if image.get("topic") == topic_id
    ]

    matching.sort(
        key=lambda item: (
            item.get("license_status")
            != "approved_license_recorded",
            item.get("title", ""),
        )
    )

    return matching[:limit] if limit else matching


def clean_credit(value):
    if not value:
        return ""

    value = re.sub(r"<[^>]+>", " ", str(value))

    return html.unescape(value).strip()


def show_image_details(record):
    attribution = clean_credit(
        record.get("attribution") or record.get("author")
    )

    st.caption(
        f"License: {record.get('license', 'Not specified')}"
    )

    if attribution:
        st.caption(f"Attribution: {attribution}")

    if record.get("license_status") == "provisional_review_required":
        st.warning("License review required.")

    if record.get("source_url"):
        st.markdown(
            f"[View original source]({record['source_url']})"
        )


def render_inline_images(records):
    if not records:
        return

    st.markdown("**Related scientific images**")

    columns = st.columns(min(len(records), 2))

    for index, record in enumerate(records):
        with columns[index % len(columns)]:
            st.image(
                record["_resolved_path"],
                use_container_width=True,
            )

            st.caption(
                record.get("title", "Scientific image")
            )

            with st.expander("Image information"):
                st.write(record.get("description", ""))
                show_image_details(record)


def render_citations(citations):
    if not citations:
        return

    with st.expander("Scientific Sources"):
        for index, citation in enumerate(citations, 1):
            st.markdown(
                f"**{index}. {citation.get('title', 'Untitled')}**"
            )

            authors = citation.get("authors", [])

            if authors:
                st.caption(", ".join(authors))

            pages = citation.get("pages", [])

            if pages:
                st.caption(
                    f"Pages: {', '.join(map(str, pages))}"
                )

            url = (
                citation.get("source_url")
                or citation.get("pdf_url")
            )

            if url:
                st.markdown(
                    f"[Open scientific source]({url})"
                )

            st.divider()


# ==================================================
# Session State
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "page" not in st.session_state:
    st.session_state.page = "Chat"

if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None

if "voice_input_version" not in st.session_state:
    st.session_state.voice_input_version = 0


# ==================================================
# Sidebar
# ==================================================

with st.sidebar:

    st.markdown("## 🌌 SpaceVerse AI")

    st.caption("Explore the universe through science.")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Choose a section",
        ["Chat", "Image Gallery"],
        index=(
            0 if st.session_state.page == "Chat" else 1
        ),
        label_visibility="collapsed",
    )

    st.session_state.page = page

    st.divider()

    st.markdown("### Explore by Topic")

    topic_options = {
        "all": "All Topics",
        **{
            topic_id: get_topic_name(topic_id)
            for topic_id in categories
        },
    }

    selected_topic = st.selectbox(
        "Select a scientific topic",
        options=list(topic_options.keys()),
        format_func=lambda topic: topic_options[topic],
        key="selected_topic",
    )

    st.caption(
        "Choose a topic to focus your scientific questions."
    )

    st.divider()

    st.markdown("### LLM Settings")

    provider = st.selectbox(
        "AI Provider",
        ["Automatic", "Gemini", "Groq", "OpenRouter"],
    )

    st.caption(
        "Automatic lets the backend select an available provider."
    )

    st.divider()

    if st.button(
        "Clear Conversation",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.session_state.last_audio_hash = None
        st.session_state.voice_input_version += 1

        st.rerun()


# ==================================================
# Process Chat Question
# ==================================================

def process_question(question):

    conversation_history = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in st.session_state.messages
        if (
            message.get("role") in {"user", "assistant"}
            and message.get("content", "").strip()
        )
    ][-10:]

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching scientific sources and generating an answer..."
        ):

            try:
                payload = {
                    "question": question,
                    "conversation_history": conversation_history,
                }

                if selected_topic != "all":
                    payload["topic"] = selected_topic

                if provider != "Automatic":
                    payload["preferred_provider"] = provider.lower()

                response = requests.post(
                    f"{API_URL}/chat/",
                    json=payload,
                    timeout=180,
                )

                response.raise_for_status()

                data = response.json()

                answer = data.get(
                    "answer",
                    "No answer returned.",
                )

                citations = data.get("citations", [])
                actual_provider = data.get("provider")

                related_images = []

                if user_requested_images(question):

                    image_topic = infer_image_topic(
                        question=question,
                        conversation_history=conversation_history,
                    )

                    if image_topic:
                        related_images = get_topic_images(
                            image_topic,
                            limit=2,
                        )

                    if not related_images:
                        st.info(
                            "No matching local images were found "
                            "for this topic."
                        )

                st.markdown(answer)

                render_inline_images(related_images)
                render_citations(citations)

                if actual_provider:
                    st.caption(
                        f"AI Provider: {actual_provider}"
                    )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "provider": actual_provider,
                        "images": related_images,
                    }
                )

            except requests.exceptions.ConnectionError:

                error = (
                    "Cannot connect to the backend. "
                    "Make sure FastAPI is running at "
                    "http://127.0.0.1:8000."
                )

                st.error(error)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error}
                )

            except requests.exceptions.HTTPError as exc:

                error = f"Backend error: {exc.response.text}"

                st.error(error)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error}
                )

            except requests.exceptions.Timeout:

                error = (
                    "The request timed out. Please try again."
                )

                st.error(error)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error}
                )

            except Exception as exc:

                error = f"Unexpected error: {exc}"

                st.error(error)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error}
                )

# ==================================================
# Process Voice Recording
# ==================================================

def process_audio(audio_file):

    audio_bytes = audio_file.getvalue()

    if not audio_bytes:
        st.warning("The recording is empty. Please try again.")
        return

    audio_hash = hashlib.sha256(
        audio_bytes
    ).hexdigest()

    if audio_hash == st.session_state.last_audio_hash:
        return

    st.session_state.last_audio_hash = audio_hash

    with st.spinner("Transcribing your recording with Whisper..."):

        try:
            audio_type = audio_file.type or "audio/wav"

            extension = (
                ".webm"
                if "webm" in audio_type
                else ".ogg"
                if "ogg" in audio_type
                else ".wav"
            )

            stt_response = requests.post(
                f"{API_URL}/voice/speech-to-text",
                files={
                    "file": (
                        f"microphone_recording{extension}",
                        audio_bytes,
                        audio_type,
                    )
                },
                timeout=180,
            )

            stt_response.raise_for_status()

            transcription_data = stt_response.json()

            transcribed_text = (
                transcription_data.get("text", "").strip()
            )

            detected_language = (
                transcription_data.get("language", "unknown")
            )

            if not transcribed_text:
                st.warning(
                    "No speech was detected. Please record again."
                )
                return

            st.success("Speech recognized successfully.")

            st.markdown("**Recognized question:**")

            st.info(transcribed_text)

            st.caption(
                f"Detected language: {detected_language}"
            )

            process_question(transcribed_text)

            # Reset microphone to allow another recording.
            st.session_state.last_audio_hash = None
            st.session_state.voice_input_version += 1

            st.rerun()

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to the backend. "
                "Make sure FastAPI is running."
            )

        except requests.exceptions.HTTPError as exc:
            st.error(
                f"Speech recognition error: {exc.response.text}"
            )

        except requests.exceptions.Timeout:
            st.error(
                "Speech recognition timed out. Please try again."
            )

        except Exception as exc:
            st.error(
                f"Unexpected voice processing error: {exc}"
            )


# ==================================================
# Main Header
# ==================================================

st.markdown(
    """
    <div class="hero">
        <h1>🌌 SpaceVerse AI</h1>
        <p>
            Your AI-powered educational companion
            for exploring space science.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# Chat Page
# ==================================================

if st.session_state.page == "Chat":

    st.markdown(
        '<div class="section-title">Explore the Universe</div>',
        unsafe_allow_html=True,
    )

    if selected_topic != "all":
        st.caption(
            f"Current topic: {get_topic_name(selected_topic)}"
        )
    else:
        st.caption(
            "Ask questions across all space science topics."
        )

    # ----------------------------------------------
    # Display Chat History
    # ----------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                render_inline_images(
                    message.get("images", [])
                )

                render_citations(
                    message.get("citations", [])
                )

                if message.get("provider"):
                    st.caption(
                        f"AI Provider: {message['provider']}"
                    )

    # ----------------------------------------------
    # Text and Voice Input
    # ----------------------------------------------

    input_col, mic_col = st.columns(
        [0.84, 0.16],
        vertical_alignment="bottom",
    )

    with input_col:
        question = st.chat_input(
            "Ask a question about space science..."
        )

    with mic_col:
        audio_file = st.audio_input(
            "🎙️",
            key=(
                f"voice_input_"
                f"{st.session_state.voice_input_version}"
            ),
            label_visibility="collapsed",
        )

    # ----------------------------------------------
    # Handle Text Input
    # ----------------------------------------------

    if question:
        process_question(question)
        st.rerun()

    # ----------------------------------------------
    # Handle Voice Input
    # ----------------------------------------------

    if audio_file is not None:
        process_audio(audio_file)


# ==================================================
# Image Gallery
# ==================================================

elif st.session_state.page == "Image Gallery":

    st.markdown(
        '<div class="section-title">Scientific Image Gallery</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Explore scientific images from the project's existing collection."
    )

    if not images:

        st.warning(
            "No local images were found in the metadata."
        )

    else:

        gallery_topic = st.selectbox(
            "Select a topic",
            options=list(categories.keys()),
            format_func=get_topic_name,
        )

        topic_images = get_topic_images(gallery_topic)

        st.markdown(
            f"**{get_topic_name(gallery_topic)}**"
        )

        for start in range(0, len(topic_images), 3):

            columns = st.columns(3)

            for offset, record in enumerate(
                topic_images[start:start + 3]
            ):

                with columns[offset]:

                    st.image(
                        record["_resolved_path"],
                        use_container_width=True,
                    )

                    st.markdown(
                        f"**{record.get('title', 'Untitled')}**"
                    )

                    if record.get("description"):
                        st.caption(record["description"])

                    with st.expander("Source and license"):
                        show_image_details(record)


