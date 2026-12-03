"""
app.py
------
Streamlit web application for "Design and Develop an Intelligent Chatbot Using OpenAI API".
Supports free OpenAI-compatible providers, domain personas, multilingual responses,
voice input via Whisper, persistent local chat history, and transcript downloads.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from chatbot_engine import (
    DOMAIN_PROMPTS,
    PROVIDER_PRESETS,
    SUPPORTED_LANGUAGES,
    build_client,
    build_system_prompt,
    normalize_provider_key,
    stream_chat_completion,
    supports_voice_transcription,
    transcribe_audio,
)
from history_manager import (
    create_session_id,
    delete_session,
    format_transcript_json,
    format_transcript_txt,
    generate_session_title,
    list_sessions,
    load_session,
    save_session,
)

# Load environment variables from .env if present
load_dotenv()

st.set_page_config(
    page_title="Intelligent AI Chatbot",
    page_icon="🤖",
    layout="wide",
)


def _init_session_state() -> None:
    """Initialize Streamlit session state variables on first run."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = create_session_id()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_audio_hash" not in st.session_state:
        st.session_state.last_audio_hash = None


def _reset_to_new_chat() -> None:
    """Start a fresh chat session without deleting saved sessions."""
    st.session_state.session_id = create_session_id()
    st.session_state.messages = []
    st.session_state.last_audio_hash = None


def _clear_active_chat() -> None:
    """Clear messages in the active chat and delete its saved JSON file if present."""
    delete_session(st.session_state.session_id)
    st.session_state.messages = []
    st.session_state.last_audio_hash = None


def _now_time_str() -> str:
    """Return a compact timestamp string for message metadata."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    _init_session_state()

    # Read defaults from .env
    env_provider = normalize_provider_key(os.getenv("PROVIDER", "groq"))
    env_api_key = os.getenv("API_KEY", "")
    env_model_name = os.getenv("MODEL_NAME", "").strip()

    # -----------------------------------------------------------------------
    # Sidebar: Provider, Model, Persona, Language, Controls & History
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.title("⚙️ Chatbot Settings")

        provider_keys = list(PROVIDER_PRESETS.keys())
        default_provider_idx = provider_keys.index(env_provider)
        selected_provider = st.selectbox(
            "API Provider",
            options=provider_keys,
            index=default_provider_idx,
            format_func=lambda k: PROVIDER_PRESETS[k]["label"],
        )

        preset = PROVIDER_PRESETS[selected_provider]
        preset_models: list[str] = list(preset["models"])

        # Allow selecting a preset model or typing any custom model ID
        custom_option = "Custom model..."
        model_options = preset_models + [custom_option]

        default_model_idx = 0
        if env_model_name and selected_provider == env_provider:
            if env_model_name in preset_models:
                default_model_idx = preset_models.index(env_model_name)
            else:
                default_model_idx = len(model_options) - 1

        chosen_model_option = st.selectbox(
            "Model",
            options=model_options,
            index=default_model_idx,
        )

        if chosen_model_option == custom_option:
            fallback_custom = (
                env_model_name
                if (env_model_name and selected_provider == env_provider)
                else preset["default_model"]
            )
            selected_model = st.text_input(
                "Custom Model Name",
                value=fallback_custom,
                help="Enter any model ID supported by the selected provider.",
            )
        else:
            selected_model = chosen_model_option

        api_key_input = st.text_input(
            "API Key (overrides .env)",
            value=env_api_key,
            type="password",
            help=f"Get a key at {preset['key_help_url']}",
        )
        st.caption(f"Free API key link: [{preset['label']}]({preset['key_help_url']})")

        st.divider()

        domain = st.selectbox(
            "Domain Assistant",
            options=list(DOMAIN_PROMPTS.keys()),
            index=0,
        )

        language = st.selectbox(
            "Response Language",
            options=SUPPORTED_LANGUAGES,
            index=0,
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.5,
            value=0.7,
            step=0.1,
            help="Lower values are more focused; higher values are more creative.",
        )

        st.divider()

        # New Chat & Clear buttons
        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("🆕 New Chat", use_container_width=True):
                _reset_to_new_chat()
                st.rerun()
        with col_clear:
            if st.button("🗑️ Clear", use_container_width=True):
                _clear_active_chat()
                st.rerun()

        # Download Transcript (.txt and .json)
        st.subheader("📥 Download Transcript")
        has_messages = len(st.session_state.messages) > 0
        current_metadata = {
            "provider": preset["label"],
            "model": selected_model,
            "domain": domain,
            "language": language,
            "temperature": temperature,
        }
        current_title = generate_session_title(st.session_state.messages)

        col_txt, col_json = st.columns(2)
        with col_txt:
            txt_data = format_transcript_txt(
                st.session_state.messages,
                metadata=current_metadata,
                title=current_title,
            )
            st.download_button(
                label=".TXT",
                data=txt_data,
                file_name=f"{st.session_state.session_id}.txt",
                mime="text/plain",
                disabled=not has_messages,
                use_container_width=True,
            )
        with col_json:
            json_data = format_transcript_json(
                st.session_state.session_id,
                st.session_state.messages,
                metadata=current_metadata,
                title=current_title,
            )
            st.download_button(
                label=".JSON",
                data=json_data,
                file_name=f"{st.session_state.session_id}.json",
                mime="application/json",
                disabled=not has_messages,
                use_container_width=True,
            )

        st.divider()

        # Saved Chat History
        st.subheader("💬 Chat History")
        saved_sessions = list_sessions()
        if not saved_sessions:
            st.caption("No saved conversations yet.")
        else:
            for item in saved_sessions:
                sid = item["session_id"]
                is_active = sid == st.session_state.session_id
                prefix = "▶ " if is_active else ""
                label = f"{prefix}{item['title']} ({item['message_count']})"

                hist_col, del_col = st.columns([5, 1])
                with hist_col:
                    if st.button(
                        label,
                        key=f"load_{sid}",
                        use_container_width=True,
                        type="primary" if is_active else "secondary",
                    ):
                        loaded = load_session(sid)
                        if loaded:
                            st.session_state.session_id = loaded["session_id"]
                            st.session_state.messages = loaded.get("messages", [])
                            st.session_state.last_audio_hash = None
                            st.rerun()
                with del_col:
                    if st.button("✕", key=f"del_{sid}", help="Delete this session"):
                        delete_session(sid)
                        if is_active:
                            _reset_to_new_chat()
                        st.rerun()

    # -----------------------------------------------------------------------
    # Main Chat Interface
    # -----------------------------------------------------------------------
    st.title("🤖 Intelligent AI Chatbot")
    st.caption(
        f"**Domain:** {domain} | **Language:** {language} | "
        f"**Provider:** {preset['label']} (`{selected_model}`)"
    )

    # Render conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Voice-based input (Whisper transcription on Groq/OpenAI)
    voice_prompt: str | None = None
    voice_supported = supports_voice_transcription(selected_provider)

    with st.expander("🎙️ Voice Input (Whisper Speech-to-Text)", expanded=False):
        if not voice_supported:
            st.info(
                f"Voice transcription requires Groq Free Tier or Official OpenAI API. "
                f"({preset['label']} does not expose a Whisper endpoint.)"
            )
        audio_data = st.audio_input(
            "Record your question",
            disabled=not voice_supported,
            key="voice_recorder",
        )
        if audio_data is not None and voice_supported:
            audio_bytes = audio_data.getvalue()
            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if audio_hash != st.session_state.last_audio_hash:
                if not api_key_input.strip():
                    st.warning("Please enter your API key in the sidebar to transcribe audio.")
                else:
                    try:
                        with st.spinner("Transcribing voice input..."):
                            client = build_client(selected_provider, api_key_input)
                            transcribed = transcribe_audio(
                                client, audio_data, selected_provider
                            )
                        st.session_state.last_audio_hash = audio_hash
                        if transcribed:
                            voice_prompt = transcribed
                        else:
                            st.warning("No speech detected in the recording.")
                    except Exception as exc:
                        st.error(f"Voice transcription failed: {exc}")

    # Text chat input
    text_prompt = st.chat_input("Type your message here...")
    user_prompt = voice_prompt or text_prompt

    if user_prompt:
        if not api_key_input.strip():
            st.warning(
                "Please enter an API key in the sidebar (or set API_KEY in your .env file)."
            )
            st.stop()

        if not selected_model.strip():
            st.warning("Please select or enter a valid model name in the sidebar.")
            st.stop()

        # Append and display user message
        user_msg = {
            "role": "user",
            "content": user_prompt,
            "timestamp": _now_time_str(),
        }
        st.session_state.messages.append(user_msg)
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Stream assistant response
        system_prompt = build_system_prompt(domain, language)
        with st.chat_message("assistant"):
            try:
                client = build_client(selected_provider, api_key_input)
                response_text = st.write_stream(
                    stream_chat_completion(
                        client=client,
                        model=selected_model,
                        messages=st.session_state.messages,
                        system_prompt=system_prompt,
                        temperature=temperature,
                    )
                )
            except Exception as exc:
                st.error(f"API Error: {exc}")
                # Remove the unanswered user message if the API call failed
                st.session_state.messages.pop()
                st.stop()

        # Save assistant reply and persist session
        assistant_msg = {
            "role": "assistant",
            "content": str(response_text),
            "timestamp": _now_time_str(),
        }
        st.session_state.messages.append(assistant_msg)

        save_session(
            session_id=st.session_state.session_id,
            messages=st.session_state.messages,
            metadata=current_metadata,
        )
        st.rerun()


if __name__ == "__main__":
    main()