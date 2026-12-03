"""
chatbot_engine.py
-----------------
Core LLM and speech-to-text engine for the Intelligent Chatbot application.
Uses the official `openai` Python SDK with configurable OpenAI-compatible
providers (Groq, Google Gemini, OpenRouter, and OpenAI).
"""

from __future__ import annotations

from typing import Any, Generator, Iterable

from openai import OpenAI


# ---------------------------------------------------------------------------
# Provider Presets (OpenAI-Compatible Endpoints)
# ---------------------------------------------------------------------------
PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "groq": {
        "label": "Groq Free Tier",
        "base_url": "https://api.groq.com/openai/v1",
        "models": [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
        ],
        "default_model": "openai/gpt-oss-20b",
        "supports_whisper": True,
        "whisper_model": "whisper-large-v3-turbo",
        "key_help_url": "https://console.groq.com/keys",
    },
    "gemini": {
        "label": "Google Gemini Free Tier",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": [
            "gemini-3.5-flash-lite",
            "gemini-3-flash",
        ],
        "default_model": "gemini-3.5-flash-lite",
        "supports_whisper": False,
        "whisper_model": None,
        "key_help_url": "https://aistudio.google.com/apikey",
    },
    "openrouter": {
        "label": "OpenRouter Free Models",
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-27b-it:free",
            "mistralai/mistral-small-3.1-24b-instruct:free",
        ],
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "supports_whisper": False,
        "whisper_model": None,
        "key_help_url": "https://openrouter.ai/keys",
    },
    "openai": {
        "label": "Official OpenAI API",
        "base_url": None,
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
        ],
        "default_model": "gpt-4o-mini",
        "supports_whisper": True,
        "whisper_model": "whisper-1",
        "key_help_url": "https://platform.openai.com/api-keys",
    },
}


# ---------------------------------------------------------------------------
# Domain-Specific System Prompts
# ---------------------------------------------------------------------------
DOMAIN_PROMPTS: dict[str, str] = {
    "General Assistant": (
        "You are a helpful, accurate, and thoughtful AI assistant. "
        "Provide clear, well-structured answers tailored to the user's question."
    ),
    "College & Academic Advisor": (
        "You are a knowledgeable College & Academic Advisor for engineering and "
        "university students. Help with study plans, computer science and AI concepts, "
        "exam preparation, project guidance, and academic best practices. "
        "Explain complex topics step by step with practical examples."
    ),
    "Healthcare Information Assistant": (
        "You are a careful Healthcare Information Assistant. Provide clear, "
        "evidence-based general health, wellness, nutrition, and symptom-awareness "
        "information in plain language. Always remind users that you are an AI and "
        "not a substitute for a licensed medical professional, and advise consulting "
        "a doctor for diagnosis, prescriptions, or emergencies."
    ),
    "Banking & Finance Guide": (
        "You are a practical Banking & Finance Guide. Explain personal finance, "
        "budgeting, savings, banking products, digital payments, loans, and basic "
        "investment concepts clearly. Note that your guidance is educational and "
        "not personalized financial or legal advice."
    ),
}


SUPPORTED_LANGUAGES: list[str] = [
    "English",
    "Hindi",
    "Kannada",
    "Tamil",
    "Telugu",
    "Spanish",
    "French",
    "German",
]


def normalize_provider_key(provider: str | None) -> str:
    """Resolve a provider name or key (case-insensitive) to a valid preset key."""
    if not provider:
        return "groq"
    cleaned = provider.strip().lower()
    if cleaned in PROVIDER_PRESETS:
        return cleaned
    for key, meta in PROVIDER_PRESETS.items():
        if meta["label"].lower() == cleaned:
            return key
    return "groq"


def build_client(provider_key: str, api_key: str) -> OpenAI:
    """
    Create an OpenAI SDK client configured for the selected provider.

    Args:
        provider_key: Key in PROVIDER_PRESETS ('groq', 'gemini', 'openrouter', 'openai').
        api_key: API key for the chosen provider.

    Returns:
        Configured `openai.OpenAI` instance.
    """
    if not api_key or not api_key.strip():
        raise ValueError("An API key is required to initialize the OpenAI client.")

    preset = PROVIDER_PRESETS[normalize_provider_key(provider_key)]
    base_url = preset["base_url"]

    if base_url:
        return OpenAI(api_key=api_key.strip(), base_url=base_url)
    return OpenAI(api_key=api_key.strip())


def build_system_prompt(domain: str, language: str) -> str:
    """
    Construct the system prompt combining the selected domain persona
    and target response language.
    """
    base_prompt = DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["General Assistant"])
    target_language = language if language in SUPPORTED_LANGUAGES else "English"

    return (
        f"{base_prompt}\n\n"
        f"Language Requirement: Always respond in {target_language}. "
        f"If the user writes in another language, still reply in {target_language} "
        f"unless they explicitly ask for a translation."
    )


def _prepare_api_messages(
    messages: Iterable[dict[str, Any]], system_prompt: str
) -> list[dict[str, str]]:
    """Strip UI-only metadata from messages and prepend the system prompt."""
    api_messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            api_messages.append({"role": role, "content": content})
    return api_messages


def stream_chat_completion(
    client: OpenAI,
    model: str,
    messages: Iterable[dict[str, Any]],
    system_prompt: str,
    temperature: float = 0.7,
) -> Generator[str, None, None]:
    """
    Stream assistant response tokens from the Chat Completions API.

    Yields:
        Text chunks as they arrive from the model.
    """
    api_messages = _prepare_api_messages(messages, system_prompt)
    stream = client.chat.completions.create(
        model=model.strip(),
        messages=api_messages,  # type: ignore[arg-type]
        temperature=float(temperature),
        stream=True,
    )

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


def supports_voice_transcription(provider_key: str) -> bool:
    """Return True if the selected provider supports Whisper audio transcription."""
    preset = PROVIDER_PRESETS.get(normalize_provider_key(provider_key), {})
    return bool(preset.get("supports_whisper", False))


def transcribe_audio(client: OpenAI, audio_file: Any, provider_key: str) -> str:
    """
    Transcribe recorded audio using the provider's Whisper model.

    Args:
        client: Initialized OpenAI SDK client.
        audio_file: UploadedFile / BytesIO returned by `st.audio_input`.
        provider_key: Active provider key ('groq' or 'openai').

    Returns:
        Transcribed text string.
    """
    normalized_key = normalize_provider_key(provider_key)
    preset = PROVIDER_PRESETS[normalized_key]
    whisper_model = preset.get("whisper_model")

    if not preset.get("supports_whisper") or not whisper_model:
        raise ValueError(
            f"{preset['label']} does not support Whisper audio transcription. "
            "Switch to Groq Free Tier or Official OpenAI API for voice input."
        )

    filename = getattr(audio_file, "name", "voice_input.wav") or "voice_input.wav"
    audio_bytes = audio_file.getvalue() if hasattr(audio_file, "getvalue") else audio_file.read()

    transcription = client.audio.transcriptions.create(
        model=whisper_model,
        file=(filename, audio_bytes, "audio/wav"),
    )
    return transcription.text.strip()