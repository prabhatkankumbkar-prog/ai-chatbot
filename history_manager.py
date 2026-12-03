"""
history_manager.py
------------------
Local JSON session persistence and transcript export utilities for the
Intelligent Chatbot application.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


DEFAULT_HISTORY_DIR = Path("chat_history")


def ensure_history_dir(history_dir: Path | str = DEFAULT_HISTORY_DIR) -> Path:
    """Ensure the chat history directory exists and return its Path."""
    path = Path(history_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sanitize_session_id(session_id: str) -> str:
    """Keep only safe filename characters to prevent path traversal."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    if not cleaned:
        raise ValueError("Invalid session_id.")
    return cleaned


def _session_path(
    session_id: str, history_dir: Path | str = DEFAULT_HISTORY_DIR
) -> Path:
    """Resolve the JSON file path for a given session ID."""
    base_dir = ensure_history_dir(history_dir)
    safe_id = _sanitize_session_id(session_id)
    return base_dir / f"{safe_id}.json"


def create_session_id() -> str:
    """Generate a unique, sortable session identifier."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid4().hex[:6]
    return f"chat_{timestamp}_{suffix}"


def generate_session_title(messages: list[dict[str, Any]], max_length: int = 42) -> str:
    """Derive a concise session title from the first user message."""
    for msg in messages:
        if msg.get("role") == "user":
            text = " ".join(str(msg.get("content", "")).split())
            if text:
                if len(text) <= max_length:
                    return text
                return f"{text[: max_length - 3].rstrip()}..."
    return "New Chat"


def save_session(
    session_id: str,
    messages: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    history_dir: Path | str = DEFAULT_HISTORY_DIR,
) -> Path:
    """
    Save or update a chat session as a JSON file in `chat_history/`.
    Preserves the original `created_at` timestamp if the session already exists.
    """
    file_path = _session_path(session_id, history_dir)
    now_iso = datetime.now().isoformat(timespec="seconds")

    created_at = now_iso
    if file_path.exists():
        try:
            existing = json.loads(file_path.read_text(encoding="utf-8"))
            created_at = existing.get("created_at", now_iso)
        except (OSError, json.JSONDecodeError):
            pass

    payload = {
        "session_id": _sanitize_session_id(session_id),
        "title": generate_session_title(messages),
        "created_at": created_at,
        "updated_at": now_iso,
        "metadata": metadata or {},
        "messages": messages,
    }

    file_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return file_path


def load_session(
    session_id: str, history_dir: Path | str = DEFAULT_HISTORY_DIR
) -> dict[str, Any] | None:
    """Load a saved chat session from disk. Returns None if missing or corrupt."""
    file_path = _session_path(session_id, history_dir)
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_sessions(
    history_dir: Path | str = DEFAULT_HISTORY_DIR,
) -> list[dict[str, Any]]:
    """
    List all saved chat sessions sorted from newest to oldest `updated_at`.
    """
    base_dir = ensure_history_dir(history_dir)
    sessions: list[dict[str, Any]] = []

    for json_file in base_dir.glob("*.json"):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            sessions.append(
                {
                    "session_id": data.get("session_id", json_file.stem),
                    "title": data.get("title", "Untitled Chat"),
                    "created_at": data.get("created_at", ""),
                    "updated_at": data.get("updated_at", ""),
                    "message_count": len(data.get("messages", [])),
                }
            )
        except (OSError, json.JSONDecodeError):
            continue

    sessions.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return sessions


def delete_session(
    session_id: str, history_dir: Path | str = DEFAULT_HISTORY_DIR
) -> bool:
    """Delete a saved chat session JSON file. Returns True if deleted."""
    file_path = _session_path(session_id, history_dir)
    if file_path.exists():
        file_path.unlink()
        return True
    return False


def format_transcript_txt(
    messages: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    title: str = "Chat Transcript",
) -> str:
    """Format the conversation into a clean plain-text (.txt) transcript."""
    meta = metadata or {}
    exported_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "=" * 60,
        f"Title      : {title}",
        f"Exported   : {exported_at}",
        f"Provider   : {meta.get('provider', 'N/A')}",
        f"Model      : {meta.get('model', 'N/A')}",
        f"Domain     : {meta.get('domain', 'N/A')}",
        f"Language   : {meta.get('language', 'N/A')}",
        "=" * 60,
        "",
    ]

    for msg in messages:
        role = str(msg.get("role", "unknown")).upper()
        timestamp = msg.get("timestamp", "")
        header = f"[{timestamp}] {role}" if timestamp else role
        lines.append(header)
        lines.append(str(msg.get("content", "")).strip())
        lines.append("-" * 40)

    return "\n".join(lines).strip() + "\n"


def format_transcript_json(
    session_id: str,
    messages: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    title: str = "Chat Transcript",
) -> str:
    """Format the conversation into a pretty-printed JSON transcript."""
    payload = {
        "session_id": session_id,
        "title": title,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "metadata": metadata or {},
        "messages": messages,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)