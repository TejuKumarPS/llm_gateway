"""Token counting and estimation utilities backed by tiktoken."""

from functools import lru_cache
from typing import Any

import tiktoken


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding | None:
    """Return cached `cl100k_base` encoding, or None if unavailable offline."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_text_tokens(text: str) -> int:
    """Estimate token count for a string using tiktoken (fallback: ~4 chars/token)."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate prompt token count across chat messages."""
    total = 0
    for msg in messages:
        total += 4  # per-message framing overhead
        content = msg.get("content")
        if isinstance(content, str):
            total += count_text_tokens(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += count_text_tokens(part["text"])
    return max(1, total)
