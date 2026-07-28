# -*- coding: utf-8 -*-
"""On-disk wav cache for fixed / high-frequency spoken phrases."""
from __future__ import annotations

import hashlib
import os
import re
from typing import Iterable, Optional

from config_env import PROJECT_PARENT_DIR, PROJECT_ROOT, VOICE_DIR

# Prefer board model dir, then repo-local cache.
_DEFAULT_DIRS = (
    os.getenv("VOICE_TTS_CACHE_DIR", "").strip(),
    os.path.join(PROJECT_PARENT_DIR, "model", "tts", "cache"),
    os.path.join(PROJECT_ROOT, "voice", "tts_cache"),
    os.path.join(VOICE_DIR, "tts_cache"),
)


def cache_dir() -> str:
    for path in _DEFAULT_DIRS:
        if not path:
            continue
        # Prefer existing; otherwise first writable candidate under model/ or voice/
        if os.path.isdir(path):
            return os.path.abspath(path)
    # Create under Desktop/model when parent exists (board), else voice/tts_cache
    model_parent = os.path.join(PROJECT_PARENT_DIR, "model", "tts")
    if os.path.isdir(os.path.join(PROJECT_PARENT_DIR, "model")):
        path = os.path.join(model_parent, "cache")
    else:
        path = os.path.join(VOICE_DIR, "tts_cache")
    os.makedirs(path, exist_ok=True)
    return os.path.abspath(path)


def _normalize_key(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"\s+", "", t)
    return t


def cache_key(text: str) -> str:
    norm = _normalize_key(text)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def cache_path_for(text: str) -> str:
    return os.path.join(cache_dir(), f"{cache_key(text)}.wav")


def lookup_wav(text: str) -> Optional[str]:
    if not text or not str(text).strip():
        return None
    path = cache_path_for(text)
    if os.path.isfile(path) and os.path.getsize(path) > 44:
        return path
    # Also try a human-readable slug file if present (optional)
    return None


def list_default_phrases() -> list[str]:
    """Fixed phrases used on the formal voice path (and demos)."""
    from config_env import (
        VOICE_DEMO_CLOSE_REPLY,
        VOICE_DEMO_OPEN_REPLY,
        VOICE_DEMO_POSTURE_REPLY,
        VOICE_DEMO_SLEEP_REPLY,
        VOICE_DEMO_SNORE_REPLY,
        VOICE_DEMO_VISUAL_REPLY,
        VOICE_DEMO_WAKE_REPLY,
    )
    from reply_templates import (
        CLOSE_ACK,
        FALLBACK_HEART,
        FALLBACK_LEAVE,
        FALLBACK_POSTURE,
        FALLBACK_SLEEP,
        FALLBACK_SNORE,
        LOOK_ACK,
        OPEN_ACK,
        SLEEP_REPLY,
        WAKE_REPLY,
    )

    phrases = [
        WAKE_REPLY,
        SLEEP_REPLY,
        LOOK_ACK,
        OPEN_ACK,
        CLOSE_ACK,
        "在。",
        "我在的，有什么需要我帮忙的吗？",
        "我在的，请再说一次你的需求。",
        "没听清，再来一次～",
        FALLBACK_HEART,
        FALLBACK_SLEEP,
        FALLBACK_LEAVE,
        FALLBACK_POSTURE,
        FALLBACK_SNORE,
        VOICE_DEMO_WAKE_REPLY,
        VOICE_DEMO_SLEEP_REPLY,
        VOICE_DEMO_POSTURE_REPLY,
        VOICE_DEMO_SNORE_REPLY,
        VOICE_DEMO_VISUAL_REPLY,
        VOICE_DEMO_OPEN_REPLY,
        VOICE_DEMO_CLOSE_REPLY,
    ]
    # de-dupe preserve order
    seen = set()
    out = []
    for p in phrases:
        p = (p or "").strip()
        if not p or p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def ensure_dir() -> str:
    d = cache_dir()
    os.makedirs(d, exist_ok=True)
    return d
