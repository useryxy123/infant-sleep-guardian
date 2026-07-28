# -*- coding: utf-8 -*-
"""Formal-path short templates (always available; cache-friendly)."""
from __future__ import annotations

import os
import re
from typing import Optional

# Master switch: formal templates for known intents / acks (default ON).
VOICE_TEMPLATE_REPLIES = os.getenv("VOICE_TEMPLATE_REPLIES", "1") not in ("0", "false", "False")

WAKE_REPLY = os.getenv("VOICE_TEMPLATE_WAKE", "我在。").strip() or "我在。"
SLEEP_REPLY = os.getenv("VOICE_TEMPLATE_SLEEP", "好的，我先退下。").strip() or "好的，我先退下。"
LOOK_ACK = os.getenv("VOICE_TEMPLATE_LOOK_ACK", "我看一下。").strip() or "我看一下。"
OPEN_ACK = os.getenv("VOICE_TEMPLATE_OPEN_ACK", "我可以看见你了。").strip() or "我可以看见你了。"
CLOSE_ACK = os.getenv("VOICE_TEMPLATE_CLOSE_ACK", "我先闭上眼睛。").strip() or "我先闭上眼睛。"

# Used when sensors/gateway have no data (stable spoken fallbacks).
FALLBACK_SLEEP = os.getenv(
    "VOICE_TEMPLATE_FALLBACK_SLEEP",
    "暂时没有足够的睡眠数据，等采集稳定后我再帮你总结。",
).strip()
FALLBACK_POSTURE = os.getenv(
    "VOICE_TEMPLATE_FALLBACK_POSTURE",
    "暂时获取不到睡姿结果，请稍后再试。",
).strip()
FALLBACK_SNORE = os.getenv(
    "VOICE_TEMPLATE_FALLBACK_SNORE",
    "暂时获取不到鼾声数据，请稍后再试。",
).strip()
FALLBACK_HEART = os.getenv(
    "VOICE_TEMPLATE_FALLBACK_HEART",
    "暂时获取不到实时心率，请稍后再试。",
).strip()
FALLBACK_LEAVE = os.getenv(
    "VOICE_TEMPLATE_FALLBACK_LEAVE",
    "暂时获取不到离床数据，请稍后再试。",
).strip()


def template_enabled() -> bool:
    return VOICE_TEMPLATE_REPLIES


def try_fast_intent_template(intent: str, text: str) -> Optional[str]:
    """Optional short-circuit templates when VOICE_TEMPLATE_FAST_INTENTS=1.

    Default off: prefer live gateway numbers when present; handlers use
    FALLBACK_* only when data is missing.
    """
    if os.getenv("VOICE_TEMPLATE_FAST_INTENTS", "0") in ("0", "false", "False"):
        return None
    if not template_enabled():
        return None
    # Import demo strings as richer canned content when fast intents on.
    from config_env import (
        VOICE_DEMO_POSTURE_REPLY,
        VOICE_DEMO_SLEEP_REPLY,
        VOICE_DEMO_SNORE_REPLY,
    )

    if intent == "SLEEP_SUMMARY":
        return VOICE_DEMO_SLEEP_REPLY
    if intent == "POSTURE":
        return VOICE_DEMO_POSTURE_REPLY
    if intent == "SNORE":
        return VOICE_DEMO_SNORE_REPLY
    return None
