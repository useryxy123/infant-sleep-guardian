# -*- coding: utf-8 -*-
"""Wake/sleep session gate and optional demo helpers."""
from __future__ import annotations

import time
from typing import Optional, Tuple

from config_env import (
    VOICE_ASR_FALLBACK_ENABLED,
    VOICE_ASR_FALLBACK_PHRASES,
    VOICE_DEMO_CLOSE_REPLY,
    VOICE_DEMO_FAST_REPLIES,
    VOICE_DEMO_OPEN_REPLY,
    VOICE_DEMO_POSTURE_REPLY,
    VOICE_DEMO_SLEEP_REPLY,
    VOICE_DEMO_SNORE_REPLY,
    VOICE_DEMO_VISUAL_REPLY,
    VOICE_DEMO_WAKE_REPLY,
    VOICE_SLEEP_WORDS,
    VOICE_WAKE_ENABLED,
    VOICE_WAKE_WINDOW_S,
    VOICE_WAKE_WORDS,
)
from tts import speak

try:
    from reply_templates import SLEEP_REPLY, WAKE_REPLY
except Exception:  # noqa: BLE001
    WAKE_REPLY = "我在。"
    SLEEP_REPLY = "好的，我先退下。"

_ASR_FALLBACK_INDEX = 0
_WAKE_UNTIL = 0.0


def _compact(text: str) -> str:
    return "".join(str(text or "").split())


def is_wake_phrase(text: str) -> bool:
    compact = _compact(text)
    if not compact:
        return False
    if any(w and w in compact for w in VOICE_WAKE_WORDS):
        return True
    # Common ASR near-misses for 小智
    aliases = ("小致", "小治", "小至", "小志", "小知", "小质", "小只", "晓智", "晓志", "晓致", "晓知")
    return any(alias in compact for alias in aliases)


def is_sleep_phrase(text: str) -> bool:
    compact = _compact(text)
    return any(w and w in compact for w in VOICE_SLEEP_WORDS)


def strip_wake_phrase(text: str) -> str:
    raw = str(text or "").strip()
    compact = _compact(raw)
    for word in sorted(VOICE_WAKE_WORDS, key=len, reverse=True):
        if word and compact.startswith(word):
            # Best-effort strip from original spacing-less match.
            idx = raw.find(word[0])
            # Prefer removing the first occurrence of the wake token chars.
            for i in range(len(raw)):
                if _compact(raw[i:]).startswith(word):
                    return raw[i + len(word) :].lstrip("，,。.!！?？ ")
            if idx >= 0:
                return raw[idx + len(word) :].lstrip("，,。.!！?？ ")
    return raw


def demo_asr_next() -> str:
    """Deterministic ASR phrase sequence for booth demos (mic/VAD still run)."""
    global _ASR_FALLBACK_INDEX
    phrases = VOICE_ASR_FALLBACK_PHRASES or ("小智", "昨晚我睡得怎么样")
    idx = _ASR_FALLBACK_INDEX % len(phrases)
    _ASR_FALLBACK_INDEX += 1
    text = phrases[idx]
    print(f"[ASR-DEMO] 第{_ASR_FALLBACK_INDEX}段语音按演示脚本识别为：{text}")
    return text


def handle_demo_direct_command(text: str) -> bool:
    """Optional canned replies for stable filming. Returns True if handled."""
    if not VOICE_DEMO_FAST_REPLIES:
        return False
    compact = _compact(text)
    if not compact:
        return False

    def has_any(words) -> bool:
        return any(w in compact for w in words)

    def say_demo(kind: str, reply: str) -> bool:
        print(f"[DEMO] direct={kind}; text={text!r}")
        speak(reply)
        return True

    # Sleep summary before generic "状态" matches.
    if has_any(("昨晚", "睡眠", "睡得", "休息情况", "睡得怎么样", "睡眠状态")):
        return say_demo("sleep", VOICE_DEMO_SLEEP_REPLY)
    if has_any(("睁开眼睛", "睁眼", "睁开眼", "征眼", "睁一下")):
        return say_demo("open_eye", VOICE_DEMO_OPEN_REPLY)
    if has_any(("闭上眼睛", "闭眼", "闭上眼", "闭一下")):
        return say_demo("close_eye", VOICE_DEMO_CLOSE_REPLY)
    if has_any(("看一下", "看看我", "现在的状态", "视觉", "手机")):
        return say_demo("visual_status", VOICE_DEMO_VISUAL_REPLY)
    if has_any(("睡姿", "侧卧", "仰卧", "俯卧", "体位")):
        return say_demo("posture", VOICE_DEMO_POSTURE_REPLY)
    if has_any(("鼾声", "打呼", "打呼噜")):
        return say_demo("snore", VOICE_DEMO_SNORE_REPLY)
    if is_wake_phrase(text) and len(compact) <= 8:
        return say_demo("wake", VOICE_DEMO_WAKE_REPLY)
    return False


def gate_user_text(text: str) -> Tuple[Optional[str], str]:
    """Apply wake/sleep gate.

    Returns (text_or_None, status) where status is one of:
    pass | ignore | sleep | wake_only | wake_with_cmd
    """
    global _WAKE_UNTIL
    now = time.time()

    if not VOICE_WAKE_ENABLED:
        return text, "pass"

    if is_sleep_phrase(text):
        _WAKE_UNTIL = 0.0
        print("[WAKE] 会话结束（休眠词）")
        speak(SLEEP_REPLY)
        return None, "sleep"

    if is_wake_phrase(text):
        _WAKE_UNTIL = now + VOICE_WAKE_WINDOW_S
        rest = strip_wake_phrase(text).strip()
        if rest:
            print(f"[WAKE] 已唤醒，附带指令: {rest!r}")
            return rest, "wake_with_cmd"
        print(f"[WAKE] 已唤醒，窗口 {VOICE_WAKE_WINDOW_S:.0f}s")
        # Formal path uses short wake template (cache-friendly); demo can override text.
        speak(VOICE_DEMO_WAKE_REPLY if VOICE_DEMO_FAST_REPLIES else WAKE_REPLY)
        return None, "wake_only"

    if now > _WAKE_UNTIL:
        print(f"[WAKE] 忽略（未唤醒）: {text!r}")
        return None, "ignore"

    return text, "pass"


def extend_wake_window() -> None:
    global _WAKE_UNTIL
    if VOICE_WAKE_ENABLED:
        _WAKE_UNTIL = time.time() + VOICE_WAKE_WINDOW_S
