# -*- coding: utf-8 -*-
"""Gateway HTTP client for sleep / posture / chat context."""
from __future__ import annotations

from typing import Optional

from config_env import (
    GATEWAY_CHAT_CONTEXT_URL,
    GATEWAY_CONTEXT_ENABLED,
    GATEWAY_LATEST_URL,
    GATEWAY_POSTURE_URL,
    GATEWAY_SLEEP_CTX_URL,
    GATEWAY_TIMEOUT_S,
    HTTP_BACKEND_OK,
    requests,
)

def fetch_gateway_sleep_context() -> Optional[dict]:
    if not GATEWAY_CONTEXT_ENABLED:
        return None
    if not HTTP_BACKEND_OK:
        return None
    try:
        r = requests.get(GATEWAY_SLEEP_CTX_URL, timeout=GATEWAY_TIMEOUT_S)
        r.raise_for_status()
        obj = r.json()
        if isinstance(obj, dict):
            return obj
    except Exception as e:  # noqa: BLE001
        print(f"[GATEWAY上下文获取失败] {e}")
    return None


def fetch_gateway_chat_context() -> Optional[dict]:
    if not GATEWAY_CONTEXT_ENABLED:
        return None
    if not HTTP_BACKEND_OK:
        return None
    try:
        r = requests.get(GATEWAY_CHAT_CONTEXT_URL, timeout=GATEWAY_TIMEOUT_S)
        r.raise_for_status()
        obj = r.json()
        if isinstance(obj, dict):
            return obj
    except Exception as e:  # noqa: BLE001
        print(f"[GATEWAY统一上下文获取失败] {e}")
    return None


def fetch_gateway_latest() -> Optional[dict]:
    if not GATEWAY_CONTEXT_ENABLED:
        return None
    if not HTTP_BACKEND_OK:
        return None
    try:
        r = requests.get(GATEWAY_LATEST_URL, timeout=GATEWAY_TIMEOUT_S)
        r.raise_for_status()
        obj = r.json()
        if isinstance(obj, dict):
            return obj
    except Exception as e:  # noqa: BLE001
        print(f"[GATEWAY最新数据获取失败] {e}")
    return None


def get_heart_rate_from_gateway() -> Optional[float]:
    obj = fetch_gateway_latest()
    if not obj:
        return None
    try:
        bpm = float(obj.get("radar", {}).get("heart_bpm", 0) or 0)
        return bpm if bpm > 0 else None
    except Exception:
        return None


def get_leave_bed_from_gateway() -> Optional[str]:
    obj = fetch_gateway_latest()
    if not obj:
        return None
    radar = obj.get("radar", {}) or {}
    if not radar:
        return None
    try:
        turning = int(radar.get("turning", 0) or 0)
        motion = float(radar.get("motion", 0) or 0)
    except Exception:
        return None
    if turning > 0 or motion >= 0.75:
        return f"检测到近期明显体动或翻身事件，体动强度约{motion:.2f}。"
    return "当前未检测到明显离床或大幅体动事件。"


def get_snore_from_gateway() -> Optional[str]:
    obj = fetch_gateway_latest()
    if not obj:
        return None
    audio = obj.get("audio", {}) or {}
    if not audio:
        return None
    try:
        snore_level = int(audio.get("snore_level", 0) or 0)
        snore_count = int(audio.get("snore_count_1min", 0) or 0)
    except Exception:
        return None
    return f"鼾声等级{snore_level}，最近1分钟约{snore_count}次。"


def get_posture_from_gateway() -> Optional[str]:
    if not GATEWAY_CONTEXT_ENABLED:
        return None
    if not HTTP_BACKEND_OK:
        return None
    try:
        r = requests.get(GATEWAY_POSTURE_URL, timeout=GATEWAY_TIMEOUT_S)
        r.raise_for_status()
        obj = r.json()
        if not isinstance(obj, dict):
            return None
        class_name = str(obj.get("class_name", "") or "")
        if class_name and class_name != "未知":
            confidence = float(obj.get("confidence", 0.0) or 0.0)
            return f"当前姿势为{class_name}，置信度约{confidence * 100:.0f}%。"
    except Exception as e:  # noqa: BLE001
        print(f"[GATEWAY睡姿数据获取失败] {e}")
    return None


def build_sleep_summary_from_context(ctx: dict) -> Optional[str]:
    if not isinstance(ctx, dict):
        return None

    sleep_h = float(ctx.get("sleep_h", 0.0) or 0.0)
    score = float(ctx.get("sleep_score", 0.0) or 0.0)
    data_state = str(ctx.get("data_state", "") or "")
    rest_state = str(ctx.get("rest_state", "") or "")
    grade = str(ctx.get("sleep_grade", "数据不足，暂不评分") or "数据不足，暂不评分")
    snore_level = int(ctx.get("snore_level", 0) or 0)
    heart_bpm = float(ctx.get("heart_bpm", 0.0) or 0.0)
    brief = str(ctx.get("brief", "") or "").strip()

    if data_state == "empty" or (sleep_h <= 0.0 and score <= 0.0 and not brief):
        return None

    if data_state == "live":
        heart_part = f"，当前心率约{heart_bpm:.0f}次每分钟" if heart_bpm > 0 else ""
        return f"{brief}{heart_part}。这些只是家用监测参考，不作为医学诊断。"

    return (
        f"休息报告更新：累计睡眠约{sleep_h:.2f}小时，"
        f"综合参考分{score:.1f}分，等级{grade}。"
        f"鼾声等级{snore_level}{'，当前心率约%.0f次每分钟' % heart_bpm if heart_bpm > 0 else ''}。"
    )

