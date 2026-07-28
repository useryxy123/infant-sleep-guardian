# -*- coding: utf-8 -*-
"""Intent handlers and visual mode wiring."""
from __future__ import annotations

import os
import re
from typing import Optional

from config_env import (
    ImageEncoderConfig,
    ImgEncRunner,
    LLMConfig,
    PROJECT_ROOT,
    RKLLM_IMPORT_ERROR,
    RKLLM_MODEL_PATH,
    RKLLM_PROJECT_DIR,
    RKLLM_SO_PATH,
    RKLLMClient,
    SamplingConfig,
    VISUAL_IMPORT_ERROR,
    VisualModeConfig,
    VisualModeController,
)
from gateway_client import (
    build_sleep_summary_from_context,
    fetch_gateway_sleep_context,
    get_heart_rate_from_gateway,
    get_leave_bed_from_gateway,
    get_posture_from_gateway,
    get_snore_from_gateway,
)
from reply_templates import (
    FALLBACK_HEART,
    FALLBACK_LEAVE,
    FALLBACK_POSTURE,
    FALLBACK_SLEEP,
    FALLBACK_SNORE,
    try_fast_intent_template,
)
from rkllm_chat import chat_lm_speak
from tts import speak
from weather import get_weather_sentence

WEATHER_PAT = re.compile(r"(天气|氣象|下雨|雨|温度|冷不冷|热不热|幾度|几度)")

VISUAL_CONTROLLER = None


def start_visual_mode_controller() -> None:
    global VISUAL_CONTROLLER
    if VisualModeController is None:
        if os.getenv("VISUAL_MODE_ENABLED", "1") not in ("0", "false", "False"):
            print(f"[视觉] 模块导入失败: {VISUAL_IMPORT_ERROR}")
        return
    if RKLLMClient is None or LLMConfig is None or SamplingConfig is None:
        print(f"[视觉] RKLLM 导入失败，视觉不可用: {RKLLM_IMPORT_ERROR}")
        return
    if ImageEncoderConfig is None or ImgEncRunner is None:
        print(f"[视觉] 图像编码封装导入失败，视觉不可用: {RKLLM_IMPORT_ERROR}")
        return

    cfg = VisualModeConfig.from_env(
        project_root=PROJECT_ROOT,
        rkllm_project_dir=RKLLM_PROJECT_DIR,
        so_path=RKLLM_SO_PATH,
        model_path=RKLLM_MODEL_PATH,
    )
    VISUAL_CONTROLLER = VisualModeController(
        config=cfg,
        speak=speak,
        client_cls=RKLLMClient,
        llm_config_cls=LLMConfig,
        sampling_config_cls=SamplingConfig,
        image_encoder_config_cls=ImageEncoderConfig,
        imgenc_runner_cls=ImgEncRunner,
    )
    if not cfg.enabled:
        print("[视觉] 已关闭。")
        return

    missing = VISUAL_CONTROLLER.missing_requirements()
    if missing:
        print("[视觉] 已启用，但运行资源未齐全：")
        for item in missing:
            print("  -", item)
        print("[视觉] 可先用 VISUAL_TEST_IMAGE/VISUAL_FALLBACK_IMAGE 和板端模型路径完成配置。")
    else:
        source = cfg.test_image_path or (f"usb-camera:{cfg.camera_index}" if cfg.source == "usb" else cfg.fallback_image_path)
        print(f"[视觉] 已就绪，模式={cfg.source}，默认图像源: {source}")


def stop_visual_mode_controller() -> None:
    if VISUAL_CONTROLLER is None:
        return
    VISUAL_CONTROLLER.shutdown()


def handle_visual_command(text: str) -> Optional[str]:
    if VISUAL_CONTROLLER is None:
        return None
    result = VISUAL_CONTROLLER.handle_text(text)
    if not result.handled:
        return None
    if result.reply:
        speak(result.reply)
    return result.reply or ""


def handle_intent(intent: str, text: str):
    visual_reply = handle_visual_command(text)
    if visual_reply is not None:
        return visual_reply

    # Optional: skip sensors and use fixed demo-quality templates for known intents.
    fast = try_fast_intent_template(intent, text)
    if fast:
        print(f"[TEMPLATE] fast intent={intent}")
        speak(fast)
        return fast

    already_spoken = False
    if intent == "HEART_RATE":
        bpm = get_heart_rate_from_gateway()
        if bpm is None:
            reply = FALLBACK_HEART
        else:
            reply = f"当前心率 {bpm:.0f} 次每分钟。刚活动后略快属正常；若静息仍持续偏快，请记录时间段观察。"
    elif intent == "SLEEP_SUMMARY":
        ctx = fetch_gateway_sleep_context()
        sleep_reply = build_sleep_summary_from_context(ctx) if ctx else None
        reply = sleep_reply or FALLBACK_SLEEP
    elif intent == "LEAVE_BED":
        reply = get_leave_bed_from_gateway() or FALLBACK_LEAVE
    elif intent == "POSTURE":
        reply = get_posture_from_gateway() or FALLBACK_POSTURE
    elif intent == "SNORE":
        reply = get_snore_from_gateway() or FALLBACK_SNORE
    else:
        # 联网天气：记忆城市优先，问句里若带城市会尝试解析&记住
        if WEATHER_PAT.search(text):
            m = re.search(
                r"(北京|上海|广州|深圳|杭州|成都|重庆|南京|武汉|西安|天津|苏州|长沙|合肥|郑州|青岛|大连|厦门|福州|沈阳|宁波|无锡|佛山|昆明|石家庄|济南|太原|南昌|南宁|哈尔滨|长春)",
                text,
            )
            city_hint = m.group(1) if m else None
            sent = get_weather_sentence(city_hint)
            if not sent and not city_hint:
                reply = "要查询天气，请告诉我你所在的城市，例如“北京天气”。"
            elif not sent and city_hint:
                reply = f"我试着查询{city_hint}的天气失败了，请换个城市或稍后再试。"
            else:
                reply = sent
        else:
            # Chat: sentence-pipeline speak while generating.
            reply = chat_lm_speak(text)
            already_spoken = True
    if not already_spoken:
        speak(reply)
    return reply

