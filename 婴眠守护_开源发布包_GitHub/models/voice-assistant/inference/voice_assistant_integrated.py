# -*- coding: utf-8 -*-
"""MAIN PATH — voice orchestration: input → intent or LLM → TTS.

Modules: config_env, audio_io, tts, intent, weather, gateway_client,
prompt_adapter, rkllm_chat, handlers, session_gate, asr_backend, heavy_slot.
visual_mode is SIDE.
"""
from __future__ import annotations

import os

from audio_io import asr_from_pcm, beep, record_once
from config_env import (
    ASR_BACKEND,
    ASR_BACKEND_ERROR,
    ASR_BACKEND_OK,
    AUDIO_BACKEND_ERROR,
    AUDIO_BACKEND_OK,
    RKLLM_TEXT_ENABLED,
    SR,
    VAD_BACKEND_ERROR,
    VAD_BACKEND_OK,
    VOICE_ASR_FALLBACK_ENABLED,
    VOICE_ASR_FALLBACK_PHRASES,
    VOICE_DEMO_FAST_REPLIES,
    VOICE_INPUT_MODE,
    VOICE_TTS_BACKEND,
    VOICE_VAD_MODE,
    VOICE_WAKE_ENABLED,
)
from handlers import handle_intent, start_visual_mode_controller, stop_visual_mode_controller
from intent import parse_intent
from rkllm_chat import LocalRKLLMChat
from session_gate import (
    demo_asr_next,
    extend_wake_window,
    gate_user_text,
    handle_demo_direct_command,
)

# Re-exports for callers/tests that import from this module
from audio_io import *  # noqa: F401,F403
from config_env import *  # noqa: F401,F403
from gateway_client import *  # noqa: F401,F403
from handlers import *  # noqa: F401,F403
from intent import *  # noqa: F401,F403
from prompt_adapter import *  # noqa: F401,F403
from rkllm_chat import *  # noqa: F401,F403
from session_gate import *  # noqa: F401,F403
from tts import *  # noqa: F401,F403
from weather import *  # noqa: F401,F403


if __name__ == "__main__":
    # VOICE_INPUT_MODE may be reassigned for invalid values (legacy behavior).
    import config_env as _cfg

    if _cfg.VOICE_INPUT_MODE not in ("mic", "text"):
        print(f"[WARN] VOICE_INPUT_MODE={_cfg.VOICE_INPUT_MODE} 无效，已回退为 mic")
        _cfg.VOICE_INPUT_MODE = "mic"
        VOICE_INPUT_MODE = "mic"  # noqa: F811

    ASR = None
    if _cfg.VOICE_INPUT_MODE == "mic":
        if not AUDIO_BACKEND_OK:
            raise RuntimeError(
                "mic mode requires sounddevice/PortAudio, but audio backend is unavailable: "
                f"{AUDIO_BACKEND_ERROR}"
            )
        if VOICE_VAD_MODE != "energy" and not VAD_BACKEND_OK:
            print(
                f"[WARN] webrtcvad unavailable ({VAD_BACKEND_ERROR}); "
                "record_once will fall back to energy VAD"
            )
        if VOICE_ASR_FALLBACK_ENABLED:
            print("[ASR-DEMO] 已启用离线演示识别序列；真实麦克风/VAD仍会触发每一轮。")
            print("[ASR-DEMO] 序列：" + " / ".join(VOICE_ASR_FALLBACK_PHRASES))
        else:
            from asr_backend import load_asr_engine

            print(f"加载 ASR 模型中…… (backend={ASR_BACKEND})")
            try:
                ASR = load_asr_engine(ASR_BACKEND)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"mic mode ASR load failed: {exc}; "
                    f"import_ok={ASR_BACKEND_OK} detail={ASR_BACKEND_ERROR}"
                ) from exc

    import rkllm_chat as _rkllm

    if RKLLM_TEXT_ENABLED:
        print("加载本地大模型中……")
        print(f"[RKLLM] model={_cfg.RKLLM_MODEL_PATH}")
        _rkllm.CHAT_ENGINE = LocalRKLLMChat()
        if _rkllm.CHAT_ENGINE.start():
            print("本地大模型已常驻内存，等待输入。")
        else:
            print("本地大模型初始化失败，将使用兜底回复。")
    else:
        print("[RKLLM] 文本聊天模型已通过 RKLLM_TEXT_ENABLED=0 跳过。")

    start_visual_mode_controller()
    print(f"[TTS] backend={VOICE_TTS_BACKEND} piper_model={_cfg.PIPER_MODEL} use_piper={_cfg.USE_PIPER}")

    if _cfg.VOICE_INPUT_MODE == "mic":
        beep()
        if VOICE_WAKE_ENABLED:
            print("唤醒模式已开：先说唤醒词（如“小智”），再下达指令。")
        if VOICE_DEMO_FAST_REPLIES:
            print("[DEMO] 快速话术已开启（VOICE_DEMO_FAST_REPLIES=1）。")
        print("请说话（示例：心率检测 / 昨晚休息情况 / 离床提醒 / 睡姿识别 / 鼾声分析 / 北京天气）。")
    else:
        if not AUDIO_BACKEND_OK:
            print(f"[WARN] 音频后端不可用，将继续文本交互，TTS将尝试本地回退: {AUDIO_BACKEND_ERROR}")
        print("文本输入模式已启用：在终端直接输入文本替代 ASR，输入 exit 可退出。")

    try:
        while True:
            if _cfg.VOICE_INPUT_MODE == "text":
                text = input("\nuser(text)> ").strip()
                if text.lower() in ("exit", "quit"):
                    break
                if not text:
                    continue
                print("你说：", text)
            else:
                pcm = record_once()
                min_bytes = max(2000, int(SR * 0.05 * 2))
                if len(pcm) < min_bytes:
                    print("没听清，再来一次～")
                    continue
                print("识别中…")
                if VOICE_ASR_FALLBACK_ENABLED:
                    text = demo_asr_next()
                else:
                    text = asr_from_pcm(pcm, ASR)
                print("你说：", text or "(空)")
                if not text:
                    continue

            # Demo direct commands can bypass wake gate for stable filming.
            if VOICE_DEMO_FAST_REPLIES and handle_demo_direct_command(text):
                if _cfg.VOICE_INPUT_MODE == "mic":
                    extend_wake_window()
                continue

            gated, status = gate_user_text(text)
            if gated is None:
                continue
            text = gated

            intent = parse_intent(text)
            print("意图：", intent)
            handle_intent(intent, text)
            if _cfg.VOICE_INPUT_MODE == "mic" and VOICE_WAKE_ENABLED:
                extend_wake_window()
    finally:
        if _rkllm.CHAT_ENGINE is not None:
            _rkllm.CHAT_ENGINE.stop()
        stop_visual_mode_controller()
