# -*- coding: utf-8 -*-
"""Audio capture, ASR, and preference helpers."""
from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import time
import wave

import numpy as np

from config_env import (
    AUDIO_BACKEND_ERROR,
    AUDIO_BACKEND_OK,
    CH,
    FRAME_MS,
    PREF_FILE,
    SR,
    VAD_BACKEND_ERROR,
    VAD_BACKEND_OK,
    VOICE_ENERGY_START_MS,
    VOICE_ENERGY_TAIL_MS,
    VOICE_ENERGY_THRESHOLD,
    VOICE_INPUT_DEVICE,
    VOICE_OUTPUT_DEVICE,
    VOICE_VAD_MODE,
    sd,
    sf,
    webrtcvad,
)

_WEBRTC_RATES = (8000, 16000, 32000, 48000)

def _parse_audio_device(value: str):
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def _configure_audio_devices() -> None:
    if not AUDIO_BACKEND_OK:
        return
    input_device = _parse_audio_device(VOICE_INPUT_DEVICE)
    output_device = _parse_audio_device(VOICE_OUTPUT_DEVICE)
    if input_device is None and output_device is None:
        return
    current_in, current_out = sd.default.device
    sd.default.device = (
        input_device if input_device is not None else current_in,
        output_device if output_device is not None else current_out,
    )


def beep():
    if not AUDIO_BACKEND_OK:
        return
    _configure_audio_devices()
    tone = np.sin(2 * np.pi * np.arange(int(0.12 * SR)) * 880 / SR).astype(np.float32)
    try:
        sd.play(tone, SR)
        sd.wait()
    except Exception:
        # Some USB headsets expose stereo-only output.
        sd.play(np.column_stack([tone, tone]), SR)
        sd.wait()


def _record_once_energy(max_s=7, tail_ms=None):
    """Energy-based endpointing when webrtcvad cannot use the current sample rate."""
    if not AUDIO_BACKEND_OK:
        raise RuntimeError(f"audio backend unavailable: {AUDIO_BACKEND_ERROR}")
    _configure_audio_devices()
    tail_ms = VOICE_ENERGY_TAIL_MS if tail_ms is None else tail_ms
    block = max(1, int(SR * (FRAME_MS / 1000.0)))
    q: queue.Queue = queue.Queue()

    def cb(indata, frames, t, status):
        if status:
            print(status, file=sys.stderr)
        q.put(bytes(indata))

    pcm = b""
    voiced = False
    silent = 0
    loud_ms = 0
    with sd.InputStream(
        samplerate=SR,
        channels=CH,
        dtype="int16",
        blocksize=block,
        callback=cb,
    ):
        start = time.time()
        while time.time() - start < max_s:
            chunk = q.get()
            pcm += chunk
            # Average absolute amplitude over int16 samples.
            arr = np.frombuffer(chunk, dtype=np.int16)
            if arr.size == 0:
                continue
            level = int(np.abs(arr.astype(np.int32)).mean())
            frame_ms = max(1, int(1000 * len(arr) / SR))
            if level >= VOICE_ENERGY_THRESHOLD:
                loud_ms += frame_ms
                if loud_ms >= VOICE_ENERGY_START_MS:
                    voiced = True
                silent = 0
            else:
                loud_ms = 0
                if voiced:
                    silent += frame_ms
                    if silent >= tail_ms:
                        return pcm
    return pcm


def record_once(max_s=7, tail_ms=700):
    """VAD 端点：静音 tail_ms 后自动结束，返回 PCM16 bytes"""
    if not AUDIO_BACKEND_OK:
        raise RuntimeError(f"audio backend unavailable: {AUDIO_BACKEND_ERROR}")
    _configure_audio_devices()

    use_energy = VOICE_VAD_MODE == "energy" or SR not in _WEBRTC_RATES
    if use_energy:
        return _record_once_energy(max_s=max_s, tail_ms=tail_ms)

    if not VAD_BACKEND_OK:
        # Fall back rather than hard-fail when webrtcvad is missing.
        print(f"[VAD] webrtc unavailable ({VAD_BACKEND_ERROR}); using energy mode")
        return _record_once_energy(max_s=max_s, tail_ms=tail_ms)

    vad = webrtcvad.Vad(2)
    block = int(SR * (FRAME_MS / 1000.0))
    q = queue.Queue()

    def cb(indata, frames, t, status):
        if status:
            print(status, file=sys.stderr)
        q.put(bytes(indata))

    pcm = b""
    voiced = False
    silent = 0
    with sd.InputStream(
        samplerate=SR,
        channels=CH,
        dtype="int16",
        blocksize=block,
        callback=cb,
    ):
        start = time.time()
        while time.time() - start < max_s:
            chunk = q.get()
            pcm += chunk
            step = int(SR * 0.01) * 2  # 10ms * 2 bytes
            for i in range(0, len(chunk), step):
                fr = chunk[i : i + step]
                if len(fr) < step:
                    break
                if vad.is_speech(fr, SR):
                    voiced = True
                    silent = 0
                else:
                    silent += 10
                if voiced and silent >= tail_ms:
                    return pcm
    return pcm

# —— 偏好存取（城市等） ——
def _load_prefs():
    try:
        if os.path.isfile(PREF_FILE):
            with open(PREF_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def _save_prefs(d):
    try:
        with open(PREF_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

# —— 热词归一（繁体/口误） ——
def normalize_hotwords(text: str) -> str:
    rep = {
        "心律": "心率",
        "下床": "离床",
        "落床": "离床",
        "打呼噜": "打呼",
        "打呼嚕": "打呼",
        "打鼾": "打呼",        # 统一关键词
        "昨夜": "昨晚",
        "托夫": "TOF",
        "红外阵列": "红外",
        "檢測": "检测", "睡覺": "睡觉", "體位": "体位", "訊號": "信号",
        "離床": "离床", "鼾聲": "鼾声", "哼聲": "鼾声", "哼声": "鼾声",
        "韓盛": "鼾声", "韓生": "鼾声",
        "心跳率": "心率",
    }
    for k, v in rep.items():
        text = text.replace(k, v)
    return text

def asr_from_pcm(pcm: bytes, asr):
    """PCM16 → ASR text.

    ``asr`` may be:
      - AsrEngine (SenseVoice / Whisper wrapper with transcribe_pcm)
      - raw faster-whisper WhisperModel (legacy)
    """
    if asr is None:
        return ""
    # New backends
    if hasattr(asr, "transcribe_pcm"):
        return asr.transcribe_pcm(pcm, sample_rate=SR)

    # Legacy faster-whisper model object
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = f.name
    try:
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm)
        segs, _ = asr.transcribe(
            wav_path,
            language="zh",
            beam_size=5,
            temperature=[0.0, 0.2, 0.4],
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            condition_on_previous_text=False,
            word_timestamps=False,
            initial_prompt=(
                "心率、心跳、脉搏、睡眠、昨晚、休息、离床、落床、下床、"
                "睡姿、体位、仰卧、侧卧、俯卧、鼾声、打呼。"
            ),
        )
        text = "".join(s.text for s in segs).strip()
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass
    return normalize_hotwords(text)

