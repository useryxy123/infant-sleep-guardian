# -*- coding: utf-8 -*-
"""ASR backends: SenseVoice (sherpa-onnx) primary, faster-whisper fallback."""
from __future__ import annotations

import os
import tempfile
import wave
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from audio_io import normalize_hotwords
from config_env import (
    ASR_BACKEND,
    ASR_COMPUTE,
    ASR_MODEL_SIZE,
    ASR_NUM_THREADS,
    ASR_SENSEVOICE_LANGUAGE,
    ASR_SENSEVOICE_MODEL,
    ASR_SENSEVOICE_TOKENS,
    ASR_SENSEVOICE_USE_ITN,
    SR,
    WhisperModel,
)
from heavy_slot import heavy_section


@dataclass
class AsrEngine:
    name: str
    impl: Any

    def transcribe_pcm(self, pcm: bytes, sample_rate: int = SR) -> str:
        raise NotImplementedError


class WhisperAsrEngine(AsrEngine):
    def transcribe_pcm(self, pcm: bytes, sample_rate: int = SR) -> str:
        with heavy_section("asr"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name
            try:
                with wave.open(wav_path, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(sample_rate)
                    w.writeframes(pcm)
                segs, _ = self.impl.transcribe(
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


class SenseVoiceAsrEngine(AsrEngine):
    def __init__(self, name: str, recognizer: Any, stream_factory):
        super().__init__(name=name, impl=recognizer)
        self._stream_factory = stream_factory

    def transcribe_pcm(self, pcm: bytes, sample_rate: int = SR) -> str:
        with heavy_section("asr"):
            if not pcm:
                return ""
            # Resample to 16 kHz if capture rate differs (USB often 48k).
            audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            if sample_rate != 16000 and audio.size:
                duration = audio.size / float(sample_rate)
                target = max(1, int(duration * 16000))
                x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=target, endpoint=False)
                audio = np.interp(x_new, x_old, audio).astype(np.float32)
                sample_rate = 16000
            stream = self._stream_factory()
            # Offline streams take the full waveform; tail pad helps end-pointing.
            tail = np.zeros(int(0.3 * sample_rate), dtype=np.float32)
            stream.accept_waveform(sample_rate, np.concatenate([audio, tail]))
            # OfflineStream has no input_finished(); decode immediately.
            self.impl.decode_stream(stream)
            text = (stream.result.text or "").strip()
            # SenseVoice may prefix tags like <|zh|> / emotion; strip common leftovers.
            for tag in (
                "<|zh|>",
                "<|en|>",
                "<|yue|>",
                "<|ja|>",
                "<|ko|>",
                "<|NEUTRAL|>",
                "<|HAPPY|>",
                "<|SAD|>",
                "<|ANGRY|>",
                "<|Speech|>",
                "<|withitn|>",
                "<|woitn|>",
            ):
                text = text.replace(tag, "")
            return normalize_hotwords(text.strip())


def _load_sensevoice() -> SenseVoiceAsrEngine:
    import sherpa_onnx

    model = ASR_SENSEVOICE_MODEL
    tokens = ASR_SENSEVOICE_TOKENS
    if not model or not os.path.isfile(model):
        raise FileNotFoundError(f"SenseVoice model not found: {model}")
    if not tokens or not os.path.isfile(tokens):
        raise FileNotFoundError(f"SenseVoice tokens not found: {tokens}")

    # High-level factory (sherpa-onnx >=1.10)
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=model,
        tokens=tokens,
        num_threads=max(1, int(ASR_NUM_THREADS)),
        language=ASR_SENSEVOICE_LANGUAGE or "zh",
        use_itn=bool(ASR_SENSEVOICE_USE_ITN),
        debug=False,
        provider="cpu",
    )
    return SenseVoiceAsrEngine(
        name="sensevoice",
        recognizer=recognizer,
        stream_factory=recognizer.create_stream,
    )


def _load_whisper() -> WhisperAsrEngine:
    if WhisperModel is None:
        raise RuntimeError("faster-whisper not available")
    model = WhisperModel(ASR_MODEL_SIZE, compute_type=ASR_COMPUTE)
    return WhisperAsrEngine(name="whisper", impl=model)


def load_asr_engine(backend: Optional[str] = None) -> AsrEngine:
    """Load ASR engine. Prefer SenseVoice; optional whisper fallback."""
    choice = (backend or ASR_BACKEND or "auto").strip().lower()
    errors = []

    order = []
    if choice in ("auto", ""):
        order = ["sensevoice", "whisper"]
    elif choice in ("sensevoice", "sherpa", "sherpa-onnx"):
        order = ["sensevoice"]
    elif choice in ("whisper", "faster-whisper"):
        order = ["whisper"]
    else:
        order = [choice]

    for name in order:
        try:
            if name == "sensevoice":
                eng = _load_sensevoice()
                print(f"[ASR] backend=sensevoice model={ASR_SENSEVOICE_MODEL}")
                return eng
            if name == "whisper":
                eng = _load_whisper()
                print(f"[ASR] backend=whisper size={ASR_MODEL_SIZE} compute={ASR_COMPUTE}")
                return eng
            raise ValueError(f"unknown ASR backend: {name}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")
            print(f"[ASR] failed to load {name}: {exc}")

    raise RuntimeError("no ASR backend available: " + " | ".join(errors))
