# -*- coding: utf-8 -*-
"""TTS backends and speak() — Piper preferred, cache, sentence pipeline helpers."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from typing import Iterable, Optional

from audio_io import _configure_audio_devices
from config_env import (
    AUDIO_BACKEND_OK,
    PIPER_EXE,
    PIPER_MODEL,
    SR,
    USE_PIPER,
    VOICE_TTS_BACKEND,
    VOICE_TTS_EDGE_RATE,
    VOICE_TTS_EDGE_VOICE,
    VOICE_TTS_EDGE_VOLUME,
    VOICE_TTS_ENABLED,
    VOICE_TTS_PLAYBACK_DEVICE,
    VOICE_TTS_PLAYBACK_DIRECT,
    sd,
    sf,
)
from heavy_slot import heavy_section

try:
    from .stream_text import StreamThinkFilter, filter_stream_think
except ImportError:
    from stream_text import StreamThinkFilter, filter_stream_think

try:
    from tts_cache import lookup_wav
except Exception:  # noqa: BLE001
    def lookup_wav(text: str):  # type: ignore
        return None

# Sentence-pipeline: speak completed sentences while LLM still decoding.
VOICE_TTS_SENTENCE_PIPELINE = os.getenv("VOICE_TTS_SENTENCE_PIPELINE", "1") not in (
    "0",
    "false",
    "False",
)


def _play_wav(wav_path: str) -> None:
    if VOICE_TTS_PLAYBACK_DIRECT and os.name != "nt":
        aplay = shutil.which("aplay")
        if aplay:
            cmd = [aplay, "-D", VOICE_TTS_PLAYBACK_DEVICE, wav_path]
            pasuspender = shutil.which("pasuspender")
            if pasuspender:
                cmd = [pasuspender, "--"] + cmd
            subprocess.run(cmd, check=False, timeout=40)
            return
    if AUDIO_BACKEND_OK:
        _configure_audio_devices()
        data, sr = sf.read(wav_path, dtype="float32")
        try:
            sd.play(data, sr)
            sd.wait()
        except Exception:
            if getattr(data, "ndim", 1) == 1:
                import numpy as np

                data = np.column_stack([data, data])
                sd.play(data, sr)
                sd.wait()
        return
    player = shutil.which("paplay") or shutil.which("aplay")
    if player:
        subprocess.run([player, wav_path], check=False, timeout=40)
        return
    raise RuntimeError("no audio player available for TTS")


def _piper_env(piper_bin: str) -> dict:
    env = os.environ.copy()
    piper_dir = os.path.dirname(os.path.abspath(piper_bin))
    old_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([piper_dir, old_ld]) if old_ld else piper_dir
    espeak_data = os.path.join(piper_dir, "espeak-ng-data")
    if os.path.isdir(espeak_data):
        env["ESPEAK_DATA_PATH"] = espeak_data
    return env


def _resolve_piper_bin() -> str:
    piper_bin = PIPER_EXE
    if not os.path.isfile(piper_bin):
        piper_bin = shutil.which(PIPER_EXE) or shutil.which("piper") or ""
    return piper_bin


def piper_synth_to_file(text: str, out_path: str) -> bool:
    """Synthesize ``text`` to ``out_path`` with Piper (no playback)."""
    if not text or not os.path.isfile(PIPER_MODEL):
        return False
    piper_bin = _resolve_piper_bin()
    if not piper_bin:
        return False
    with heavy_section("tts"):
        try:
            proc = subprocess.run(
                [piper_bin, "--model", PIPER_MODEL, "--output_file", out_path],
                input=(text + "\n").encode("utf-8"),
                env=_piper_env(piper_bin),
                check=False,
                timeout=60,
                capture_output=True,
            )
            return proc.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) >= 44
        except Exception as exc:  # noqa: BLE001
            print(f"[TTS-piper合成失败] {exc}")
            return False


def tts_piper(text: str) -> bool:
    """Local Chinese TTS via Piper ONNX (on-demand subprocess)."""
    if not text or not os.path.isfile(PIPER_MODEL):
        return False
    piper_bin = _resolve_piper_bin()
    if not piper_bin:
        return False

    cached = lookup_wav(text)
    if cached:
        try:
            with heavy_section("tts"):
                _play_wav(cached)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[TTS-cache播放失败] {exc}")

    with heavy_section("tts"):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            out = f.name
        try:
            proc = subprocess.run(
                [piper_bin, "--model", PIPER_MODEL, "--output_file", out],
                input=(text + "\n").encode("utf-8"),
                env=_piper_env(piper_bin),
                check=False,
                timeout=60,
                capture_output=True,
            )
            if proc.returncode != 0 or not os.path.isfile(out) or os.path.getsize(out) < 44:
                err = (proc.stderr or b"").decode("utf-8", errors="ignore")[:300]
                print(f"[TTS-piper失败] rc={proc.returncode} {err}")
                return False
            _play_wav(out)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[TTS-piper失败] {exc}")
            return False
        finally:
            try:
                os.remove(out)
            except OSError:
                pass


def tts_sapi(text: str, voice_hint="zh-CN", rate=0, volume=100):
    import win32com.client as wincl

    spk = wincl.Dispatch("SAPI.SpVoice")
    try:
        token_cat = wincl.Dispatch("SAPI.SpObjectTokenCategory")
        token_cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices", False)
        for token in token_cat.EnumerateTokens():
            desc = token.GetDescription()
            low = desc.lower()
            if ("chinese" in low) or ("zh" in low) or (voice_hint.lower() in low):
                spk.Voice = token
                break
    except Exception:
        pass
    spk.Rate = rate
    spk.Volume = volume
    spk.Speak(text)


def tts_edge_online(text: str) -> bool:
    """Online Chinese TTS fallback (network + ffmpeg)."""
    if not text:
        return False
    try:
        import asyncio

        import edge_tts

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            mp3_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name

        async def _save():
            communicate = edge_tts.Communicate(
                text,
                VOICE_TTS_EDGE_VOICE,
                rate=VOICE_TTS_EDGE_RATE,
                volume=VOICE_TTS_EDGE_VOLUME,
            )
            await communicate.save(mp3_path)

        with heavy_section("tts"):
            asyncio.run(_save())
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("ffmpeg not found for edge-tts mp3 playback")
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", mp3_path, "-ar", str(SR), "-ac", "2", wav_path],
                check=True,
                timeout=20,
            )
            _play_wav(wav_path)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[TTS-edge失败] {exc}")
        return False
    finally:
        for path in (locals().get("mp3_path"), locals().get("wav_path")):
            if path:
                try:
                    os.remove(path)
                except Exception:
                    pass


def tts_linux_fallback(text: str) -> bool:
    spd_say = shutil.which("spd-say")
    if spd_say:
        try:
            with heavy_section("tts"):
                subprocess.run([spd_say, "-l", "zh", "-r", "-15", text], check=False, timeout=12)
            return True
        except Exception:
            pass
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak:
        try:
            with heavy_section("tts"):
                subprocess.run([espeak, "-v", "zh", text], check=False, timeout=12)
            return True
        except Exception:
            pass
    return False


_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")
_SENT_END = re.compile(r"[。！？!?；;]")


def split_tts_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return parts or [text]


def pop_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split streaming buffer into completed sentences + remainder."""
    if not buffer:
        return [], ""
    # Prefer punctuation-terminated pieces.
    done: list[str] = []
    rest = buffer
    while True:
        m = _SENT_END.search(rest)
        if not m:
            break
        piece = rest[: m.end()].strip()
        rest = rest[m.end() :]
        if piece:
            done.append(piece)
    # Also flush long comma-less chunks to avoid huge first blob (optional).
    if not done and len(rest) >= 48 and ("，" in rest or "," in rest):
        for sep in ("，", ","):
            if sep in rest:
                i = rest.rfind(sep)
                if i >= 12:
                    done.append(rest[: i + 1].strip())
                    rest = rest[i + 1 :]
                break
    return done, rest


def _speak_one_chunk(chunk: str) -> bool:
    backend = (VOICE_TTS_BACKEND or "auto").lower()
    ok = False
    if backend in ("piper", "auto") and (USE_PIPER or os.path.isfile(PIPER_MODEL)):
        ok = tts_piper(chunk)
    if not ok and backend in ("edge", "edge-tts", "online", "auto"):
        ok = tts_edge_online(chunk)
    if not ok and os.name != "nt" and backend in ("spd", "spd-say", "speech-dispatcher", "espeak", "auto"):
        ok = tts_linux_fallback(chunk)
    if not ok and os.name == "nt":
        tts_sapi(chunk, voice_hint="zh-CN", rate=0, volume=100)
        ok = True
    return ok


def speak(text: str):
    if not VOICE_TTS_ENABLED:
        print("[TTS静音] ", text)
        return
    text = (text or "").strip()
    if not text:
        return
    _configure_audio_devices()
    try:
        # Cache hit for whole utterance (fixed templates).
        cached = lookup_wav(text)
        if cached:
            try:
                with heavy_section("tts"):
                    _play_wav(cached)
                return
            except Exception as exc:  # noqa: BLE001
                print(f"[TTS-cache失败] {exc}")

        chunks = split_tts_sentences(text) if (VOICE_TTS_SENTENCE_PIPELINE and len(text) > 24) else [text]
        for chunk in chunks:
            if not _speak_one_chunk(chunk):
                print("[TTS失败→打印] ", chunk)
    except Exception as e:
        print("[TTS失败→打印] ", text, "|", e)


def speak_stream_text(token_iter: Iterable[str]) -> str:
    """Consume a text token/piece iterator; speak complete sentences ASAP.

    Returns the full concatenated assistant text with think blocks removed.
    """
    if not VOICE_TTS_ENABLED:
        full = filter_stream_think(token_iter).strip()
        print("[TTS静音] ", full)
        return full

    _configure_audio_devices()
    filt = StreamThinkFilter()
    speak_buf = ""
    full_visible: list[str] = []

    for piece in token_iter:
        if not piece:
            continue
        visible = filt.feed(piece)
        if not visible:
            continue
        full_visible.append(visible)
        if not VOICE_TTS_SENTENCE_PIPELINE:
            continue
        speak_buf += visible
        done, speak_buf = pop_complete_sentences(speak_buf)
        for sent in done:
            if not _speak_one_chunk(sent):
                print("[TTS失败→打印] ", sent)

    # End of stream: anything still held inside think is dropped.
    visible = filt.flush_visible()
    if visible:
        full_visible.append(visible)
        speak_buf += visible

    full = "".join(full_visible).strip()
    if not VOICE_TTS_SENTENCE_PIPELINE:
        if full:
            speak(full)
        return full
    tail = speak_buf.strip()
    if tail:
        if not _speak_one_chunk(tail):
            print("[TTS失败→打印] ", tail)
    return full
