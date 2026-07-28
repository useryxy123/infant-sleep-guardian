# -*- coding: utf-8 -*-
"""Voice module environment and path configuration (no business logic)."""
from __future__ import annotations

import os
import shutil
import sys

try:
    import requests

    HTTP_BACKEND_OK = True
    HTTP_BACKEND_ERROR = ""
except Exception as _http_exc:  # noqa: BLE001
    requests = None
    HTTP_BACKEND_OK = False
    HTTP_BACKEND_ERROR = str(_http_exc)

try:
    from faster_whisper import WhisperModel

    WHISPER_BACKEND_OK = True
    WHISPER_BACKEND_ERROR = ""
except Exception as _asr_exc:  # noqa: BLE001
    WhisperModel = None
    WHISPER_BACKEND_OK = False
    WHISPER_BACKEND_ERROR = str(_asr_exc)

try:
    import sherpa_onnx  # noqa: F401

    SHERPA_BACKEND_OK = True
    SHERPA_BACKEND_ERROR = ""
except Exception as _sherpa_exc:  # noqa: BLE001
    sherpa_onnx = None
    SHERPA_BACKEND_OK = False
    SHERPA_BACKEND_ERROR = str(_sherpa_exc)

# Kept for legacy imports; real readiness is decided when load_asr_engine runs.
ASR_BACKEND_OK = bool(SHERPA_BACKEND_OK or WHISPER_BACKEND_OK)
ASR_BACKEND_ERROR = "" if ASR_BACKEND_OK else f"sherpa={SHERPA_BACKEND_ERROR}; whisper={WHISPER_BACKEND_ERROR}"

try:
    from pypinyin import lazy_pinyin
except Exception:  # noqa: BLE001
    def lazy_pinyin(text):
        return list(str(text))

try:
    import difflib
    from rapidfuzz import fuzz
except Exception:  # noqa: BLE001
    import difflib

    class _FallbackFuzz:
        @staticmethod
        def token_set_ratio(a, b):
            return int(difflib.SequenceMatcher(None, str(a), str(b)).ratio() * 100)

    fuzz = _FallbackFuzz()

try:
    import webrtcvad

    VAD_BACKEND_OK = True
    VAD_BACKEND_ERROR = ""
except Exception as _vad_exc:  # noqa: BLE001
    webrtcvad = None
    VAD_BACKEND_OK = False
    VAD_BACKEND_ERROR = str(_vad_exc)

try:
    import sounddevice as sd
    import soundfile as sf

    AUDIO_BACKEND_OK = True
    AUDIO_BACKEND_ERROR = ""
except Exception as _audio_exc:  # noqa: BLE001
    sd = None
    sf = None
    AUDIO_BACKEND_OK = False
    AUDIO_BACKEND_ERROR = str(_audio_exc)

SR = int(os.getenv("VOICE_SAMPLE_RATE", "16000"))
CH = int(os.getenv("VOICE_CHANNELS", "1"))
FRAME_MS = int(os.getenv("VOICE_FRAME_MS", "20"))
ASR_MODEL_SIZE = os.getenv("ASR_MODEL_SIZE", "small")
ASR_COMPUTE = os.getenv("ASR_COMPUTE", "int8")
# auto|sensevoice|whisper — auto prefers SenseVoice (sherpa-onnx) then whisper.
ASR_BACKEND = os.getenv("ASR_BACKEND", "auto").strip().lower()
ASR_NUM_THREADS = int(os.getenv("ASR_NUM_THREADS", "2"))
ASR_SENSEVOICE_LANGUAGE = os.getenv("ASR_SENSEVOICE_LANGUAGE", "zh").strip()
ASR_SENSEVOICE_USE_ITN = os.getenv("ASR_SENSEVOICE_USE_ITN", "1") not in ("0", "false", "False")

VOICE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(VOICE_DIR, ".."))
PROJECT_PARENT_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))


def _first_existing_path(candidates, fallback):
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return os.path.abspath(fallback)


def _default_sensevoice_model():
    return _first_existing_path(
        [
            os.getenv("ASR_SENSEVOICE_MODEL", ""),
            os.path.join(PROJECT_PARENT_DIR, "model", "asr", "sensevoice-int8", "model.int8.onnx"),
            os.path.join(PROJECT_ROOT, "model", "asr", "sensevoice-int8", "model.int8.onnx"),
            os.path.join(
                PROJECT_PARENT_DIR,
                "model",
                "asr",
                "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
                "model.int8.onnx",
            ),
        ],
        os.path.join(PROJECT_PARENT_DIR, "model", "asr", "sensevoice-int8", "model.int8.onnx"),
    )


def _default_sensevoice_tokens(model_path: str):
    model_dir = os.path.dirname(model_path) if model_path else ""
    return _first_existing_path(
        [
            os.getenv("ASR_SENSEVOICE_TOKENS", ""),
            os.path.join(model_dir, "tokens.txt") if model_dir else "",
            os.path.join(PROJECT_PARENT_DIR, "model", "asr", "sensevoice-int8", "tokens.txt"),
        ],
        os.path.join(PROJECT_PARENT_DIR, "model", "asr", "sensevoice-int8", "tokens.txt"),
    )


def _default_piper_model():
    return _first_existing_path(
        [
            os.getenv("PIPER_MODEL", ""),
            os.path.join(PROJECT_PARENT_DIR, "model", "tts", "piper", "zh_CN-huayan-medium.onnx"),
            os.path.join(PROJECT_ROOT, "model", "tts", "piper", "zh_CN-huayan-medium.onnx"),
            r"C:\voices\zh_cn\zh_CN-huayan-medium.onnx",
        ],
        os.path.join(PROJECT_PARENT_DIR, "model", "tts", "piper", "zh_CN-huayan-medium.onnx"),
    )


def _default_piper_exe():
    which_piper = shutil.which("piper") or ""
    path = _first_existing_path(
        [
            os.getenv("PIPER_EXE", ""),
            os.path.join(PROJECT_PARENT_DIR, "model", "bins", "piper", "piper"),
            os.path.join(PROJECT_ROOT, "model", "bins", "piper", "piper"),
            which_piper,
        ],
        which_piper or "piper",
    )
    return path


def _default_rkllm_project_dir():
    return _first_existing_path(
        [os.path.join(PROJECT_ROOT, "rkllm_py_v13")],
        os.path.join(PROJECT_ROOT, "rkllm_py_v13"),
    )


def _default_rkllm_so_path(project_dir):
    runtime_rel = os.path.join("rknn-llm", "rkllm-runtime", "Linux", "librkllm_api", "aarch64", "librkllmrt.so")
    project_runtime = os.path.join(PROJECT_ROOT, runtime_rel)
    sibling_runtime = os.path.join(PROJECT_PARENT_DIR, runtime_rel)
    project_dir_runtime = os.path.join(project_dir, "librkllmrt.so")
    candidates = [project_dir_runtime, project_runtime, sibling_runtime]
    return _first_existing_path(candidates, project_dir_runtime)


def _default_rkllm_model_dir():
    return _first_existing_path(
        [
            os.path.join(PROJECT_PARENT_DIR, "model", "qwen3.5-0.8b"),
            os.path.join(PROJECT_PARENT_DIR, "qwen3.5-0.8b"),
            os.path.join(PROJECT_PARENT_DIR, "model"),
            os.path.join(PROJECT_ROOT, "model"),
        ],
        os.path.join(PROJECT_PARENT_DIR, "model"),
    )


def _default_rkllm_model_path(model_dir):
    qwenpaw = "QwenPaw-Flash-2B-round53-merged-full_W8A8_RK3588_ctx2048.rkllm"
    qwen35_2b = "Qwen3.5-2B-text_W8A8_RK3588_ctx2048_opt0.rkllm"
    qwen35_name = "Qwen3.5-0.8B_w8a8_rk3588.rkllm"
    qwen3_name = "Qwen3-1.7B_W8A8_RK3588.rkllm"
    exports = os.path.join(PROJECT_PARENT_DIR, "model", "rkllm_exports")
    return _first_existing_path(
        [
            os.path.join(exports, qwenpaw),
            os.path.join(exports, qwen35_2b),
            os.path.join(model_dir, qwen35_name),
            os.path.join(PROJECT_PARENT_DIR, "model", "qwen3.5-0.8b", qwen35_name),
            os.path.join(PROJECT_PARENT_DIR, "qwen3.5-0.8b", qwen35_name),
            os.path.join(model_dir, qwen3_name),
            os.path.join(PROJECT_PARENT_DIR, "model", qwen3_name),
        ],
        os.path.join(exports, qwenpaw),
    )


RKLLM_PROJECT_DIR = os.path.abspath(os.getenv("RKLLM_PROJECT_DIR", _default_rkllm_project_dir()))
RKLLM_SO_PATH = os.path.abspath(os.getenv("RKLLM_SO_PATH", _default_rkllm_so_path(RKLLM_PROJECT_DIR)))
RKLLM_MODEL_DIR = os.path.abspath(os.getenv("RKLLM_MODEL_DIR", _default_rkllm_model_dir()))
RKLLM_MODEL_PATH = os.path.abspath(os.getenv("RKLLM_MODEL_PATH", _default_rkllm_model_path(RKLLM_MODEL_DIR)))
RKLLM_MAX_NEW_TOKENS = int(os.getenv("RKLLM_MAX_NEW_TOKENS", "128"))
RKLLM_MAX_CONTEXT_LEN = int(os.getenv("RKLLM_MAX_CONTEXT_LEN", "2048"))
RKLLM_MAX_CHAT_TURNS = int(os.getenv("RKLLM_MAX_CHAT_TURNS", "6"))
RKLLM_SUMMARY_MAX_NEW_TOKENS = int(os.getenv("RKLLM_SUMMARY_MAX_NEW_TOKENS", "160"))
RKLLM_COMPACT_KEEP_LAST_TURNS = int(os.getenv("RKLLM_COMPACT_KEEP_LAST_TURNS", "1"))
RKLLM_TEXT_ENABLED = os.getenv("RKLLM_TEXT_ENABLED", "1") not in ("0", "false", "False")
VOICE_INPUT_MODE = os.getenv("VOICE_INPUT_MODE", "mic").strip().lower()
VOICE_TTS_ENABLED = os.getenv("VOICE_TTS_ENABLED", "1") not in ("0", "false", "False")
# piper|edge|auto|espeak|spd — piper preferred for offline Chinese.
VOICE_TTS_BACKEND = os.getenv("VOICE_TTS_BACKEND", "piper").strip().lower()
VOICE_TTS_EDGE_VOICE = os.getenv("VOICE_TTS_EDGE_VOICE", "zh-CN-XiaoxiaoNeural").strip()
VOICE_TTS_EDGE_RATE = os.getenv("VOICE_TTS_EDGE_RATE", "+0%").strip()
VOICE_TTS_EDGE_VOLUME = os.getenv("VOICE_TTS_EDGE_VOLUME", "+0%").strip()
VOICE_TTS_PLAYBACK_DEVICE = os.getenv("VOICE_TTS_PLAYBACK_DEVICE", "plughw:1,0").strip()
VOICE_TTS_PLAYBACK_DIRECT = os.getenv("VOICE_TTS_PLAYBACK_DIRECT", "1") not in ("0", "false", "False")
VOICE_INPUT_DEVICE = os.getenv("VOICE_INPUT_DEVICE", "").strip()
VOICE_OUTPUT_DEVICE = os.getenv("VOICE_OUTPUT_DEVICE", "").strip()

ASR_SENSEVOICE_MODEL = _default_sensevoice_model()
ASR_SENSEVOICE_TOKENS = _default_sensevoice_tokens(ASR_SENSEVOICE_MODEL)

# VAD: webrtc (default) or energy (fallback for devices that force non-webrtc rates).
VOICE_VAD_MODE = os.getenv("VOICE_VAD_MODE", "webrtc").strip().lower()
VOICE_ENERGY_THRESHOLD = int(os.getenv("VOICE_ENERGY_THRESHOLD", "350"))
VOICE_ENERGY_START_MS = int(os.getenv("VOICE_ENERGY_START_MS", "120"))
VOICE_ENERGY_TAIL_MS = int(os.getenv("VOICE_ENERGY_TAIL_MS", "900"))

# Wake / sleep session gate (mic mode). Disabled by default for open-source text demos.
VOICE_WAKE_ENABLED = os.getenv("VOICE_WAKE_ENABLED", "0") not in ("0", "false", "False")
VOICE_WAKE_WINDOW_S = float(os.getenv("VOICE_WAKE_WINDOW_S", "75"))
VOICE_WAKE_WORDS = tuple(
    x.strip()
    for x in os.getenv(
        "VOICE_WAKE_WORDS",
        "小智,小致,小治,小至,小志,小知,你好小智,你好小致,你好小知,助手,床头助手",
    ).split(",")
    if x.strip()
)
VOICE_SLEEP_WORDS = tuple(
    x.strip()
    for x in os.getenv(
        "VOICE_SLEEP_WORDS",
        "退下吧,先这样,不用了,休息吧,停止对话,结束对话",
    ).split(",")
    if x.strip()
)

# Demo helpers (all default OFF). Enable only for filming / booth demos.
VOICE_DEMO_FAST_REPLIES = os.getenv("VOICE_DEMO_FAST_REPLIES", "0") not in ("0", "false", "False")
VOICE_DEMO_SLEEP_REPLY = os.getenv(
    "VOICE_DEMO_SLEEP_REPLY",
    "昨晚睡了六点四小时，评分七十四分，有轻微鼾声。建议今晚早点休息。",
)
VOICE_DEMO_POSTURE_REPLY = os.getenv(
    "VOICE_DEMO_POSTURE_REPLY",
    "你现在是侧卧，状态比较平稳。",
)
VOICE_DEMO_VISUAL_REPLY = os.getenv(
    "VOICE_DEMO_VISUAL_REPLY",
    "你拿着手机，是在拍什么东西吗？",
)
VOICE_DEMO_SNORE_REPLY = os.getenv(
    "VOICE_DEMO_SNORE_REPLY",
    "昨晚有轻微鼾声，整体不算严重。",
)
VOICE_DEMO_OPEN_REPLY = os.getenv("VOICE_DEMO_OPEN_REPLY", "我睁开眼睛了。")
VOICE_DEMO_CLOSE_REPLY = os.getenv("VOICE_DEMO_CLOSE_REPLY", "我先闭眼。")
VOICE_DEMO_WAKE_REPLY = os.getenv("VOICE_DEMO_WAKE_REPLY", "在。")
VOICE_ASR_FALLBACK_ENABLED = os.getenv("VOICE_ASR_FALLBACK", "0") not in ("0", "false", "False")
VOICE_ASR_FALLBACK_PHRASES = tuple(
    x.strip()
    for x in os.getenv(
        "VOICE_ASR_FALLBACK_PHRASES",
        "小智,昨晚我睡得怎么样,我现在是什么睡姿,睁开眼睛,看一下我现在的状态,闭上眼睛,退下吧",
    ).split(",")
    if x.strip()
)

GATEWAY_BASE = os.getenv("GATEWAY_BASE", "http://127.0.0.1:8765").rstrip("/")
GATEWAY_SLEEP_CTX_URL = os.getenv("GATEWAY_SLEEP_CTX_URL", f"{GATEWAY_BASE}/api/v2/voice/sleep_context")
GATEWAY_LATEST_URL = os.getenv("GATEWAY_LATEST_URL", f"{GATEWAY_BASE}/api/v2/latest")
GATEWAY_POSTURE_URL = os.getenv("GATEWAY_POSTURE_URL", f"{GATEWAY_BASE}/api/v2/posture/latest")
GATEWAY_CHAT_CONTEXT_URL = os.getenv("GATEWAY_CHAT_CONTEXT_URL", f"{GATEWAY_BASE}/api/v2/voice/chat_context")
GATEWAY_TIMEOUT_S = float(os.getenv("GATEWAY_TIMEOUT_S", "1.5"))
GATEWAY_CONTEXT_ENABLED = os.getenv("GATEWAY_CONTEXT_ENABLED", "1") not in ("0", "false", "False")

PIPER_MODEL = _default_piper_model()
PIPER_EXE = _default_piper_exe()
USE_PIPER = os.path.isfile(PIPER_MODEL) and (
    os.path.isfile(PIPER_EXE) or bool(shutil.which(PIPER_EXE) if PIPER_EXE else None)
)

QWEATHER_KEY = os.getenv("QWEATHER_KEY")
PREF_FILE = os.path.join(VOICE_DIR, "user_prefs.json")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if RKLLM_PROJECT_DIR not in sys.path:
    sys.path.insert(0, RKLLM_PROJECT_DIR)

try:
    from rkllm_sdk.client import LLMConfig, RKLLMClient, SamplingConfig
    from rkllm_sdk.multimodal import ImageEncoderConfig, ImgEncRunner

    RKLLM_IMPORT_ERROR = ""
except Exception as _rkllm_import_exc:  # noqa: BLE001
    RKLLMClient = None
    LLMConfig = None
    SamplingConfig = None
    ImageEncoderConfig = None
    ImgEncRunner = None
    RKLLM_IMPORT_ERROR = str(_rkllm_import_exc)

try:
    from visual_mode import VisualModeConfig, VisualModeController

    VISUAL_IMPORT_ERROR = ""
except Exception as _visual_import_exc:  # noqa: BLE001
    try:
        from .visual_mode import VisualModeConfig, VisualModeController

        VISUAL_IMPORT_ERROR = ""
    except Exception as _visual_import_exc_2:  # noqa: BLE001
        VisualModeConfig = None
        VisualModeController = None
        VISUAL_IMPORT_ERROR = f"{_visual_import_exc}; {_visual_import_exc_2}"

EMO_LEX = {
    "anxious": ["担心", "焦虑", "紧张", "害怕", "不安", "心慌", "慌"],
    "sad": ["难过", "伤心", "沮丧", "没劲", "想哭", "低落"],
    "lonely": ["孤独", "寂寞", "一个人", "没人陪", "没人理", "陪陪我", "不想一个人"],
    "discomfort": ["疼", "痛", "难受", "痉挛", "抽筋", "头晕", "胸闷", "胸痛", "呼吸困难"],
    "confused": ["听不懂", "不会", "怎么弄", "怎么用", "看不明白", "不明白"],
}


def detect_mood(text: str) -> str:
    for k, words in EMO_LEX.items():
        if any(w in text for w in words):
            return k
    return "neutral"
