# -*- coding: utf-8 -*-
"""SIDE PATH — one-shot privacy-gated VLM look (not required for main demo)."""
from __future__ import annotations

"""Privacy-gated one-shot visual description flow for the voice assistant."""

import os
import pathlib
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


OpenPatterns = tuple[str, ...]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _first_existing_path(candidates: list[str], fallback: str = "") -> str:
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return os.path.abspath(fallback) if fallback else ""


def _compile_any(patterns: OpenPatterns) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


def _strip_think(text: str) -> str:
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    text = re.sub(r"(?is)<think>.*?$", "", text)
    return text.strip()


@dataclass
class VisualModeConfig:
    project_root: str
    rkllm_project_dir: str
    so_path: str
    model_path: str
    enabled: bool = True
    ttl_s: float = 90.0
    fallback_image_path: str = ""
    test_image_path: str = ""
    capture_dir: str = ""
    source: str = "demo"
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_warmup_frames: int = 3
    prefer_camera: bool = False
    imgenc_path: str = ""
    encoder_model_path: str = ""
    core_num: int = 3
    n_image_tokens: int = 196
    image_width: int = 448
    image_height: int = 448
    base_domain_id: int = 1
    max_new_tokens: int = 128
    max_context_len: int = 4096
    open_ack: str = "我可以看见你了。"
    close_ack: str = "我先闭上眼睛。"
    look_ack: str = "我看一下。"
    disabled_reply: str = "视觉功能还没准备好。"
    not_open_reply: str = "我现在是闭着眼睛的，需要看的时候请先说睁开眼睛。"
    error_reply: str = "我刚才看图失败了，稍后再试一次。"

    @classmethod
    def from_env(
        cls,
        project_root: str,
        rkllm_project_dir: str,
        so_path: str,
        model_path: str,
    ) -> "VisualModeConfig":
        project_root = os.path.abspath(project_root)
        parent = os.path.abspath(os.path.join(project_root, ".."))
        runtime_root = os.path.join(project_root, "rknn-llm")
        sibling_runtime_root = os.path.join(parent, "rknn-llm")
        model_qwen35_dir = os.path.join(parent, "model", "qwen3.5-0.8b")
        qwen35_dir = os.path.join(parent, "qwen3.5-0.8b")

        imgenc_path = _first_existing_path(
            [
                os.getenv("VISUAL_IMG_ENC_PATH", ""),
                os.path.join(rkllm_project_dir, "bin", "imgenc"),
                os.path.join(project_root, "rkllm_py_v13", "bin", "imgenc"),
                os.path.join(rkllm_project_dir, "build", "imgenc"),
                os.path.join(project_root, "rkllm_py_v13", "build", "imgenc"),
                os.path.join(project_root, "rknn-llm", "examples", "multimodal_model_demo", "deploy", "build", "build_linux_aarch64", "install", "demo_Linux_aarch64", "imgenc"),
            ]
        )
        encoder_model = _first_existing_path(
            [
                os.getenv("VISUAL_ENCODER_MODEL_PATH", ""),
                os.path.join(model_qwen35_dir, "Qwen3.5-0.8B_vision_rk3588.rknn"),
                os.path.join(qwen35_dir, "Qwen3.5-0.8B_vision_rk3588.rknn"),
                os.path.join(project_root, "model", "Qwen3.5-0.8B_vision_rk3588.rknn"),
            ]
        )
        fallback_image = _first_existing_path(
            [
                os.getenv("VISUAL_FALLBACK_IMAGE", ""),
                os.path.join(rkllm_project_dir, "assets", "demo.jpg"),
                os.path.join(project_root, "rkllm_py_v13", "assets", "demo.jpg"),
                os.path.join(sibling_runtime_root, "examples", "multimodal_model_demo", "data", "demo.jpg"),
                os.path.join(runtime_root, "examples", "multimodal_model_demo", "data", "demo.jpg"),
            ]
        )

        source = os.getenv("VISUAL_SOURCE", "").strip().lower()
        if not source:
            source = "auto" if _env_bool("VISUAL_PREFER_CAMERA", False) else "demo"
        if source in ("camera", "uvc"):
            source = "usb"
        if source in ("fallback", "image", "test"):
            source = "demo"

        enabled = _env_bool("VISUAL_MODE_ENABLED", True)
        if source == "off":
            enabled = False

        return cls(
            project_root=project_root,
            rkllm_project_dir=os.path.abspath(rkllm_project_dir),
            so_path=os.path.abspath(os.getenv("VISUAL_RKLLM_SO_PATH", so_path)),
            model_path=os.path.abspath(os.getenv("VISUAL_RKLLM_MODEL_PATH", model_path)),
            enabled=enabled,
            ttl_s=float(os.getenv("VISUAL_MODE_TTL_S", "90")),
            fallback_image_path=fallback_image,
            test_image_path=os.path.abspath(os.getenv("VISUAL_TEST_IMAGE", "")) if os.getenv("VISUAL_TEST_IMAGE") else "",
            capture_dir=os.path.abspath(
                os.getenv("VISUAL_CAPTURE_DIR", os.path.join(project_root, "voice", "visual_captures"))
            ),
            source=source,
            camera_index=int(os.getenv("VISUAL_CAMERA_INDEX", "0")),
            camera_width=int(os.getenv("VISUAL_CAMERA_WIDTH", "640")),
            camera_height=int(os.getenv("VISUAL_CAMERA_HEIGHT", "480")),
            camera_warmup_frames=max(1, int(os.getenv("VISUAL_CAMERA_WARMUP_FRAMES", "3"))),
            prefer_camera=_env_bool("VISUAL_PREFER_CAMERA", False),
            imgenc_path=imgenc_path,
            encoder_model_path=encoder_model,
            core_num=int(os.getenv("VISUAL_IMG_ENC_CORE_NUM", "3")),
            n_image_tokens=int(os.getenv("VISUAL_N_IMAGE_TOKENS", "196")),
            image_width=int(os.getenv("VISUAL_IMAGE_WIDTH", "448")),
            image_height=int(os.getenv("VISUAL_IMAGE_HEIGHT", "448")),
            base_domain_id=int(os.getenv("VISUAL_BASE_DOMAIN_ID", "1")),
            max_new_tokens=int(os.getenv("VISUAL_MAX_NEW_TOKENS", "128")),
            max_context_len=int(os.getenv("VISUAL_MAX_CONTEXT_LEN", "4096")),
        )


@dataclass
class VisualCommandResult:
    handled: bool
    reply: Optional[str] = None
    already_spoken: bool = False
    action: str = ""


@dataclass
class VisualModeController:
    config: VisualModeConfig
    speak: Callable[[str], None]
    client_cls: object
    llm_config_cls: object
    sampling_config_cls: object
    image_encoder_config_cls: object
    imgenc_runner_cls: object
    now: Callable[[], float] = time.time
    active: bool = False
    last_active_ts: float = 0.0
    client: object = None
    _last_error: str = ""
    _open_pat: re.Pattern[str] = field(
        default_factory=lambda: _compile_any(
            (
                r"睁开眼睛",
                r"打开视觉",
                r"开启视觉",
                r"打开摄像头",
                r"看看我",
                r"看着我",
                r"你能看见我",
            )
        )
    )
    _close_pat: re.Pattern[str] = field(
        default_factory=lambda: _compile_any(
            (
                r"闭上眼睛",
                r"不要看了",
                r"别看了",
                r"关闭视觉",
                r"关掉视觉",
                r"关上摄像头",
                r"闭眼",
            )
        )
    )
    _look_pat: re.Pattern[str] = field(
        default_factory=lambda: _compile_any(
            (
                r"看一下",
                r"看下",
                r"看看这个",
                r"看一眼",
                r"这是什么",
                r"是什么东西",
                r"你看到什么",
                r"帮我看看",
                r"识别一下",
            )
        )
    )

    @property
    def last_error(self) -> str:
        return self._last_error

    def ready(self) -> bool:
        cfg = self.config
        required = [cfg.so_path, cfg.model_path, cfg.imgenc_path, cfg.encoder_model_path]
        return cfg.enabled and all(path and os.path.exists(path) for path in required)

    def missing_requirements(self) -> list[str]:
        cfg = self.config
        checks = [
            ("librkllmrt.so", cfg.so_path),
            ("VLM model", cfg.model_path),
            ("imgenc", cfg.imgenc_path),
            ("vision encoder", cfg.encoder_model_path),
        ]
        return [f"{name}: {path or '(empty)'}" for name, path in checks if not path or not os.path.exists(path)]

    def open(self) -> str:
        if not self.config.enabled:
            return self.config.disabled_reply
        self.active = True
        self.touch()
        return self.config.open_ack

    def close(self) -> str:
        self.active = False
        self.last_active_ts = 0.0
        return self.config.close_ack

    def touch(self) -> None:
        self.last_active_ts = self.now()

    def maybe_expire(self) -> bool:
        if not self.active:
            return False
        ttl = self.config.ttl_s
        if ttl <= 0:
            return False
        if self.now() - self.last_active_ts > ttl:
            self.active = False
            return True
        return False

    def handle_text(self, text: str) -> VisualCommandResult:
        text = (text or "").strip()
        self.maybe_expire()
        if not text:
            return VisualCommandResult(False)

        if self._close_pat.search(text):
            return VisualCommandResult(True, self.close(), action="close")

        if self._open_pat.search(text):
            return VisualCommandResult(True, self.open(), action="open")

        if self._look_pat.search(text):
            if not self.config.enabled:
                return VisualCommandResult(True, self.config.disabled_reply, action="disabled")
            if not self.active:
                return VisualCommandResult(True, self.config.not_open_reply, action="not_open")

            self.touch()
            self.speak(self.config.look_ack)
            try:
                reply = self.describe(text)
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                print(f"[视觉失败] {exc}")
                reply = self.config.error_reply
            return VisualCommandResult(True, reply, already_spoken=True, action="describe")

        return VisualCommandResult(False)

    def describe(self, user_text: str) -> str:
        # Optional booth shortcut: skip VLM when demo fast replies are enabled.
        if os.getenv("VOICE_DEMO_FAST_REPLIES", "0") not in ("0", "false", "False"):
            reply = os.getenv(
                "VOICE_DEMO_VISUAL_REPLY",
                "你拿着手机，是在拍什么东西吗？",
            ).strip()
            self.touch()
            return reply or "我看到了画面。"

        if not self.ready():
            missing = "；".join(self.missing_requirements())
            raise RuntimeError(f"visual runtime is not ready: {missing}")

        image_path = self.capture_image()
        retain = os.getenv("VISUAL_RETAIN_CAPTURES", "0") not in ("0", "false", "False")
        embed_path = ""
        try:
            try:
                from heavy_slot import heavy_section
            except Exception:  # noqa: BLE001
                heavy_section = None  # type: ignore

            if heavy_section is not None:
                with heavy_section("vision"):
                    embedding = self._encode_image(image_path)
                with heavy_section("llm"):
                    client = self._ensure_client()
                    prompt = self._build_prompt(user_text)
                    result = client.generate_multimodal(
                        prompt=prompt,
                        image=embedding,
                        max_new_tokens=self.config.max_new_tokens,
                        keep_history=False,
                    )
            else:
                embedding = self._encode_image(image_path)
                client = self._ensure_client()
                prompt = self._build_prompt(user_text)
                result = client.generate_multimodal(
                    prompt=prompt,
                    image=embedding,
                    max_new_tokens=self.config.max_new_tokens,
                    keep_history=False,
                )
            embed_path = getattr(embedding, "source_path", "") or ""
            reply = _strip_think(result.text)
            if not reply:
                reply = "我看到了画面，但没能组织好描述。"
            if len(reply) > 240:
                reply = reply[:240] + "……"
            self.touch()
            return reply
        finally:
            if not retain:
                for p in (image_path, embed_path):
                    if not p:
                        continue
                    try:
                        # Keep demo/test fixtures; only remove timestamped captures.
                        name = os.path.basename(p)
                        if name.startswith("visual_") or name.startswith("img_vec_"):
                            os.remove(p)
                    except OSError:
                        pass

    def shutdown(self) -> None:
        if self.client is None:
            return
        try:
            self.client.destroy()
        except Exception:
            pass
        self.client = None

    def capture_image(self) -> str:
        cfg = self.config
        if cfg.test_image_path and os.path.exists(cfg.test_image_path):
            return cfg.test_image_path

        if cfg.source == "demo":
            if cfg.fallback_image_path and os.path.exists(cfg.fallback_image_path):
                return cfg.fallback_image_path
            raise FileNotFoundError(f"visual demo image not found: {cfg.fallback_image_path or '(empty)'}")

        if cfg.source == "usb":
            return self._capture_camera_frame()

        if cfg.source != "auto":
            raise ValueError(f"unsupported VISUAL_SOURCE={cfg.source!r}; expected off/demo/usb/auto")

        if not cfg.prefer_camera and cfg.fallback_image_path and os.path.exists(cfg.fallback_image_path):
            return cfg.fallback_image_path

        try:
            return self._capture_camera_frame()
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"camera capture failed: {exc}"
            if cfg.fallback_image_path and os.path.exists(cfg.fallback_image_path):
                print(f"[视觉] 摄像头不可用，使用测试图片: {cfg.fallback_image_path}")
                return cfg.fallback_image_path
            raise

    def _capture_camera_frame(self) -> str:
        if self.config.project_root not in sys.path:
            sys.path.insert(0, self.config.project_root)
        from vision.frame_source import OpenCVCameraSource

        cfg = self.config
        source = OpenCVCameraSource(
            camera_index=cfg.camera_index,
            width=cfg.camera_width,
            height=cfg.camera_height,
        )
        source.open()
        try:
            packet = None
            last_good_packet = None
            for _ in range(max(1, cfg.camera_warmup_frames)):
                packet = source.read()
                if packet.frame is not None:
                    last_good_packet = packet
                    time.sleep(0.03)
            packet = last_good_packet or packet
            if packet is None:
                raise RuntimeError("camera returned no frames")
            if packet.frame is None:
                raise RuntimeError(packet.source_state)
            import cv2

            capture_dir = pathlib.Path(cfg.capture_dir)
            capture_dir.mkdir(parents=True, exist_ok=True)
            path = capture_dir / f"visual_{int(self.now() * 1000)}.jpg"
            ok = cv2.imwrite(str(path), packet.frame)
            if not ok:
                raise RuntimeError(f"failed to write capture: {path}")
            return str(path)
        finally:
            source.close()

    def _encode_image(self, image_path: str):
        cfg = self.config
        workdir = pathlib.Path(cfg.capture_dir) / "embeddings"
        workdir.mkdir(parents=True, exist_ok=True)
        output_path = workdir / f"img_vec_{int(self.now() * 1000)}.bin"
        lib_dirs = [
            os.path.join(cfg.rkllm_project_dir, "lib"),
            os.path.join(cfg.project_root, "rkllm_py_v13", "lib"),
        ]
        encoder = self.imgenc_runner_cls(
            self.image_encoder_config_cls(
                imgenc_path=cfg.imgenc_path,
                encoder_model_path=cfg.encoder_model_path,
                core_num=cfg.core_num,
                workdir=str(workdir),
                lib_dirs=tuple(path for path in lib_dirs if os.path.isdir(path)),
                n_image_tokens=cfg.n_image_tokens,
                image_width=cfg.image_width,
                image_height=cfg.image_height,
            )
        )
        try:
            return encoder.encode(image_path, output_path=output_path, overwrite=True)
        except Exception:
            try:
                output_path.unlink()
            except FileNotFoundError:
                pass
            raise

    def _ensure_client(self):
        if self.client is not None:
            return self.client
        cfg = self.config
        llm_config = self.llm_config_cls(
            model_path=cfg.model_path,
            max_new_tokens=cfg.max_new_tokens,
            max_context_len=cfg.max_context_len,
            sampling=self.sampling_config_cls(
                top_k=1,
                top_p=0.95,
                temperature=0.6,
                repeat_penalty=1.1,
            ),
            skip_special_token=True,
            ignore_eos_token=False,
            base_domain_id=cfg.base_domain_id,
            embed_flash=1,
        )
        self.client = self.client_cls(cfg.so_path, llm_config)
        return self.client

    @staticmethod
    def _build_prompt(user_text: str) -> str:
        user_text = (user_text or "").strip()
        if user_text:
            return (
                "<image>"
                f"{user_text}\n"
                "请用中文直接回答画面内容，控制在两三句。不要输出思考过程。"
            )
        return "<image>请用中文简短描述这张图片，不要输出思考过程。"


__all__ = ["VisualModeConfig", "VisualModeController", "VisualCommandResult"]
