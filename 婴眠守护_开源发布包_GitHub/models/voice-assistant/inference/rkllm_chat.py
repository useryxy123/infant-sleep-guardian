# -*- coding: utf-8 -*-
"""Local RKLLM chat engine and chat_lm entry."""
from __future__ import annotations

import os
import re
from typing import Optional

from config_env import (
    LLMConfig,
    RKLLM_COMPACT_KEEP_LAST_TURNS,
    RKLLM_IMPORT_ERROR,
    RKLLM_MAX_CHAT_TURNS,
    RKLLM_MAX_CONTEXT_LEN,
    RKLLM_MAX_NEW_TOKENS,
    RKLLM_MODEL_PATH,
    RKLLM_PROJECT_DIR,
    RKLLM_SO_PATH,
    RKLLMClient,
    SamplingConfig,
    detect_mood,
)
from gateway_client import fetch_gateway_chat_context

try:
    from companion.persona import SYSTEM_PROMPT_BASE as COMPANION_SYSTEM_PROMPT_BASE
    from companion.persona import reply_style_hint
    from companion.guard import check_user_text as classify_user_text
except Exception:  # noqa: BLE001
    COMPANION_SYSTEM_PROMPT_BASE = (
        "你是一个运行在用户本地设备上的中文夜间陪伴助手，语气自然、温和、克制。"
        "禁止输出<think>等思考标签。"
        "回答控制在2-3句，优先给出可执行建议。"
        "家用监测数据只作生活参考，不能输出医学诊断或替代医生判断。"
    )

    def reply_style_hint(mood: str) -> str:
        return {
            "neutral": "语气平和，回答简短；不要说教。",
            "anxious": "用户可能焦虑；先稳住情绪，再给一两个简单步骤。",
            "sad": "用户可能低落；先承认感受，再给很小的陪伴式建议。",
            "lonely": "用户可能孤独；可以明确说你在，但不要制造依赖或夸张亲密。",
            "discomfort": "用户可能有身体不适；先关心，再提醒严重或持续时寻求现实帮助。",
            "confused": "用户困惑；用更慢、更简单的话解释。",
        }.get(mood, "语气平和，回答简短；不要说教。")

    def classify_user_text(text: str) -> dict:
        text = (text or "").strip()
        if any(x in text for x in ("不想活", "活不下去", "想死", "自杀", "轻生", "撑不下去")):
            return {
                "level": 3,
                "kind": "self_harm",
                "message": "我很在意你现在的安全。请先联系一个身边可信的人，或立刻拨打当地紧急电话；在你联系到现实中的帮助前，我可以先陪你把这几分钟撑过去。",
            }
        if any(x in text for x in ("胸痛", "呼吸困难", "喘不上气", "晕倒", "昏迷")):
            return {
                "level": 3,
                "kind": "urgent_health",
                "message": "这个情况可能需要现实中的帮助。请尽快联系身边的人，必要时拨打当地急救电话；家用监测不能替代医生判断。",
            }
        return {"level": 0, "kind": "none", "matched": False}


SYSTEM_PROMPT_BASE = COMPANION_SYSTEM_PROMPT_BASE

CHAT_ENGINE = None


def strip_think_text(t: str) -> str:
    t = re.sub(r"(?is)<think>.*?</think>", "", t)
    t = re.sub(r"(?is)<think>.*?$", "", t)
    t = re.sub(r"(?is)\[/?(think|reflection|reasoning)\]", "", t)
    t = re.sub(r"(?is)</?reflection>|</?reasoning>", "", t)
    return t.strip()


def mood_instruction(user_text: str) -> str:
    mood = detect_mood(user_text or "")
    return reply_style_hint(mood)


class LocalRKLLMChat:
    def __init__(self):
        self.client = None
        self.session = None
        self.ready = False

    def start(self) -> bool:
        print(f"[RKLLM] SDK目录: {RKLLM_PROJECT_DIR}")
        print(f"[RKLLM] 运行库: {RKLLM_SO_PATH}")
        print(f"[RKLLM] 模型: {RKLLM_MODEL_PATH}")
        if RKLLMClient is None:
            print(f"[RKLLM不可用] 导入失败: {RKLLM_IMPORT_ERROR}")
            return False
        if not os.path.isfile(RKLLM_SO_PATH):
            print(f"[RKLLM不可用] 未找到 so: {RKLLM_SO_PATH}")
            return False
        if not os.path.isfile(RKLLM_MODEL_PATH):
            print(f"[RKLLM不可用] 未找到模型: {RKLLM_MODEL_PATH}")
            return False

        try:
            cfg = LLMConfig(
                model_path=RKLLM_MODEL_PATH,
                max_new_tokens=RKLLM_MAX_NEW_TOKENS,
                max_context_len=RKLLM_MAX_CONTEXT_LEN,
                sampling=SamplingConfig(
                    top_k=1,
                    top_p=0.95,
                    temperature=0.6,
                    repeat_penalty=1.1,
                    frequency_penalty=0.0,
                    presence_penalty=0.0,
                ),
                skip_special_token=True,
                base_domain_id=0,
                embed_flash=1,
            )
            self.client = RKLLMClient(RKLLM_SO_PATH, cfg)
            self.session = self.client.create_session(session_id="voice-main", keep_history=False)
            self.session.add_message("system", SYSTEM_PROMPT_BASE)
            self.ready = True
            return True
        except Exception as e:  # noqa: BLE001
            self.ready = False
            print(f"[RKLLM初始化失败] {e}")
            return False

    def stop(self) -> None:
        if self.client is None:
            return
        try:
            self.client.destroy()
        except Exception:
            pass
        self.client = None
        self.session = None
        self.ready = False

    def _trim_history(self) -> None:
        if self.session is None:
            return
        system_msgs = [m for m in self.session.messages if m.role == "system"]
        other_msgs = [m for m in self.session.messages if m.role != "system"]
        other_msgs = other_msgs[-(RKLLM_MAX_CHAT_TURNS * 2):]
        self.session.messages = (system_msgs[:1] + other_msgs) if system_msgs else other_msgs

    def summarize_and_compact(self) -> Optional[str]:
        """Summarize current short-term dialogue, clear KV, and rebuild compact context."""
        if not self.ready or self.session is None:
            return None
        non_system = [m for m in self.session.messages if m.role != "system"]
        if len(non_system) < 2:
            return None

        instruction = (
            "请将刚才对话整理成内部短期摘要，控制在120字以内。"
            "只保留用户明确表达的偏好、事实、待跟进事项、健康/安全相关提醒。"
            "不要寒暄，不要加入未确认判断。"
        )
        try:
            result = self.session.summarize_history(
                instruction=instruction,
                max_new_tokens=RKLLM_SUMMARY_MAX_NEW_TOKENS,
            )
            summary = strip_think_text(result.text)
            if not summary:
                return None
            self.session.compact_history(
                summary_text=summary,
                keep_last_turns=RKLLM_COMPACT_KEEP_LAST_TURNS,
                system_messages=[("system", SYSTEM_PROMPT_BASE)],
                summary_role="system",
                summary_prefix="短期对话摘要：",
                clear_native_kv=True,
            )
            return summary
        except Exception as e:  # noqa: BLE001
            print(f"[RKLLM上下文压缩失败] {e}")
            return None

    def chat(
        self,
        user_text: str,
        gateway_ctx_text: str = "",
        *,
        chat_context: Optional[dict] = None,
        style_hint: str = "",
    ) -> Optional[str]:
        if not self.ready or self.session is None:
            return None

        extra_hint = style_hint or mood_instruction(user_text)
        # Prefer structured chat_context + shared runtime_prompt so board and
        # LoRA training render the same user-side message shape.
        prompt = None
        if isinstance(chat_context, dict) or not gateway_ctx_text:
            try:
                from companion.runtime_prompt import build_runtime_user_prompt
                prompt = build_runtime_user_prompt(
                    chat_context if isinstance(chat_context, dict) else None,
                    user_text,
                    style_hint=extra_hint,
                )
            except Exception:
                prompt = None
        if not prompt:
            prompt = f"{user_text}\n\n请遵循回复风格：{extra_hint}"
            if gateway_ctx_text:
                prompt += f"\n\n可参考的多模态上下文（若无关可忽略）：{gateway_ctx_text}"
        try:
            from heavy_slot import heavy_section

            with heavy_section("llm"):
                result = self.session.generate(prompt)
            reply = strip_think_text(result.text)
            if not reply:
                reply = "我在的，请再说一次你的需求。"
            if len(reply) > 240:
                reply = reply[:240] + "……"
            self._trim_history()
            return reply
        except Exception as e:  # noqa: BLE001
            print(f"[RKLLM推理失败] {e}")
            return None

    def chat_stream_pieces(
        self,
        user_text: str,
        gateway_ctx_text: str = "",
        *,
        chat_context: Optional[dict] = None,
        style_hint: str = "",
    ):
        """Yield raw text pieces from streaming generate (for sentence TTS)."""
        if not self.ready or self.session is None:
            return
        extra_hint = style_hint or mood_instruction(user_text)
        prompt = None
        if isinstance(chat_context, dict) or not gateway_ctx_text:
            try:
                from companion.runtime_prompt import build_runtime_user_prompt

                prompt = build_runtime_user_prompt(
                    chat_context if isinstance(chat_context, dict) else None,
                    user_text,
                    style_hint=extra_hint,
                )
            except Exception:
                prompt = None
        if not prompt:
            prompt = f"{user_text}\n\n请遵循回复风格：{extra_hint}"
            if gateway_ctx_text:
                prompt += f"\n\n可参考的多模态上下文（若无关可忽略）：{gateway_ctx_text}"
        try:
            from heavy_slot import heavy_section

            pieces: list[str] = []
            with heavy_section("llm"):
                for chunk in self.session.stream_generate(prompt):
                    if chunk.text:
                        pieces.append(chunk.text)
                        yield chunk.text
            self._trim_history()
        except Exception as e:  # noqa: BLE001
            print(f"[RKLLM流式推理失败] {e}")
            return


def chat_lm(user_text: str) -> str:
    risk = classify_user_text(user_text)
    if int(risk.get("level", 0) or 0) >= 3:
        return str(
            risk.get("message")
            or "我很在意你现在的安全。请先联系身边可信的人，或立刻拨打当地紧急电话。"
        )

    ctx = fetch_gateway_chat_context()
    ctx_dict = ctx if isinstance(ctx, dict) else None
    style = mood_instruction(user_text)

    if CHAT_ENGINE is not None and CHAT_ENGINE.ready:
        reply = CHAT_ENGINE.chat(
            user_text,
            chat_context=ctx_dict,
            style_hint=style,
        )
        if reply:
            return reply
    return "我在的，有什么需要我帮忙的吗？"


def chat_lm_speak(user_text: str) -> str:
    """Generate reply and speak with sentence pipeline (first sentence ASAP).

    Returns full spoken text. Safety replies are spoken as a whole.
    """
    from tts import VOICE_TTS_SENTENCE_PIPELINE, speak, speak_stream_text

    risk = classify_user_text(user_text)
    if int(risk.get("level", 0) or 0) >= 3:
        msg = str(
            risk.get("message")
            or "我很在意你现在的安全。请先联系身边可信的人，或立刻拨打当地紧急电话。"
        )
        speak(msg)
        return msg

    ctx = fetch_gateway_chat_context()
    ctx_dict = ctx if isinstance(ctx, dict) else None
    style = mood_instruction(user_text)

    if CHAT_ENGINE is not None and CHAT_ENGINE.ready and VOICE_TTS_SENTENCE_PIPELINE:
        try:
            raw_parts: list[str] = []

            def _gen():
                for piece in CHAT_ENGINE.chat_stream_pieces(
                    user_text,
                    chat_context=ctx_dict,
                    style_hint=style,
                ):
                    raw_parts.append(piece)
                    yield piece

            spoken = speak_stream_text(_gen())
            reply = strip_think_text(spoken or "".join(raw_parts))
            if reply:
                return reply
        except Exception as e:  # noqa: BLE001
            print(f"[chat_lm_speak流式失败] {e}")

    reply = chat_lm(user_text)
    speak(reply)
    return reply

