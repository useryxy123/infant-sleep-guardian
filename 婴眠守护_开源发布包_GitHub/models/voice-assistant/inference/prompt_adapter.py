# -*- coding: utf-8 -*-
"""MAIN PATH — thin adapter: always use companion.runtime_prompt (single source).

No second copy of rendering rules here. If companion is missing on the board,
fail clearly so the deploy layout is fixed instead of drifting two prompt trees.
"""
from __future__ import annotations


def build_prompt_text_from_chat_context(ctx: dict | None, user_text: str = "") -> str:
    from companion.runtime_prompt import (
        build_prompt_text_from_chat_context as _build_ctx,
    )

    return _build_ctx(ctx if isinstance(ctx, dict) else None, user_text)


def build_runtime_user_prompt(
    ctx: dict | None,
    user_text: str,
    style_hint: str = "",
) -> str:
    from companion.runtime_prompt import build_runtime_user_prompt as _build

    return _build(
        ctx if isinstance(ctx, dict) else None,
        user_text,
        style_hint=style_hint,
    )
