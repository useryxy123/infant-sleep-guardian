# -*- coding: utf-8 -*-
"""Mutual exclusion for heavy on-device jobs.

Hard slots (asr, vision) exclude everything else.
llm + tts may run together so sentence-pipeline TTS can speak while the
model continues decoding on NPU.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional, Set

_LOCK = threading.Condition(threading.Lock())
_HOLDERS: Set[str] = set()


def current_heavy() -> Optional[str]:
    with _LOCK:
        if not _HOLDERS:
            return None
        return ",".join(sorted(_HOLDERS))


def _conflicts(want: str, held: Set[str]) -> bool:
    if not held:
        return False
    hard = {"asr", "vision"}
    if want in hard:
        return True  # hard job waits for any holder
    if held & hard:
        return True  # anything waits for hard jobs
    # llm and tts are compatible with each other only
    if want in ("llm", "tts") and held <= {"llm", "tts"}:
        return False
    # same name re-entry: allow via RLock-like counting? keep simple — block duplicates
    if want in held:
        return True
    return True


@contextmanager
def heavy_section(name: str, *, timeout_s: Optional[float] = None) -> Iterator[None]:
    """Acquire heavy slot ``name`` (asr|llm|vision|tts|...)."""
    deadline = None if timeout_s is None else (time.time() + float(timeout_s))
    with _LOCK:
        while _conflicts(name, _HOLDERS):
            if deadline is not None:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError(f"heavy slot busy ({current_heavy()}); wanted={name}")
                _LOCK.wait(timeout=min(0.2, remaining))
            else:
                _LOCK.wait(timeout=0.2)
        prev = set(_HOLDERS)
        _HOLDERS.add(name)
        if prev and name not in prev:
            print(f"[heavy] +{name} holders={','.join(sorted(_HOLDERS))}")
    try:
        yield
    finally:
        with _LOCK:
            _HOLDERS.discard(name)
            _LOCK.notify_all()
