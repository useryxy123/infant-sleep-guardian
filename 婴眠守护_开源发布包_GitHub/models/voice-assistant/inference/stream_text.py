from __future__ import annotations

import re
from collections.abc import Iterable


class StreamThinkFilter:
    """Strip <think> blocks while preserving state across streamed pieces."""

    _OPEN = re.compile(r"<\s*think\b[^>]*>", re.I)
    _CLOSE = re.compile(r"<\s*/\s*think\s*>", re.I)

    def __init__(self) -> None:
        self.inside = False
        self._hold = ""

    def feed(self, piece: str) -> str:
        if not piece:
            return ""
        text = self._hold + piece
        self._hold = ""
        visible: list[str] = []
        index = 0
        while index < len(text):
            if not self.inside:
                match = self._OPEN.search(text, index)
                if not match:
                    tail = text[index:]
                    marker = tail.rfind("<")
                    if marker >= 0 and "</" not in tail[marker:] and ">" not in tail[marker:]:
                        visible.append(tail[:marker])
                        self._hold = tail[marker:]
                    else:
                        visible.append(tail)
                    break
                visible.append(text[index : match.start()])
                self.inside = True
                index = match.end()
            else:
                match = self._CLOSE.search(text, index)
                if not match:
                    tail = text[index:]
                    marker = tail.rfind("<")
                    if marker >= 0:
                        self._hold = tail[marker:]
                    break
                self.inside = False
                index = match.end()
        return "".join(visible)

    def flush_visible(self) -> str:
        if self.inside:
            self._hold = ""
            return ""
        visible = self._hold
        self._hold = ""
        return visible


def filter_stream_think(pieces: Iterable[str]) -> str:
    filt = StreamThinkFilter()
    visible = [filt.feed(piece) for piece in pieces if piece]
    visible.append(filt.flush_visible())
    return "".join(visible)
