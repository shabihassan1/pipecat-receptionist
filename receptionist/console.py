"""Printing to a Windows console, file or pipe without crashing on Unicode."""

from __future__ import annotations

import sys


def use_utf8_output() -> None:
    """Write stdout and stderr as UTF-8.

    On Windows, output redirected to a file or pipe defaults to the ANSI code
    page (cp1252), which has no character for, say, a non-breaking hyphen
    (U+2011). Groq models write them, and Pipecat's runner prints
    a Unicode banner, so printing either would raise UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None)
        if encoding and encoding.lower() != "utf-8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
