"""Symbol classification shared by data, pool and dashboard layers."""

from __future__ import annotations

import re


def raw_symbol_code(value) -> str:
    """Return the six-digit part of an A-share symbol without changing its market."""
    text = str(value or "").strip().upper()
    if not text or text in {"NAN", "NONE"}:
        return ""
    match = re.search(r"(\d{6})", text)
    return match.group(1) if match else ""


def is_beijing_stock(value) -> bool:
    """Whether a code belongs to the Beijing Stock Exchange.

    The current BSE range is 920xxx; 4xxxxx and 8xxxxx are retained as
    historical BSE ranges.  A .BJ suffix is also rejected explicitly.
    """
    text = str(value or "").strip().upper()
    code = raw_symbol_code(text)
    return (
        text.endswith(".BJ")
        or code.startswith("920")
        or code.startswith("4")
        or code.startswith("8")
    )


def filter_non_beijing_stocks(frame, code_columns=("code", "代码", "symbol")):
    """Filter a DataFrame while preserving its original index and columns."""
    if frame is None or getattr(frame, "empty", True):
        return frame
    column = next((name for name in code_columns if name in frame.columns), None)
    if column is None:
        return frame
    return frame[~frame[column].map(is_beijing_stock)].copy()
