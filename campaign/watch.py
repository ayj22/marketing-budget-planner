"""What you need when something goes wrong: structured logs, a reference number for every error, and timings.

Each log line is one JSON object. The last 200 are also kept in memory for the Health tab.
E-mail addresses, long numbers and secrets are masked before anything is written."""
from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import time
import traceback
import uuid
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

VERSION = "2.0.0"
HOME = str(Path(__file__).resolve().parent.parent)
RECENT: deque[dict] = deque(maxlen=200)
TIMES: dict[str, deque] = defaultdict(lambda: deque(maxlen=50))
visit: contextvars.ContextVar[str] = contextvars.ContextVar("visit", default="")

SECRET = re.compile(r"(?i)(bearer\s+|sk-|key[=:]\s*|token[=:]\s*|password[=:]\s*)[^\s,;'\"]+")
EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
LONG_NUMBER = re.compile(r"\d{7,}")

_log = logging.getLogger("app")
if not _log.handlers:
    _out = logging.StreamHandler(sys.stderr)
    _out.setFormatter(logging.Formatter("%(message)s"))
    _log.addHandler(_out)
    _log.setLevel(logging.INFO)
    _log.propagate = False


def clean(value: object, longest: int = 300) -> object:
    """Masks private values and removes line breaks, so a log line cannot be forged or leak a person's data."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = LONG_NUMBER.sub("***", EMAIL.sub("***", SECRET.sub(r"\1***", str(value))))
    return "".join(ch if ch.isprintable() else " " for ch in text)[:longest]


def event(name: str, level: str = "info", **fields: object) -> dict:
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "level": level, "event": name, "version": VERSION,
             **({"visit": visit.get()} if visit.get() else {}), **{k: clean(v) for k, v in fields.items()}}
    RECENT.append(entry)
    _log.log(getattr(logging, level.upper(), logging.INFO), json.dumps(entry, ensure_ascii=False))
    return entry


def _where(exc: BaseException) -> str:
    """The steps through our own files, newest last: enough to find the line, without any data."""
    ours = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(exc.__traceback__)
            if f.filename.startswith(HOME) and "site-packages" not in f.filename]
    return " > ".join(ours[-6:])


def problem(place: str, exc: BaseException) -> str:
    """Logs an unexpected error and returns the reference number to show the person."""
    reference = "R-" + uuid.uuid4().hex[:6].upper()
    event("error", "error", place=place, reference=reference, kind=type(exc).__name__, message=str(exc)[:200], steps=_where(exc))
    return reference


@contextmanager
def timed(step: str):
    """Measures one step. The Health tab shows the usual and the slowest time."""
    start = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - start) * 1000
        TIMES[step].append(ms)
        if ms > 1000:
            event("slow step", step=step, ms=round(ms))


def speeds() -> list[dict]:
    """Usual and slowest time of every step, slowest first."""
    rows = [{"step": k, "usual": sorted(v)[len(v) // 2], "slowest": max(v), "times": len(v)} for k, v in list(TIMES.items()) if v]
    return sorted(rows, key=lambda r: -r["slowest"])
