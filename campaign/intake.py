"""Reads a CSV the way people really send them, and says in words what is wrong with it, with row numbers.

Accepts any usual encoding and separator, capital letters in column names, "$1,200.50" and a file that was sent twice.
Nothing is guessed in silence: whatever is left out or changed is listed in the remarks."""
from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

PERSONAL = re.compile(r"e_?mail|phone|mobile_number|(first|last|full|customer|user)_?name|address|birth|^dob$|ssn|passport|card_?number|^ip(_|$)")
YES = {"yes": 1, "y": 1, "true": 1, "t": 1, "1": 1, "1.0": 1, "no": 0, "n": 0, "false": 0, "f": 0, "0": 0, "0.0": 0}
EARLIEST = "2000-01-01"


class DataError(ValueError):
    """What is wrong with the data, said for the person who sent it."""


@dataclass(frozen=True)
class Column:
    name: str
    kind: str = "text"                          # text, number, whole, date, yesno or choice
    what: str = ""                              # what it holds, in words
    least: float | None = 0.0
    most: float | None = None
    options: tuple = ()                         # the allowed values of a choice
    words: dict = field(default_factory=dict)   # other spellings of a value -> the one used here
    other: tuple = ()                           # other usual names of this column
    needed: bool = True
    empty: bool = False                         # may have empty cells


@dataclass
class Clean:
    frame: pd.DataFrame
    remarks: list[str]                          # what was changed or left out, in words


def name_of(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def many(n: float, word: str) -> str:
    """1 order, 2 orders"""
    return f"{n:,.0f} {word}{'' if n == 1 else 's'}"


def listed(items: Sequence, most: int = 5) -> str:
    """5, 9 and 12"""
    shown = [f"{i:,}" if isinstance(i, (int, np.integer)) else str(i) for i in list(items)[:most]]
    if len(items) > most:
        return ", ".join(shown) + f" and {len(items) - most:,} more"
    return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1] if shown else "none"


def rows(mask: np.ndarray | pd.Series, frame: pd.DataFrame) -> str:
    """The rows as a spreadsheet numbers them: the first line holds the names, so the first record is row 2."""
    where = np.flatnonzero(np.asarray(mask))
    index = frame.index.to_numpy()
    counted = [int(index[i]) + 2 if np.issubdtype(index.dtype, np.integer) else int(i) + 2 for i in where[:2000]]
    return ("row " if len(where) == 1 else "rows ") + (listed(counted) if len(where) <= 2000 else listed(counted[:5]) + f" and {len(where) - 5:,} more")


def _decode(raw: bytes) -> tuple[str, str]:
    if raw[:4] in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0"):
        raise DataError("This is an Excel file. Open it, choose Save as, and pick CSV.")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace"), ""
    if raw[:400].count(b"\x00") > 0.3 * len(raw[:400]):                  # UTF-16 without its mark
        return raw.decode("utf-16-le" if raw[1:2] == b"\x00" else "utf-16-be", errors="replace"), ""
    if b"\x00" in raw[:4000]:
        raise DataError("This is not a text file. Send a CSV.")
    try:
        return raw.decode("utf-8-sig"), ""
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), "The file uses Windows letters. It was read that way."


def read(raw: bytes) -> Clean:
    """Every cell as text. `tidy` turns the text into values."""
    text, remark = _decode(raw)
    first = next((line for line in text.splitlines() if line.strip()), "")
    if not first:
        raise DataError("The file is empty.")
    outside = re.sub(r'"[^"]*"', "", first)
    sep = max((",", ";", "\t", "|"), key=outside.count)
    try:
        lines = list(csv.reader(io.StringIO(text, newline=""), delimiter=sep))
    except csv.Error as exc:
        raise DataError("The file could not be read as a CSV. A quote may be missing.") from exc
    top = next(i for i, line in enumerate(lines) if any(c.strip() for c in line))
    names = [n.strip() for n in lines[top]]
    while names and not names[-1]:
        names.pop()
    short = [name_of(n) for n in names]
    twice = sorted({n for n in short if n and short.count(n) > 1})
    if twice:
        raise DataError(f"The column {listed(twice)} is in the file more than once. Keep one.")
    width, body, at = len(names), [], []
    for i, line in enumerate(lines[top + 1:], top + 1):
        if len(line) > width and any(c.strip() for c in line[width:]):
            raise DataError(f"Row {i + 1:,} has more cells than there are column names. A comma inside a value needs quotes around the value.")
        if any(c.strip() for c in line):                                 # empty lines are skipped, but still counted
            body.append((line + [""] * width)[:width])
            at.append(i - 1)
    frame = pd.DataFrame(body, columns=[n or f"column {k + 1}" for k, n in enumerate(names)], index=at, dtype=object)
    return Clean(frame, [remark] if remark else [])


# ---------- one column at a time ----------

def _text(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("").str.strip()


def number(s: pd.Series) -> pd.Series:
    """Numbers as people write them: $1,200.50, (30), 40%, 12,5. What cannot be read becomes empty."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = _text(s).str.replace(r"[\s$€£]|USD|usd", "", regex=True).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    share = t.str.endswith("%")
    t = t.str.rstrip("%")
    comma = t.str.match(r"^-?\d+(\.\d{3})*,\d{1,2}$")                 # a decimal comma: 12,5 or 1.200,50
    if comma.any():
        t = t.where(~comma, t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    grouped = t.str.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
    t = t.where(~grouped, t.str.replace(",", "", regex=False))
    out = pd.to_numeric(t, errors="coerce").astype(float)
    return out.where(~share, out / 100)


def dates(s: pd.Series) -> tuple[pd.Series, str]:
    """Dates and times as UTC, with a remark when the order of day and month had to be chosen."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return (s if s.dt.tz is not None else s.dt.tz_localize("UTC")).dt.tz_convert("UTC"), ""
    t = _text(s)
    split = t.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
    first, second = (pd.to_numeric(split[i], errors="coerce") for i in (0, 1))
    if first.notna().any():
        day_first = bool((first > 12).any())
        if day_first and bool((second > 12).any()):
            return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]"), ""
        word = "" if day_first or (second > 12).any() else "Dates such as 03/04 were read as month, then day."
        return pd.to_datetime(t, errors="coerce", utc=True, dayfirst=day_first, format="mixed"), word
    return pd.to_datetime(t, errors="coerce", utc=True, format="ISO8601"), ""


def _choice(s: pd.Series, c: Column) -> pd.Series:
    known = {name_of(o): o for o in c.options} | {name_of(k): v for k, v in c.words.items()}
    return s.map({v: known.get(name_of(v)) for v in pd.unique(s)})


def _refuse(c: Column, bad: np.ndarray, frame: pd.DataFrame, why: str) -> None:
    n = int(bad.sum())
    example = str(frame[c.name][np.asarray(bad)].iloc[0])[:40]
    raise DataError(f"Column {c.name}: {n:,} value{'s' * (n > 1)} {why} ({rows(bad, frame)}, for example “{example}”).")


def _convert(frame: pd.DataFrame, c: Column, remarks: list[str]) -> pd.Series:
    s = frame[c.name]
    blank = s.isna().to_numpy() if not pd.api.types.is_string_dtype(s) and s.dtype != object else (_text(s) == "").to_numpy()
    if blank.any() and not c.empty:
        n = int(blank.sum())
        raise DataError(f"Column {c.name}: {n:,} empty cell{'s' * (n > 1)} ({rows(blank, frame)}).")
    if c.kind == "text":
        return _text(s)
    if c.kind == "choice":
        out = _choice(s, c)
        bad = (out.isna().to_numpy()) & ~blank
        if bad.any():
            found = s[bad].astype(str).value_counts()
            raise DataError(f"Column {c.name}: {listed([f'“{str(v)[:30]}”' for v in found.index], 3)} {'is' if len(found) == 1 else 'are'} not known ({rows(bad, frame)}). "
                            f"It must be one of {', '.join(c.options)}.")
        return out.where(~blank, "")
    if c.kind == "yesno":
        out = _text(s).str.lower().map(YES)
        bad = out.isna().to_numpy() & ~blank
        if bad.any():
            _refuse(c, bad, frame, f"{'is' if bad.sum() == 1 else 'are'} not yes or no")
        return out.astype("Float64") if blank.any() else out.astype(int)
    if c.kind == "date":
        out, remark = dates(s)
        bad = out.isna().to_numpy() & ~blank
        if bad.any():
            _refuse(c, bad, frame, f"{'is' if bad.sum() == 1 else 'are'} not a date. Write dates like 2026-03-31")
        if remark:
            remarks.append(remark)
        odd = ((out < pd.Timestamp(EARLIEST, tz="UTC")) | (out > pd.Timestamp(datetime.now(timezone.utc) + timedelta(days=1)))).fillna(False).to_numpy()
        if odd.any():
            _refuse(c, odd, frame, f"{'lies' if odd.sum() == 1 else 'lie'} before the year 2000 or in the future")
        return out
    out = number(s)
    bad = ~np.isfinite(out.to_numpy(dtype=float)) & ~blank
    if bad.any():
        _refuse(c, bad, frame, f"{'is' if bad.sum() == 1 else 'are'} not a number")
    low = (out < c.least).fillna(False).to_numpy() if c.least is not None else np.zeros(len(out), dtype=bool)
    if low.any():
        _refuse(c, low, frame, ("is " if low.sum() == 1 else "are ") + ("below zero" if c.least == 0 else f"below {c.least:g}"))
    high = (out > c.most).fillna(False).to_numpy() if c.most is not None else np.zeros(len(out), dtype=bool)
    if high.any():
        _refuse(c, high, frame, f"{'is' if high.sum() == 1 else 'are'} above {c.most:g}")
    if c.kind == "whole":
        part = (out.notna() & (out != out.round())).to_numpy()
        if part.any():
            _refuse(c, part, frame, f"{'is' if part.sum() == 1 else 'are'} not a whole number")
        return out.astype(int) if not blank.any() else out
    return out


def tidy(frame: pd.DataFrame, columns: Sequence[Column], unique: Sequence[str] = (), at_least: int = 1, extras: bool = False) -> Clean:
    """Checked values under the names this app uses, or a DataError that says what to repair and where.

    `unique` names the columns that identify a record. `extras` keeps other columns too, except personal ones."""
    remarks: list[str] = []
    names = {c: name_of(c) for c in frame.columns}
    known = {name_of(n): c.name for c in columns for n in (c.name, *c.other)}
    taken: dict[str, str] = {}
    for given, short in names.items():
        mine = known.get(short)
        if mine and (mine not in taken or short == mine):
            taken[mine] = given
    missing = [c.name for c in columns if c.needed and c.name not in taken]
    if missing:
        raise DataError(f"Missing columns: {', '.join(missing)}." + (f" The file has {listed([str(c) for c in frame.columns], 12)}." if len(frame.columns) else ""))
    other = [c for c in frame.columns if c not in taken.values()]
    private = [str(c) for c in other if PERSONAL.search(names[c])]
    if private:
        remarks.append(f"Left out, because it can identify a person: {listed(private)}.")
    kept = [c for c in other if str(c) not in private] if extras else []
    out = frame[[*taken.values(), *kept]].rename(columns={**{v: k for k, v in taken.items()}, **{c: names[c] for c in kept}})
    empty = np.logical_and.reduce([(_text(out[c]) == "").to_numpy() if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]) else out[c].isna().to_numpy() for c in out.columns]) if len(out) else np.array([], dtype=bool)
    if empty.any():
        out = out[~empty]
    if len(out) < at_least:
        raise DataError(f"At least {at_least:,} rows are needed; this has {len(out):,}.")
    for c in columns:
        if c.name in out:
            out[c.name] = _convert(out, c, remarks)
    if unique:
        again = out.duplicated().to_numpy()
        if again.any():
            n = int(again.sum())
            out = out[~again]
            remarks.append(f"{n:,} row{' was' if n == 1 else 's were'} in the file more than once. Each is counted once.")
        clash = out.duplicated(list(unique), keep=False).to_numpy()
        if clash.any():
            raise DataError(f"The same {' and '.join(unique)} stands in several rows with different values ({rows(clash, out)}). Each may appear once.")
        if len(out) < at_least:
            raise DataError(f"At least {at_least:,} different rows are needed; this has {len(out):,}.")
    return Clean(out.reset_index(drop=True), remarks)


def as_text(value):
    """Text that a spreadsheet would run as a formula is prefixed, so it is shown as text."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def to_csv(frame: pd.DataFrame) -> str:
    return frame.rename(columns=as_text).map(as_text).to_csv(index=False)
