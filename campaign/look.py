"""Shared pieces of the page: the title, figure cards, tables, tags and legends. Colours are in .streamlit/config.toml."""
from __future__ import annotations

from collections.abc import Sequence
from html import escape as e
from pathlib import Path

import streamlit as st

CSS = Path(__file__).with_name("look.css").read_text(encoding="utf-8")


def style() -> None:
    st.html(f"<style>{CSS}</style>")


def md(text: object) -> str:
    """Text from data, a person or a model is never rendered as a link, an image or a formula."""
    return "".join("\\" + ch if ch in "\\`*_[]<>#|$~:" else ch for ch in str(text))


def html(body: str, extra: str = "") -> None:
    st.html(f'<div class="x {extra}">{body}</div>')


def tag(text: str, tone: str = "") -> str:
    return f'<span class="tag {tone}">{e(text)}</span>'


def head(title: str, lead: str, problem: str = "") -> None:
    st.html(f'<div class="head"><h1>{e(title)}</h1><p>{e(lead)}</p>{f"<p><b>Business problem:</b> {e(problem)}</p>" if problem else ""}</div>')


def phone() -> bool:
    """Phones get one section open at a time instead of one very long page."""
    try:
        return "Mobi" in (st.context.headers.get("User-Agent") or "")
    except Exception:              # no browser, as in a test
        return False


def cards(items: Sequence[tuple[str, str, str]], tip, key: str = "") -> None:
    """Figure cards: (label, value, small text). `tip` gives the “i” note of a label. A second row of cards needs its own `key`."""
    with st.container(key=f"figures{key and '-'}{key}"):
        for column, (label, value, small) in zip(st.columns(len(items), gap="small"), items):
            column.metric(label, md(value), md(small) if small else None, delta_color="off", delta_arrow="off", help=tip(label), border=True)


def pair(name: str, widths: Sequence[float] = (1, 1)):
    """Two parts side by side. On a tablet they stand above each other, because half a tablet is too narrow for a table."""
    with st.container(key=f"wide-{name}"):
        return st.columns(widths, gap="medium")


def table(columns: Sequence[str], rows: Sequence[Sequence[str]], numeric: Sequence[int] = ()) -> None:
    """A small table. Cells are ready-made HTML: every caller escapes its own text. On a phone each row becomes a card."""
    kind = lambda i: ' class="n"' if i in numeric else ""
    top = "".join(f"<th{kind(i)}>{e(c)}</th>" for i, c in enumerate(columns))
    body = "".join("<tr>" + "".join(f'<td{kind(i)}{label(columns[i]) if i else ""}>{cell}</td>' for i, cell in enumerate(row)) + "</tr>" for row in rows)
    html(f'<div class="scroll"><table><tr>{top}</tr>{body}</table></div>', "stack")


def label(name: str) -> str:
    return f' data-label="{e(name)}{"" if name.endswith("?") else ":"}"' if name else ""


def legend(*items: tuple[str, str]) -> None:
    """What each colour means. It wraps on a phone, which a chart's own legend does not."""
    html('<div class="legend">' + "".join(f'<span><i style="background:{colour}"></i>{e(name)}</span>' for name, colour in items) + "</div>")


def bullets(items: Sequence[str]) -> str:
    return "<ul>" + "".join(f"<li>{e(i)}</li>" for i in items) + "</ul>"
