"""The frame around every page: title, settings, your data, the assistant, the Health tab, and errors that never leave a blank page."""
from __future__ import annotations

import os
import secrets
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import streamlit as st

from . import chat, claims, health, intake, look, watch
from .decide import about, signed
from .explain import SHELL, md
from .intake import Clean, Column, DataError
from .llm import ModelError, OpenAIModel

ROOT = Path(__file__).resolve().parent.parent
MODEL = "gpt-6-luna"
PER_VISIT = 30                     # questions sent to the model in one visit


@dataclass(frozen=True)
class App:
    """What is special about one app. Everything else is shared."""
    name: str
    icon: str
    lead: str
    problem: str
    notes: dict
    about: dict                    # answers on the app itself: data, method, accuracy, limits, tools, start
    columns: tuple = ()            # what its file needs
    clean: Callable = None         # frame -> Clean: this app's own checks on a file
    at_least: int = 1
    extra: str = ""                # what other columns are used for
    asks: tuple = chat.ASKS
    rows_are: str = "CSV"          # what a row of the file is, when the app takes two files


@dataclass
class Data:
    frame: pd.DataFrame
    remarks: list = field(default_factory=list)
    sample: bool = True
    name: str = "Generated sample data"
    key: str = "sample"            # tells one data set from another without comparing every row


def scorecard() -> list[tuple[str, str]]:
    """The measures and results in evals/SCORECARD.md, so a figure on the page can never differ from the score."""
    path = ROOT / "evals" / "SCORECARD.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text[text.find("\n|") + 1:].split("\n\n")[0].splitlines() if "\n|" in text else []          # the first table only
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines if not line.startswith("|-")]
    return [(c[0], c[1]) for c in cells[1:] if len(c) >= 2]


def accuracy(on: str) -> str:
    """The scorecard in one sentence."""
    return f"{on} " + "; ".join(f"{name[0].lower() + name[1:]}: {value}" for name, value in scorecard()) + ". Real data will be harder."


def load_env() -> None:
    """Settings from .env, without printing or overwriting anything."""
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def begin(app: App) -> None:
    """The first call of every page."""
    load_env()
    st.set_page_config(page_title=app.name, page_icon=f":material/{app.icon}:", layout="wide", initial_sidebar_state="auto")
    first = "visit" not in st.session_state
    watch.visit.set(st.session_state.setdefault("visit", secrets.token_hex(3)))
    if first:
        watch.event("opened", app=app.name)
    look.style()
    look.head(app.name, app.lead, app.problem)


def failed(place: str, exc: Exception) -> None:
    reference = watch.problem(place, exc)
    st.error(f"This part could not be shown. The rest of the app still works.\n\nReference **{reference}**. Look it up on the tab “Your data”, under “Is the app working?”.", icon=":material/error:")


@contextmanager
def part(place: str):
    """An unexpected error in one part becomes a short message with a reference number, and the rest keeps working."""
    try:
        with watch.timed(place):
            yield
    except DataError as exc:
        st.warning(look.md(str(exc)), icon=":material/error:")
    except Exception as exc:       # Streamlit's own stop and rerun signals are not caught here
        failed(place, exc)


# ---------- your data ----------

@st.cache_data(show_spinner="Reading your file…", max_entries=2, scope="session")
def _read(raw: bytes, _app: App, name: str) -> Clean:
    first = intake.read(raw)
    done = _app.clean(first.frame)
    return Clean(done.frame, [*first.remarks, *done.remarks])


def data(app: App, sample: Callable[[], pd.DataFrame]) -> Data | None:
    """The file sent on the tab “Your data”, or the sample. None when the file cannot be used: the reason is shown."""
    sent = st.session_state.get("upload")
    if sent is None:
        return Data(sample())
    try:
        with watch.timed("Read the file"):
            done = _read(sent.getvalue(), app, app.name)
    except DataError as exc:
        watch.event("file refused", "warning", reason=str(exc))
        refuse(str(exc))
        return None
    if st.session_state.get("last-file") != sent.file_id:
        st.session_state["last-file"] = sent.file_id
        watch.event("file read", rows=len(done.frame), columns=len(done.frame.columns), remarks=len(done.remarks))      # never its name or its values
    return Data(done.frame, done.remarks, False, sent.name, sent.file_id)


def each(d: Data, usual: int) -> int:
    """How many real ones a row stands for: a sample of a large shop is small enough for a page, and its totals still have the shop's size."""
    return int(st.number_input("Each row stands for", 1, 100_000, usual if d.sample else 1, key=f"each-{d.sample}",
                               help=md(("How many real messages, visits or customers one row of the data stands for.", "Large shops analyse a sample. The totals must still show the size of the whole shop.",
                                        "Leave it at 1 when your file holds everything."))))


def kept(work: Callable, note: str) -> Callable:
    """Keeps the results of `work(frame, …)` for each data set and setting, in this visit only."""
    @st.cache_data(show_spinner=note, max_entries=6, scope="session")
    def result(_frame, key, name, *args):
        return work(_frame, *args)
    return lambda d, *args: result(d.frame, d.key, f"{work.__module__}.{work.__qualname__}", *args)


def refuse(why: str) -> None:
    st.error(f"**This file cannot be used yet.** {look.md(why)}\n\nRepair it and send it again in the side bar. No figures are shown until then.", icon=":material/error:")


def upload_field(label: str, key: str, types: Sequence[str] = ("csv", "txt", "tsv")) -> None:
    st.file_uploader(label, type=list(types), key=key, help="It is read into memory for this visit only and is never saved.")


def data_tab(app: App, d: Data | None, tab, more: Callable[[], None] | None = None, second: tuple | None = None) -> None:
    """What a file needs and what was checked. The upload fields stand in the side bar and are always drawn, so they keep their files.

    `second` is a further file an app can take: (label, key), and its file types when it is no CSV."""
    for field in [("Your data (CSV)" if not second else f"Your {app.rows_are}", "upload"), *([second] if second else [])]:
        with st.sidebar:
            upload_field(*field)
    if not tab.open:
        return
    if d is not None:
        st.header("What was checked", help=md(SHELL["What was checked"]), anchor=False)
        st.markdown(f"**{look.md(d.name)}**: {len(d.frame):,} rows are used.")
        if d.remarks:
            look.html(look.bullets(d.remarks))
        else:
            st.caption("Nothing had to be changed or left out." if not d.sample else "It is generated with known answers, so the method can be checked. It is not a real business.")
    if more:
        more()
    st.header("What your file needs", help=md(SHELL["What your file needs"]), anchor=False)
    kinds = {"text": "Text", "number": "Number", "whole": "Whole number", "date": "Date", "yesno": "Yes or no", "choice": "One of a list"}
    look.table(("Column", "What it holds", "Kind"), [
        [f"<b>{look.e(c.name)}</b>" + ("" if c.needed else " <small>(optional)</small>"), look.e(c.what) + (f" <small>One of: {look.e(', '.join(c.options))}.</small>" if c.options else ""), kinds[c.kind]] for c in app.columns])
    st.caption(look.md(f"{app.extra} At least {app.at_least:,} rows. Capital letters, dollar signs, commas and any usual encoding are fine.".strip()))
    if d is not None and d.sample:
        few = d.frame[[c for c in d.frame.columns if app.extra or c in {x.name for x in app.columns}]]
        st.download_button("Download the sample as a file", lambda: intake.to_csv(few), "sample.csv", "text/csv", icon=":material/download:")


# ---------- the assistant ----------

@st.cache_resource(show_spinner=False)
def _model(key_end: str, base: str, name: str) -> OpenAIModel:
    """One connection for everyone, so its time limit, pause and daily cap hold for the whole app."""
    return OpenAIModel(name)


def model_name() -> str:
    return next((os.environ[k] for k in ("AGENTS_MODEL", "CAMPAIGN_MODEL", "ANALYST_MODEL", "ROI_MODEL", "SEQUELAGENT_MODEL", "OPENAI_MODEL") if os.environ.get(k)), MODEL)


def model() -> OpenAIModel | None:
    """None without a key, or when the settings are wrong. The Health tab says which."""
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        return _model(os.environ["OPENAI_API_KEY"][-6:], os.environ.get("OPENAI_BASE_URL", ""), model_name())
    except ModelError as exc:
        watch.event("model settings", "error", place="Assistant", reference="", kind="ModelError", message=str(exc), steps="")
        return None


def page(app: App, d: Data | None, solved, figures: dict, facts: Sequence, own: Sequence = (), items: Sequence = ()) -> chat.Page:
    return chat.Page(app.name, app.problem, app.about, app.notes, {k: str(v) for k, v in figures.items()}, list(facts), solved, d is None or d.sample, own, items, app.asks, model() is not None)


def _reply(question: str, page: chat.Page) -> None:
    question = question.strip()
    if not question:
        return
    talk = st.session_state.setdefault("talk", [])
    connected, sent = model(), st.session_state.get("asked", 0)
    ask = connected.ask_json if connected and sent < PER_VISIT else None
    st.session_state["asked"] = sent + bool(ask)
    answer = chat.reply(question, page, ask, [(q, a.text) for q, a in talk])
    watch.event("question", answered=answer.known, source=answer.source, facts=len(answer.facts))       # never the question itself
    talk.append((question, answer))
    del talk[:-20]


@st.dialog(f"Ask {chat.BOT}", position="right", width="medium", icon=":material/forum:")
def drawer(page: chat.Page) -> None:
    st.caption("Answers are written by the OpenAI API from the figures on this page, and checked against them." if page.connected else
               "Answered by fixed rules from the figures on this page. Nothing is sent anywhere.")
    talk = st.session_state.setdefault("talk", [])
    with st.container(height=430 if talk else "content", border=False, autoscroll=bool(talk)):
        if not talk:
            st.markdown(chat.welcome(page))
        for question, answer in talk:
            st.chat_message("user").markdown(look.md(question))
            with st.chat_message("assistant", avatar=":material/support_agent:"):
                st.markdown(look.md(answer.text))
                if answer.facts and answer.source == "model":
                    with st.expander(f"Based on {len(answer.facts)} fact{'s' * (len(answer.facts) > 1)}"):
                        for f in answer.facts:
                            st.markdown("- " + look.md(f.text))
    with st.container(horizontal=True, gap="small"):
        for i, hint in enumerate(page.asks):
            st.button(hint, key=f"hint-{i}", on_click=_reply, args=(hint, page))
    with st.form("ask-form", clear_on_submit=True, border=False), st.container(horizontal=True, gap="small", vertical_alignment="bottom"):
        st.text_input("Your question", key="question", max_chars=300, placeholder="Type a question", label_visibility="collapsed")
        st.form_submit_button("Ask", type="primary", on_click=lambda: _reply(st.session_state["question"], page))


def ask_button(slot, page: chat.Page) -> None:
    with slot, st.container(key="ask"):
        if st.button(f"Ask {chat.BOT}", icon=":material/forum:", key="ask-open"):
            drawer(page)


# ---------- the brief, the Health tab and the foot ----------

def story(happened: str, quote: str, means: str, learn: str, solved, sample: bool = True) -> None:
    """The use case in four steps: what happened, what the data shows, what to do, and what it teaches."""
    if not sample:                                                # the story belongs to the made-up company, not to the reader's file
        happened, quote = "You sent your own data, so the figures below are yours.", "What should we do about it?"
    if solved is None:
        advice = "<p>There is nothing to decide right now.</p>"
    else:
        b = solved.best
        result = "No other choice is expected to do better." if solved.nothing else f"Expected: <b>{signed(b.mean)}</b> {look.e(solved.decision.period)}, likely between {about(b.low)} and {about(b.high)}."
        advice = f"<p>{look.e(solved.decision.question)}</p><p>{look.tag(solved.verdict, 'ok' if solved.verdict == 'Act now' else 'warn')} <b>{look.e(b.choice.name)}</b></p><p>{result}</p><p><b>Strongest reason not to:</b> {look.e(solved.against)}</p>"
    steps = (("What happened", f'<p>{look.e(happened)}</p><p class="say">{look.e(quote)}</p>'), ("What the data shows", f"<p>{look.e(means)}</p>"), ("What to do", advice),
             ("What this teaches", f"<p>{look.e(learn)}</p><p>Open the tab <b>Decide</b> to compare every choice, change a number and record your own decision.</p>"))
    look.html("".join(f"<div><i>{n}</i><div><h3>{name}</h3>{body}</div></div>" for n, (name, body) in enumerate(steps, 1)), "story")


def brief(facts: Sequence, items: Sequence[str] = ()) -> None:
    """A short text from the facts. With a key a language model may write it, and each sentence is checked."""
    known = claims.as_facts(facts)
    key = tuple(f.text for f in known)
    connected = model()
    if connected and st.button("Write it with the OpenAI API", icon=":material/edit_note:", key="write-brief"):
        try:
            with st.spinner("Writing and checking…"):
                st.session_state["brief"] = (key, claims.brief(connected, known, items))
        except ModelError as exc:
            st.warning(str(exc))
    saved = st.session_state.get("brief")
    out = saved[1] if saved and saved[0] == key else claims.brief(None, known)
    st.markdown(f"**{look.md(out['headline'])}**\n" + "\n".join(f"- {look.md(p)}" for p in out["points"]))
    st.caption("Written by the model. Every sentence was checked against the facts it names." if out["source"] == "model"
               else "Built from the figures on this page." + ("" if connected else " With an OpenAI key, a language model can phrase it."))


def seen() -> list[dict]:
    """The events of this visit. Other visitors' events are never shown."""
    mine = st.session_state.get("visit", "")
    return [x for x in list(watch.RECENT) if x.get("visit") == mine]


def trouble() -> bool:
    """The part opens by itself when something went wrong in this visit."""
    return any(x.get("level") == "error" for x in seen())


def health_tab(d: Data | None, method: Callable[[], tuple[bool, str]] | None) -> None:
    connected = model()
    assistant = f"Connected to {model_name()}. Built-in rules take over when it fails" if connected else "Built-in rules answer. Set OPENAI_API_KEY to connect a language model"
    wrong = "A key is set, but the settings of the language model are wrong" if os.environ.get("OPENAI_API_KEY") and not connected else ""
    about = f"{d.name}: {len(d.frame):,} rows" if d is not None else "The file could not be used. The sample data is still there"
    health.draw(health.checks(method, about, d.remarks if d is not None else [], assistant, wrong, seen()), seen())


def foot(app: App, d: Data | None) -> None:
    st.html(f'<div class="foot">{look.e(app.name)}, version {watch.VERSION}. '
            + ("Generated sample data. It uses no employer’s data or code." if d is None or d.sample else "Your own data, kept in memory for this visit only.") + "</div>")


__all__ = ["App", "Column", "Data", "DataError", "ask_button", "begin", "brief", "data", "data_tab", "foot", "health_tab", "model", "model_name", "page", "part", "refuse"]
