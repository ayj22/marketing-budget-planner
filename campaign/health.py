"""Checks the app runs on itself, with questions whose answers are known, so a fault is seen before a person has to report it."""
from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape as e

import streamlit as st

from . import claims, decide, intake, look, watch
from .explain import SHELL, md

SLOW_MS, MUCH_MB = 3000, 900       # small servers have about 1 GB


@dataclass(frozen=True)
class State:
    name: str
    ok: bool
    found: str
    fix: str = ""


# the order in which to look when a figure seems wrong: (step, why, where)
GUIDE = (
    ("Read the label and the range first", "A wide range or the word Weak is not a fault. It says how much is known.", "Decide"),
    ("Read what was checked in your file", "A doubled file, a second spelling or a wrong date explains most odd figures. Each remark names the rows.", "Your data"),
    ("Compare one figure with your own report", "Pick one you can count by hand. If it differs, the file is not what you think it is.", "Explore the data"),
    ("Look at the numbers marked Weak", "They are assumptions. Put in your own and see whether the answer changes.", "Decide"),
    ("Search for the reference number", "Every error has one. It leads to the place in the code and the steps before it.", "Health"),
    ("Make it happen again in a test", "Write a test that fails for this reason, then repair the code until it passes. The fault cannot come back unseen.", "tests/"),
)


def memory_mb() -> float | None:
    """Most memory used so far. Not available on Windows."""
    try:
        import resource
    except ImportError:
        return None
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return used / (1e6 if sys.platform == "darwin" else 1e3)


def engine() -> State:
    """One unit earns $100 and acting costs $50, so acting is worth about $50 and stops paying below half a unit."""
    x = decide.solve(decide.Decision("self-check", "Act?", "", "", "", "", [decide.Input("x", "Units", 0.0, 1.0, 2.0, "decimal", floor=-9)],
                                     [decide.Choice("keep", "Wait", lambda d: 0.0), decide.Choice("act", "Act", lambda d: 100 * d.x - 50)]))
    flip = x.drivers[0].flip
    ok = x.best.choice.key == "act" and abs(x.best.mean - 50) < 6 and flip is not None and 0.35 <= flip.value <= 0.5
    return State("The decision engine is right", ok, f"A choice worth $50 was valued at ${x.best.mean:.0f}", "Do not use the suggestions. Run the tests to find the change that caused this.")


def reader() -> State:
    """A deliberately untidy file must give the same values as a tidy one."""
    raw = "Name;Amount;Email\nA;$1,200.50;a@b.example\n;;\nB;12,5;c@d.example\nB;12,5;c@d.example\n".encode("utf-16")
    try:
        got = intake.tidy(intake.read(raw).frame, [intake.Column("name"), intake.Column("amount", "number")], ("name",)).frame
        ok = got["amount"].tolist() == [1200.5, 12.5] and list(got.columns) == ["name", "amount"]
    except intake.DataError:
        ok = False
    return State("Untidy files are read right", ok, "A test file with dollar signs, a doubled row and an e-mail column was read" + ("" if ok else " wrongly"), "Do not send files until this is repaired.")


def checker() -> State:
    """Text that says more than its facts must be refused."""
    facts = {"F1": claims.Fact("Social brings $3.00 for each $1", "Social"), "F2": claims.Fact("Search brings $1.44 for each $1", "Search")}
    good = claims.faults([{"text": "Social brings $3.00 for each $1.", "facts": ["F1"]}], facts)
    bad = [claims.faults([{"text": t, "facts": ["F1", "F2"]}], facts) for t in ("Search brings $3.00 for each $1.", "Social brings three dollars.", "Social brings $4.00.")]
    ok = not good and all(bad)
    return State("Invented figures are refused", ok, "3 of 3 wrong test sentences were stopped, and the right one passed" if ok else "The check on text from the language model failed", "Remove OPENAI_API_KEY until this is repaired. The built-in answers keep working.")


def checks(method: Callable[[], tuple[bool, str]] | None, about_data: str, remarks: Sequence[str], assistant: str, fault: str = "", seen: Sequence[dict] = ()) -> list[State]:
    """`method` runs this app's own method on data with a known answer."""
    out = [engine(), reader(), checker()]
    if method:
        ok, found = method()
        out.insert(0, State("The method finds a known answer", ok, found, "Do not use the figures. Run the tests to find the change that caused this."))
    slow = [s for s in watch.speeds() if s["usual"] > SLOW_MS]
    errors = [x for x in seen if x["level"] == "error"]
    used = memory_mb()
    out += [State("Data is loaded", True, about_data + (f". {len(remarks)} remark{'s' * (len(remarks) != 1)} on the tab “Your data”" if remarks else ". Nothing had to be left out")),
            State("Assistant answers", not fault, fault or assistant, "Check OPENAI_API_KEY, OPENAI_BASE_URL and the model name. The built-in answers are used until then."),
            State("Speed", not slow, f"Slowest step: {slow[0]['step'].lower()}, usually {slow[0]['usual'] / 1000:.1f} seconds" if slow else f"Every step usually takes less than {SLOW_MS / 1000:.0f} seconds", "Look at the slowest step under Speed."),
            State("No errors lately", not errors, f"{len(errors)} since you opened the page" if errors else "None since you opened the page", "Look them up under Recent errors.")]
    if used:
        out.append(State("Memory", used < MUCH_MB, f"{used:,.0f} MB at most since the start", "Restart the app, or send a smaller file."))
    return out


def _section(name: str, lead: str = "") -> None:
    st.header(name, help=md(SHELL[name]), anchor=False)
    if lead:
        st.caption(lead)


def draw(states: Sequence[State], seen: Sequence[dict]) -> None:
    """The Health tab. `seen` holds the events of this visit."""
    _section("Is everything working?")
    look.table(("Check", "State", "What was found"), [[f"<b>{e(s.name)}</b>", look.tag("Good", "ok") if s.ok else look.tag("Look at this", "bad"),
                                                       e(s.found) + "." + ("" if s.ok else f"<br><b>To do:</b> {e(s.fix)}")] for s in states])
    st.caption(f"Version {watch.VERSION}. These checks run again each time you open this tab.")
    _section("How to debug", "When a figure seems wrong, work from top to bottom and stop at the first fault.")
    look.table(("Step", "Why", "Where"), [[f"<b>{i}. {e(what)}</b>", e(why), e(where)] for i, (what, why, where) in enumerate(GUIDE, 1)])
    _section("Recent errors", "People see a short message with a number. Here is what was behind it.")
    with st.container(horizontal=True, gap="small", vertical_alignment="bottom"):
        wanted = st.text_input("Reference number", placeholder="R-1A2B3C", max_chars=12, width=220, key="reference").strip().upper()
        if st.button("Make a test error", icon=":material/bug_report:", key="test-error"):
            try:
                raise RuntimeError("This is only a test, made on the Health tab")
            except RuntimeError as exc:
                st.toast(f"Made test error {watch.problem('Health', exc)}. Search for it here.", icon=":material/bug_report:")
    found = [x for x in reversed([*seen, *[x for x in list(watch.RECENT) if x not in seen and x.get("visit") == watch.visit.get()]]) if x["event"] == "error" and wanted in x.get("reference", "")]
    if found:
        look.table(("Reference", "When", "Place", "What happened", "Steps in the code"), [
            [f"<code>{e(x['reference'])}</code>", e(x["at"][11:19]) + " UTC", e(str(x["place"])), f"<b>{e(str(x['kind']))}</b><br><small>{e(str(x['message']))}</small>", f"<small>{e(str(x['steps']))}</small>"] for x in found[:20]])
    else:
        st.info(f"No error with the number {look.md(wanted)}." if wanted else "No errors since you opened the page.", icon=":material/check_circle:")
    left, right = look.pair("health")
    with left:
        _section("Speed")
        look.table(("Step", "Usual time", "Slowest", "Times"), [[e(r["step"]), f"{r['usual']:,.0f} ms", f"{r['slowest']:,.0f} ms", f"{r['times']}"] for r in watch.speeds()[:12]], numeric=(1, 2, 3))
    with right:
        _section("Event log", "Newest first. E-mail addresses, long numbers and secrets are masked.")
        skip = {"at", "level", "event", "version", "visit"}
        if not seen:
            st.caption("Nothing has happened yet in this visit.")
            return
        look.table(("When", "Event", "Details"), [[e(x["at"][11:19]), e(x["event"]), "<small>" + e(", ".join(f"{k}: {v}" for k, v in x.items() if k not in skip)) + "</small>"] for x in list(reversed(seen))[:12]])
