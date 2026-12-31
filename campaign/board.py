"""Draws a Decision on one page: the suggestion, the choices, the evidence, what could change it, and what people decided."""
from __future__ import annotations

from html import escape as e
from pathlib import Path

import streamlit as st

from . import decide, explain, look, watch
from .decide import SCALE, Decision, about, money, show, signed
from .look import bullets, html, table, tag

LOG = Path(__file__).resolve().parent.parent / "data" / "choices.jsonl"
GRADES = {1: ("Weak", "bad"), 2: ("Fair", "warn"), 3: ("Strong", "ok")}
FORMATS = {"share": "%.1f%%", "money": "$%.0f", "cents": "$%.2f", "times": "%.2f×", "count": "%.0f", "decimal": "%.1f", "minutes": "%.0f min"}
JUDGE = ("The best average", "The best bad case")


def _days(n: int) -> str:
    return f"{n} day" + ("" if n == 1 else "s")


def _scale(values: list[float]):
    low, high = min(values), max(values)
    width = (high - low) or 1.0
    return lambda v: 100 * (v - low) / width


def _verdict(x) -> None:
    d, b = x.decision, x.best
    if x.nothing:
        result = f"<p>No allowed choice is expected to do better {e(d.period)}.</p>"
    else:
        result = (f'<div class="big">{signed(b.mean)}</div><p><small>expected {e(d.period)}, against “{e(d.choices[0].name)}”. Likely between {about(b.low)} and {about(b.high)}. '
                  f"Ahead in {decide.chance(b.ahead)} of futures tried.</small></p>")
    check = f'<div class="con"><b>Check these points first</b>{bullets(d.caution)}</div>' if d.caution else ""
    test = ""
    if x.test:
        t = x.test.test
        test = f'<div class="con"><b>Before you commit:</b> {e(t.name)}. It costs about {money(t.cost)}, takes {_days(t.days)}, and is worth up to {about(x.test.worth)}.</div>'
    why = "" if x.nothing else f'<div class="con"><b>{"Why this label" if x.verdict == "Act now" else "Why it is not firmer"}:</b> {e(x.why.removeprefix("Why not “Act now”: "))}</div>'
    facts = "".join(f"<dt>{k}</dt><dd>{e(v)}</dd>" for k, v in (("Decides", d.owner), ("By when", d.due), ("Goal", d.goal)))
    html(f'<div>{tag(x.verdict)}{explain.html("The suggestion", explain.BOARD["The suggestion"])}<h2>{e(b.choice.name)}</h2>{result}{check}{test}{why}<div class="con"><b>Strongest reason not to:</b> {e(x.against)}</div></div>'
         f'<div class="side"><h3>{e(d.question)}</h3><dl>{facts}</dl></div>', "verdict")


def _choices(x) -> None:
    at = _scale([0, *(r.low for r in x.rows), *(r.high for r in x.rows), *(r.mean for r in x.rows)])
    rows = []
    for n, r in enumerate(x.rows):
        c, best = r.choice, r is x.best
        name = f"<b>{e(c.name)}</b> {tag('Suggested', 'ok')}" if best else e(c.name)
        name += f" {tag(c.breaks, 'bad')}" if c.breaks else ""
        bar = (f'<div class="range"><u style="left:{at(0):.1f}%"></u><i class="{"on" if best else ""}" style="left:{at(r.low):.1f}%;'
               f'width:{max(0.5, at(r.high) - at(r.low)):.1f}%"></i><b style="left:{at(r.mean):.1f}%"></b></div>'
               f"<small>{about(r.low)} to {about(r.high)}</small>")
        rows.append([name, f"<b>{signed(r.mean)}</b>", bar if n else "", decide.chance(r.ahead) if n else "", money(c.cost), _days(c.days) if c.days else "", e(c.undo)])
    table(["Choice", "Expected", "Bad to good case", "Ahead of changing nothing", "Up-front cost", "Time to know", "Can it be undone?"], rows)
    html(f'<p class="soft">Every choice is tried against the same {decide.FUTURES:,} possible futures. The suggested one is the best of all in {decide.chance(x.won)} of them.</p>')
    if x.blocked:
        html(f'<p class="con"><b>What a rule costs:</b> “{e(x.blocked.choice.name)}” would do {about(x.blocked.mean - x.best.mean)} better on average, '
             f"but it is not allowed: {e(x.blocked.choice.breaks)}. Check that the rule is still worth it.</p>")


def _dots(x) -> None:
    if x.nothing:
        html('<p class="soft">The suggestion is to change nothing, so there is no result to forecast.</p>')
        return
    dots = x.best.dots             # drawn with plain blocks: Streamlit removes SVG from HTML
    low, high = min(0, dots[0]), max(1, dots[-1])
    piles: list[list[float]] = [[] for _ in range(14)]
    for v in dots:
        piles[min(13, int(14 * (v - low) / (high - low)))].append(v)
    columns = "".join("<div>" + "".join(f'<i class="{"on" if v > 0 else ""}" title="{about(v)}"></i>' for v in pile) + "</div>" for pile in piles)
    zero = 100 * (0 - low) / (high - low)
    html(f'<div class="dots" role="img" aria-label="Twenty equally likely results from {about(dots[0])} to {about(dots[-1])}">{columns}'
         f'<u style="left:{zero:.1f}%"></u></div><div class="ends"><small>{about(low)}</small><small>{about(high)}</small></div>'
         f'<p class="soft">20 equally likely results for the suggested choice. {sum(v > 0 for v in dots)} of 20 come out ahead (orange). The dashed line is changing nothing.</p>')


def _swings(x) -> None:
    moving = [v for v in x.drivers if v.swing > 1]
    if not moving:
        html('<p class="soft">Nothing moves the result: the suggestion is to change nothing.</p>')
        return
    at = _scale([v for m in moving for v in (m.low, m.high)])
    rows = []
    for v in moving:
        said = f"<small>{about(v.low)} to {about(v.high)}</small>"
        if v.flip:
            said += f"<br><small><b>Changes the answer</b> {'below' if v.flip.below else 'above'} {show(v.flip.value, v.input.kind)}</small>"
        rows.append([e(v.input.label), f'<div class="range"><i class="on" style="left:{at(v.low):.1f}%;width:{max(0.5, at(v.high) - at(v.low)):.1f}%"></i></div>{said}'])
    table(["Input", "Result across its likely range"], rows)


def _slider_key(d: Decision, i) -> str:
    # new evidence makes a new slider, so an old guess is never kept against it
    return f"guess|{d.id}|{i.key}|{i.low:.5g}|{i.mid:.5g}|{i.high:.5g}"


def _bounds(i) -> tuple[float, float]:
    reach = 0.5 * (i.high - i.low)
    low, high = max(i.floor, i.low - reach), min(i.ceiling, i.high + reach)
    return (low, high) if high > low else (low, low + 1)


def _changed(d: Decision) -> list:
    """The inputs with this visitor's slider positions and test results applied."""
    out = []
    for i in d.inputs:
        key, scale = _slider_key(d, i), SCALE.get(i.kind, 1.0)
        low, high = _bounds(i)
        value, result = st.session_state.get(key), st.session_state.get("test|" + key)
        if result is not None:
            i = decide.tested(i, result)
        elif value is not None and abs(value / scale - i.mid) > (high - low) / 150:
            i = decide.moved(i, value / scale)
        out.append(i)
    return out


def _evidence(d: Decision, now: list) -> None:
    table(["Input", "Used", "Likely range", "Where it comes from"], [
        [f"<b>{e(i.label)}</b>", show(i.mid, i.kind), f"{show(i.low, i.kind)} to {show(i.high, i.kind)}", f"{e(i.source)} {tag(*GRADES[i.strength])}"] for i in now], numeric=(1,))
    with st.expander("Change a number", icon=":material/tune:"):
        st.caption("Move a slider if you know better. The whole page recalculates.")
        for i, used in zip(d.inputs, now):
            scale, (low, high) = SCALE.get(i.kind, 1.0), _bounds(i)
            st.slider(look.md(i.label), low * scale, high * scale, i.mid * scale, step=(high - low) * scale / 100, format=FORMATS[i.kind],
                      key=_slider_key(d, i), disabled=used.note == "test")

    if any(i.note for i in now):
        def clear():
            for i in d.inputs:
                st.session_state.pop(_slider_key(d, i), None)
                st.session_state.pop("test|" + _slider_key(d, i), None)
        st.button("Go back to the evidence", on_click=clear, key="clear-guesses")


def _tests(x, original: dict) -> None:
    listed = sorted((v for v in x.drivers if v.test), key=lambda v: -v.worth)
    table(["Unknown", "Test", "Cost", "Worth up to"], [
        [e(v.input.label), f"{e(v.test.name)} <small>({_days(v.test.days)})</small>", money(v.test.cost),
         tag("Done", "ok") if v.input.note == "test" else f"<b>{about(v.worth)}</b>" if v.worth > v.test.cost else about(v.worth)] for v in listed], numeric=(2, 3))
    html('<p class="soft">A test is worth running only if the answer could change the decision by more than it costs.</p>')
    waiting = {v.input.label: original[v.input.key] for v in listed if v.input.note != "test"}
    if not waiting:
        return
    with st.expander("Enter a test result", icon=":material/science:"):
        i = waiting[st.selectbox("What did you test?", list(waiting), key="test-pick")]
        scale, key = SCALE.get(i.kind, 1.0), _slider_key(x.decision, i)
        top = None if i.ceiling == float("inf") else i.ceiling * scale
        value = st.number_input("What did you find?" + (" (%)" if i.kind == "share" else ""), i.floor * scale, top, i.mid * scale, key="found|" + key)

        def use():
            st.session_state["test|" + key] = value / scale
            watch.event("test result used", input=i.key)
        st.button("Use this result", on_click=use, key="use-test")


def _scenarios(x) -> None:
    table(["If this happens", "The suggestion gives", "Still the best?"], [
        [e(s.name), signed(s.value), tag("Yes", "ok") if s.holds else f"{tag('No', 'bad')} {e(s.other.name)}"] for s in x.scenarios], numeric=(1,))


def _works(d: Decision) -> None:
    column = lambda title, items, tone="": f'<div class="{tone}"><small>{title}</small>{"".join(f"<span>{e(i)}</span>" for i in items)}</div>'
    html(f'<div class="flow">{column("You choose", d.levers)}{column("Which changes", d.changes)}{column("Which gives", [d.outcome], "out")}</div>'
         f'<p class="soft" style="margin-top:10px"><b>Outside your control:</b> {e(", ".join(d.outside))}.</p>')


def shared_copy() -> bool:
    """On Streamlit's public hosting everyone shares one disk, so visitors' decisions stay in their own session."""
    return LOG.is_relative_to("/mount/src")


def _entries() -> list[dict]:
    return st.session_state.setdefault("decisions", []) if shared_copy() else decide.read(LOG)


def _save(entry: dict) -> None:
    watch.event("result saved" if "result_of" in entry else "decision recorded", followed=entry.get("followed"))        # never the name or the reason
    if shared_copy():
        _entries().append(entry)
    else:
        decide.append(LOG, entry)


@st.fragment
def _decide(x) -> None:
    """Plain fields and one button. Pressing Enter in a field never records a decision."""
    d = x.decision
    turn = st.session_state.setdefault("decision-turn", 0)          # a new number empties the fields after a decision is saved
    keys = {r.choice.name + (" (breaks a rule)" if r.choice.breaks else ""): r.choice.key for r in x.rows}
    pick = st.selectbox("Your choice", list(keys), index=None, placeholder="Choose one", key=f"pick-{d.id}-{turn}")
    who = st.text_input("Your name", max_chars=80, key=f"who-{d.id}-{turn}")
    why = st.text_input("Why (needed if you go against the suggestion)" if not d.caution else "Why (needed while points are open)", max_chars=300, key=f"why-{d.id}-{turn}")
    if st.button("Record my decision", type="primary", key=f"record-{d.id}-{turn}"):
        try:
            _save(decide.record(x, keys.get(pick), who, why))
        except ValueError as exc:
            st.error(str(exc))
        except OSError:
            st.error("The decision could not be saved: the disk of this app is full or read-only.")
        else:
            st.session_state["decision-turn"] = turn + 1
            st.session_state["decision-saved"] = True
            st.rerun()
    if st.session_state.pop("decision-saved", False):
        st.success("Decision recorded with its forecast. Nothing is sent to any other system.")
    st.download_button("Download this page as a memo", decide.memo(x), "decision-memo.md", "text/markdown", icon=":material/download:")


def _after(x) -> None:
    flip = next((v for v in x.drivers if v.flip), None)
    again = (f"Think again if “{flip.input.label}” is {'below' if flip.flip.below else 'above'} {show(flip.flip.value, flip.input.kind)}" if flip
             else f"Think again if the result falls below {about(x.best.low)}")
    html(f"<p><b>Watch</b></p>{bullets([*x.decision.watch, again])}<p><b>Rules it keeps to</b></p>{bullets(x.decision.rules)}"
         f"<p><b>Side effects to plan for</b></p>{bullets(x.decision.side_effects)}")


def _track() -> None:
    past = decide.history(_entries())
    if not past:
        html('<p class="soft">Each decision is kept with its forecast. Come back and enter what really happened to see how good the forecasts are.</p>')
        return
    inside = lambda p: p["low"] - 1 <= p["result"] <= p["high"] + 1
    table(["Decision", "By", "Expected", "Real result", "In the likely range?"], [
        [f"{e(p['choice'])}{'' if p['followed'] else ' ' + tag('Against the suggestion', 'warn')}<br><small>{e(p['question'])}</small>", e(p["who"]),
         f"{signed(p['expected'])}<br><small>{about(p['low'])} to {about(p['high'])}</small>",
         "Waiting" if p["result"] is None else f"<b>{signed(p['result'])}</b>",
         "" if p["result"] is None else tag("Yes", "ok") if inside(p) else tag("No", "bad")] for p in past[:12]])
    done = [p for p in past if p["result"] is not None]
    if done:
        html(f"<p>{sum(map(inside, done))} of {len(done)} results fell in the likely range. About 8 in 10 should. Expected "
             f"{signed(sum(p['expected'] for p in done))}, got <b>{signed(sum(p['result'] for p in done))}</b>.</p>")
    waiting = {p["id"]: p for p in past if p["result"] is None}
    if waiting:
        with st.expander("Enter a real result", icon=":material/fact_check:"):
            chosen = st.selectbox("Decision", list(waiting), format_func=lambda k: f"{waiting[k]['choice']} ({waiting[k]['at'][:10]})", key="result-pick")
            value = st.number_input("What it really earned or saved ($)", value=0.0, step=100.0, key=f"result-{chosen}")
            if st.button("Save the result", key="save-result"):
                _save(decide.outcome(waiting[chosen], value))
                st.rerun()


def _card(title: str, open_: bool = False):
    """A box with its title. On a phone the box is folded, so the page stays short."""
    if look.phone() and not open_:
        box = st.expander(title)
        box.caption(look.md(explain.BOARD[title][0]))
        return box
    box = st.container(border=True)
    box.header(title, help=explain.md(explain.BOARD[title]), anchor=False)
    return box


def board(d: Decision):
    """The whole decision on one page. Returns the solved decision, so the chat can answer from it, or None when it has no answer."""
    original = {i.key: i for i in d.inputs}
    now = _changed(d)
    try:
        x = decide.solve(decide.replace(d, inputs=now), safe=st.session_state.get("judge-by") == JUDGE[1])
    except decide.NoAnswer as exc:
        st.warning(f"{exc} Look at “What was checked” on the tab “Your data”.", icon=":material/error:")
        return None
    _verdict(x)
    with _card("What are the choices?", open_=True):
        st.radio("Judge by", JUDGE, horizontal=True, key="judge-by")
        _choices(x)
    left, right = look.pair("board")
    with left:
        with _card("What is this based on?"):
            _evidence(d, now)
        with _card("How sure are we?"):
            _dots(x)
        with _card("Is it worth finding out more?"):
            _tests(x, original)
        with _card("How does it work?"):
            _works(d)
    with right:
        with _card("What could change the answer?"):
            _swings(x)
        with _card("What if things go differently?"):
            _scenarios(x)
        with _card("Make the decision", open_=True):
            _decide(x)
        with _card("After you decide"):
            _after(x)
        with _card("Did past decisions work?"):
            _track()
    return x
