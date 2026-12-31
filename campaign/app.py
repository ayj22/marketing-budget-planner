"""Streamlit app: `make app`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from campaign import board, budget, charts, data, decision, look, pipeline, shell  # noqa: E402
from campaign.decide import about, money  # noqa: E402
from campaign.notes import ABOUT, NOTES, PROBLEM, own, tip  # noqa: E402

COLOURS = (*charts.SERIES, charts.GREY)
APP = shell.App(pipeline.NAME, "campaign", "Which marketing spend earns its money, what to move, and who approved it.", PROBLEM, NOTES, ABOUT, (*data.COLUMNS[:4], data.SPEND, *data.COLUMNS[4:]), data.clean, data.AT_LEAST,
                "A holdout test must be in the data: weeks in which the test regions spent nothing, or less than half as usual, on one channel.",
                ("What should we do?", "How much does each channel bring?", "How sure are you?", "Why not trust past data?"))
shell.begin(APP)
world = st.cache_resource(data.generate)
sample = st.cache_data(lambda: data.generate().frame)
found = shell.kept(lambda frame: pipeline.run(frame).cuts, "Looking for the test…")
run = shell.kept(pipeline.run, "Reading the test and fitting the models…")


def settings(d: shell.Data) -> tuple[float, str | None]:
    with st.sidebar:
        limit = st.slider("Largest change to any channel", 0, 50, 30, step=5, format="%d%%", key="limit", help=tip("Largest change to any channel")) / 100
        tests = found(d)
        channel = st.selectbox("Test to read", [c.channel for c in tests], format_func=str.capitalize, key="tested", help=tip("Test to read"))
        cut = next(c for c in tests if c.channel == channel)
        st.caption(f"Found in the spend: the test regions switched it off for {cut.length} weeks.")
    return limit, channel


def percent(a: pipeline.Analysis) -> dict[str, int]:
    """The suggested change of each channel, as the sliders show it."""
    return {c: round(100 * (a.plan.proposed[c] / x - 1)) if x > 0 else 0 for c, x in a.plan.current.items()}


def mix(a: pipeline.Analysis) -> dict[str, float]:
    """Weekly spend as the sliders on “Try a mix” stand. A slider left on the suggested value means the exact suggestion, not its rounded percentage."""
    suggested, bound = percent(a), round(100 * a.plan.limit)
    set_to = {c: st.session_state.get(f"mix|{c}|{bound}", 0) for c in a.channels}
    return {c: a.plan.proposed[c] if set_to[c] == suggested[c] and set_to[c] else x * (1 + set_to[c] / 100) for c, x in a.plan.current.items()}


def decide(a: pipeline.Analysis):
    t, p, units = a.test, a.plan, a.calibrated.size.sum()
    moved = units * sum(max(0.0, p.proposed[c] - x) for c, x in p.current.items())
    past = a.history_only.roi[t.channel][0]
    with top:
        look.cards([("Extra sales from the plan", about(p.gain), f"over {budget.HORIZON} weeks, likely {about(p.low)} to {about(p.high)}"),
                ("Money moved each week", money(moved), f"of {money(units * sum(p.current.values()))}, the total stays the same"),
                ("Past data said", pipeline.cents(past), f"of sales for each $1 of {t.channel}" + (f", {abs(past / t.roi - 1):.0%} too {'high' if past > t.roi else 'low'}" if t.roi > 0 else "")),
                ("The test says", pipeline.cents(t.roi), f"likely {pipeline.cents(t.likely[1])} to {pipeline.cents(t.likely[2])}, from {t.pairs} pairs of regions")], tip)
    return board.board(decision.build(a, mix(a)))


def curves(a: pipeline.Analysis, spend: dict) -> None:
    st.header("What the next dollar brings", help=tip("What the next dollar brings"), anchor=False)
    look.legend(("Now", charts.INK), ("Your mix", charts.ORANGE))
    units, model = float(a.calibrated.size.sum()), a.calibrated
    sold = lambda c, x: float(data.response(x, model.beta[c], model.half[c])) * units
    top = max(sold(c, x * 1.6) for c, x in a.plan.current.items()) * 1.05
    for i in range(0, len(a.channels), 3):
        for place, c in zip(st.columns(3, gap="medium"), a.channels[i:i + 3]):
            now = a.plan.current[c]
            line = pd.DataFrame([{"spend": now * k / 25 * units, "sales": sold(c, now * k / 25)} for k in range(41)])
            dots = pd.DataFrame([{"which": w, "spend": x * units, "sales": sold(c, x)} for w, x in (("Now", now), ("Your mix", spend[c]))])
            x = alt.X("spend:Q", axis=charts.axis("Weekly spend", format="$.2~s", tickCount=4))
            y = alt.Y("sales:Q", axis=charts.axis("Weekly sales it brings", format="$.2~s", tickCount=4), scale=alt.Scale(domain=[0, top]))
            tips = [alt.Tooltip("which:N", title="Mix"), alt.Tooltip("spend:Q", title="Weekly spend", format="$,.0f"), alt.Tooltip("sales:Q", title="Weekly sales", format="$,.0f")]
            place.markdown(f"**{look.md(c.capitalize())}**")
            place.altair_chart((alt.Chart(line).mark_line(strokeWidth=2.5, color=charts.STONE).encode(x=x, y=y)
                                + alt.Chart(dots).mark_circle(size=120, opacity=1, stroke="white", strokeWidth=1.5).encode(x="spend:Q", y="sales:Q", tooltip=tips, color=alt.Color(
                                    "which:N", scale=alt.Scale(domain=["Now", "Your mix"], range=[charts.INK, charts.ORANGE]), legend=None))).properties(height=230),
                               width="stretch", alt=f"Weekly sales that {c} brings at each level of spend")


def use_plan(suggested: dict, bound: int) -> None:
    for c, x in suggested.items():
        st.session_state[f"mix|{c}|{bound}"] = x


def try_mix(a: pipeline.Analysis, is_open: bool) -> None:
    """The sliders are always drawn, so they keep their values when another tab is open."""
    bound, suggested = round(100 * a.plan.limit), percent(a)
    st.header("Try your own mix", help=tip("Try your own mix"), anchor=False)
    if not bound:
        st.info("The limit under Settings is 0%, so no channel may move.")
        return
    st.caption("Your mix also appears as a choice on the tab Decide.")
    for i in range(0, len(a.channels), 3):
        for place, c in zip(st.columns(3, gap="medium"), a.channels[i:i + 3]):
            place.slider(look.md(c.capitalize()), -bound, bound, 0, format="%d%%", key=f"mix|{c}|{bound}")
    st.button("Set to the suggested plan", key="use-plan", on_click=use_plan, args=(suggested, bound))
    if not is_open:
        return
    spend = mix(a)
    units = float(a.calibrated.size.sum())
    extra = units * (sum(spend.values()) - sum(a.plan.current.values()))
    gain = budget.gain_of(a.calibrated, a.plan.current, spend)
    look.cards([("Extra sales of your mix", about(gain), f"over {budget.HORIZON} weeks"), ("Suggested plan adds", about(a.plan.gain), f"over {budget.HORIZON} weeks"),
                ("Weekly budget change", money(extra) if abs(extra) >= 1 else "$0", "more than today" if extra >= 1 else "less than today" if extra <= -1 else "the total stays the same")], tip, "mix")
    if extra >= 1:
        st.warning(look.md(f"This spends {money(extra * budget.HORIZON)} more over {budget.HORIZON} weeks, so compare the extra sales with the extra cost."), icon=":material/error:")
    curves(a, spend)


def brings(a: pipeline.Analysis) -> None:
    before, after = "Past data alone", "With the test"
    rows = pd.DataFrame([{"channel": c.capitalize() + (" (tested)" if c == a.test.channel else ""), "which": name, "value": m.roi[c][0], "low": m.roi[c][1], "high": m.roi[c][2]}
                         for c in a.channels for name, m in ((before, a.history_only), (after, a.calibrated))])
    look.legend((before, charts.GREY), (after, charts.ORANGE))
    base = alt.Chart(rows).encode(y=alt.Y("channel:N", sort=None, axis=charts.names(120), scale=alt.Scale(paddingInner=0.25)), yOffset=alt.YOffset("which:N", sort=[before, after], scale=alt.Scale(paddingInner=0.9, paddingOuter=0.6)),
                                  color=alt.Color("which:N", scale=alt.Scale(domain=[before, after], range=[charts.GREY, charts.ORANGE]), legend=None),
                                  tooltip=[alt.Tooltip("channel:N", title="Channel"), alt.Tooltip("which:N", title="Judged from"), alt.Tooltip("value:Q", title="Sales per $1", format="$.2f"),
                                           alt.Tooltip("low:Q", title="Likely from", format="$.2f"), alt.Tooltip("high:Q", title="Likely to", format="$.2f")])
    x = alt.X("low:Q", axis=charts.axis("Sales for each $1", format="$.2f", tickCount=5), scale=alt.Scale(domain=[0, float(rows["high"].max()) * 1.15], nice=False))
    st.altair_chart((base.mark_rule(strokeWidth=4, strokeCap="round").encode(x=x, x2="high:Q") + base.mark_circle(size=130, opacity=1).encode(x="value:Q")
                     + base.mark_text(align="left", dx=8, **charts.text(fontSize=12, fontWeight=600)).encode(x="high:Q", text=alt.Text("value:Q", format="$.2f"), color=alt.value(charts.INK))).properties(height=84 * len(a.channels) + 40),
                    width="stretch", alt="Sales for each dollar of every channel, from past data alone and with the test")


def lines(a: pipeline.Analysis) -> None:
    t = a.test
    names = a.panel["weeks"][t.first:t.first + len(t.lines[0])]
    dated = not names[0].startswith("week ")
    when = pd.to_datetime(names, format="%b %d, %Y") if dated else [int(n.split()[1]) for n in names]
    stopped, kept = f"Regions without {t.channel}", "Their partners"
    rows = pd.concat([pd.DataFrame({"when": when, "group": g, "index": line}) for g, line in ((kept, t.lines[1]), (stopped, t.lines[0]))])
    look.legend((stopped, charts.ORANGE), (kept, charts.STONE), ("Weeks of the test", "#ffe1d6"))
    kind = "T" if dated else "Q"
    # "%b %-d" keeps dates short enough for a phone
    x = alt.X(f"when:{kind}", axis=charts.axis("Week" if not dated else None, format="%b %-d" if dated else "d", tickCount=6, grid=False), scale=alt.Scale(zero=False, nice=False))
    off = alt.Chart(pd.DataFrame({"from": [when[t.cut.start - t.first]], "to": [when[t.cut.start - t.first + t.cut.length - 1]]})).mark_rect(color="#ffe1d6").encode(x=f"from:{kind}", x2="to")
    low, high = float(rows["index"].min()), float(rows["index"].max())
    plot = alt.Chart(rows).mark_line(strokeWidth=2.5).encode(
        x=x, y=alt.Y("index:Q", axis=charts.axis("Sales, 100 is a usual week", tickCount=5), scale=alt.Scale(domain=[low - 0.05 * (high - low), high + 0.05 * (high - low)])),
        color=alt.Color("group:N", scale=alt.Scale(domain=[stopped, kept], range=[charts.ORANGE, charts.STONE]), legend=None),
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip(f"when:{kind}", title="Week", **({"format": "%b %d, %Y"} if dated else {})), alt.Tooltip("index:Q", title="Sales", format=".1f")])
    st.altair_chart((off + plot).properties(height=300), width="stretch", alt="Average sales of the regions that stopped the ads and of their partners, before and during the test")
    st.caption(look.md(f"{t.pairs} pairs of regions, {t.when}. The first group lost {money(t.lost_sales)} of sales and saved {money(t.spend_removed)} of spend."))


def explore(a: pipeline.Analysis, d: shell.Data) -> None:
    left, right = look.pair("evidence", (1, 1))
    with left:
        st.header("What each channel brings", help=tip("What each channel brings"), anchor=False)
        brings(a)
    with right:
        st.header("The regional test", help=tip("The regional test"), anchor=False)
        lines(a)
        if a.test.left_out:
            look.html(look.bullets([x + "." for x in a.test.left_out]))
    st.header("Suggested budget", help=tip("Suggested budget"), anchor=False)
    p, units = a.plan, float(a.calibrated.size.sum())
    look.table(("Channel", "Spend a week now", "Suggested", "Change", "Sales per $1", "Evidence"), [
        [f"<b>{look.e(c.capitalize())}</b>", money(x * units), money(p.proposed[c] * units), f"{100 * (p.proposed[c] / x - 1):+.0f}%" if x > 0 else "", pipeline.cents(a.calibrated.roi[c][0]),
         look.tag("Test", "ok") if c == a.test.channel else look.tag("Past data only", "warn")] for c, x in p.current.items()], numeric=(1, 2, 3, 4))
    if d.sample and a.test.channel == data.TESTED:
        st.header("Checked against the truth", help=tip("Checked against the truth"), anchor=False)
        real = pipeline.true_gain(world(), a.calibrated, p)
        st.markdown(look.md(f"The plan was expected to add {about(p.gain)} of sales over {budget.HORIZON} weeks. In the generated data, where the truth is known, it really adds {about(real)}."))
        st.caption("This shows whether the method works on generated data. It is not business impact.")
    else:
        st.caption("After the plan has run, compare the sales with a group of regions that kept the old budget.")
    st.header("Brief", help=shell.md(shell.SHELL["Brief"]), anchor=False)
    shell.brief(pipeline.facts(a), a.channels)


row = st.container(horizontal=True, gap="small", vertical_alignment="bottom", key="frame")
sent = shell.data(APP, sample)
result = solved = None
if sent:
    with shell.part("Read the test and fit the models"):
        with row:
            limit, channel = settings(sent)
        result = run(sent, limit, channel)
        sent.remarks = [*sent.remarks, *(r for r in result.remarks if r not in sent.remarks)]
top = st.container()
story, *tabs = st.tabs(["The story", "Decide", "Try a mix", "Explore the data", "Your data"], on_change="rerun", key="tab")
with tabs[1]:                                       # first, because the tab Decide uses these sliders
    if result:
        with shell.part("Try a mix"):
            try_mix(result, tabs[1].open)
with tabs[0]:
    if result:
        with shell.part("Decide"):
            solved = decide(result)
with tabs[2]:
    if tabs[2].open and result:
        with shell.part("Explore the data"):
            explore(result, sent)
with tabs[3]:
    shell.data_tab(APP, sent, tabs[3])
with tabs[3]:
    if tabs[3].open:
        with shell.part("Health"), st.expander("Is the app working?", icon=":material/monitor_heart:", expanded=shell.trouble()):
            shell.health_tab(sent, st.cache_data(pipeline.self_check, ttl=3600))
# the story comes last, because it tells the finished result
with story:
    if result:
        with shell.part("The story"):
            shell.story('Northgate Shoes has 1,100 stores and an online shop. It spends about $2 million a week on search, social and video ads in 40 regions. The search platform reports great results and wants a bigger budget.',
                        'Head of Marketing: “Finance asks what we really get for this money.”',
                        f"Ads for {result.test.channel} were switched off in {result.test.pairs} regions for {result.test.cut.length} weeks. Past data suggested {pipeline.cents(result.history_only.roi[result.test.channel][0])} of sales for each $1. The test found {pipeline.cents(result.test.roi)}: most of those shoppers were coming anyway.",
                        'Ad platforms report the sales they were near. A simple test shows the sales they caused, and the same budget then earns more.', solved, sent.sample if sent else True)
# end of the story
if result:
    t, p = result.test, result.plan
    figures = {"Extra sales from the plan": f"{about(p.gain)} over {budget.HORIZON} weeks", "Past data said": f"{pipeline.cents(result.history_only.roi[t.channel][0])} for each $1 of {t.channel}",
               "The test says": f"{pipeline.cents(t.roi)} for each $1 of {t.channel}", "Pairs of regions": t.pairs}
    shell.ask_button(row, shell.page(APP, sent, solved, figures, pipeline.facts(result), own(result), result.channels))
shell.foot(APP, sent)
