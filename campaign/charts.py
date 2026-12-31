"""What every chart shares: readable axes, the same colours for the same things, and words next to colours."""
from __future__ import annotations

import altair as alt

INK, SOFT, GREY = "#140e0c", "#5b5552", "#b9afaa"
ORANGE, NAVY, AMBER, TEAL, STONE = "#d93a10", "#2b4c7e", "#d99a00", "#2f8f83", "#8a817d"
SERIES = (ORANGE, NAVY, AMBER, TEAL, STONE)


def text(**kw) -> dict:
    return {"font": "Instrument Sans", "fontSize": 13, "color": INK, **kw}


def axis(title: str | None = None, **kw) -> alt.Axis:
    return alt.Axis(title=title, **{"gridColor": "#efeae7", "domain": False, "ticks": False, "labelColor": SOFT, "labelFontSize": 12,
                                    "titleColor": SOFT, "titleFontSize": 12, "titleFontWeight": "normal", **kw})


def names(limit: int = 190, title: str | None = None, **kw) -> alt.Axis:
    """For words along an axis."""
    return alt.Axis(title=title, **{"labelFontSize": 13, "labelColor": INK, "labelLimit": limit, "domain": False, "ticks": False, "titleColor": SOFT,
                                    "titleFontSize": 12, "titleFontWeight": "normal", "labelAngle": 0, **kw})


def bars(rows, value: str, name: str, title: str, form: str = ",.0f", highlight: str = "", limit: int = 190, height: int = 40, order=None) -> alt.LayerChart:
    """One bar for each name, with its value written next to it."""
    base = alt.Chart(rows).encode(y=alt.Y(f"{name}:N", sort=list(order if order is not None else rows[name]), axis=names(limit)),
                                  tooltip=[alt.Tooltip(f"{name}:N", title="Name"), alt.Tooltip(f"{value}:Q", title=title, format=form)])
    top, bottom = max(0.0, float(rows[value].max())), min(0.0, float(rows[value].min()))
    colour = alt.condition(alt.datum[name] == highlight, alt.value(ORANGE), alt.value(GREY)) if highlight else alt.value(ORANGE)
    mark = base.mark_bar(cornerRadiusEnd=4, height=20).encode(color=colour, x=alt.X(f"{value}:Q", axis=axis(title, format=form, tickCount=4),
                                                                                  scale=alt.Scale(domain=[bottom * 1.25, (top or 1) * 1.28], nice=False)))
    words = base.mark_text(align="left", dx=6, **text(fontWeight=600)).encode(x=f"{value}:Q", text=alt.Text(f"{value}:Q", format=form))
    return (mark + words).properties(height=height * len(rows) + 46)


def ranges(rows, value: str, low: str, high: str, name: str, title: str, form: str, highlight: str = "", limit: int = 190, height: int = 58) -> alt.LayerChart:
    """One dot for each name with the line on which 8 in 10 results would fall. The axis starts near the data, because a dot has no length to compare."""
    span = float(rows[high].max() - rows[low].min()) or 1.0
    scale = alt.Scale(domain=[float(rows[low].min()) - 0.1 * span, float(rows[high].max()) + 0.1 * span], nice=False)
    colour = alt.condition(alt.datum[name] == highlight, alt.value(ORANGE), alt.value(STONE)) if highlight else alt.value(ORANGE)
    base = alt.Chart(rows).encode(y=alt.Y(f"{name}:N", sort=list(rows[name]), axis=names(limit)),
                                  tooltip=[alt.Tooltip(f"{name}:N", title="Name"), alt.Tooltip(f"{value}:Q", title=title, format=form), alt.Tooltip(f"{low}:Q", title="Likely from", format=form),
                                           alt.Tooltip(f"{high}:Q", title="Likely to", format=form)])
    line = base.mark_rule(strokeWidth=3, strokeCap="round").encode(x=alt.X(f"{low}:Q", axis=axis(title, format=form, tickCount=4), scale=scale), x2=f"{high}:Q", color=colour)
    dot = base.mark_circle(size=130, opacity=1).encode(x=alt.X(f"{value}:Q", scale=scale), color=colour)
    words = base.mark_text(dy=-15, **text(fontWeight=600)).encode(x=f"{value}:Q", text=alt.Text(f"{value}:Q", format=form))
    return (line + dot + words).properties(height=height * len(rows) + 46)
