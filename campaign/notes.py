"""What each figure and section on the screen is, why it matters and how it helps, and the answers to questions about the app itself."""
from __future__ import annotations

import re

from campaign import shell
from campaign.budget import HORIZON
from campaign.decide import about, money
from campaign.explain import md
from campaign.pipeline import Analysis, cents, change

PROBLEM = "Channel reports credit spend for sales that would have happened anyway, so money moves to the wrong channels."

NOTES = {
    "Largest change to any channel": ("The most any channel may go up or down.", "Big jumps go beyond what past data can support.", "It keeps the plan to a size you can undo."),
    "Test to read": ("The channel the test regions switched off, found from the spend in your file.", "Its result comes from a real comparison, so it corrects the model.", "Pick another one if you ran several tests."),
    "Extra sales from the plan": ("What the suggested mix should add over 8 weeks, with the same total budget.", "It is the reason to move the money.", "Read it with its likely range before you decide."),
    "Money moved each week": ("How much of the weekly budget the plan gives to another channel.", "A small move is easy to undo.", "Change the limit under Settings to move more or less."),
    "Past data said": ("Sales for each $1 of the tested channel, judged from past data alone.", "Spend often follows demand, so past data gives ads the credit for sales that would have come anyway.", "Compare it with the test beside it."),
    "The test says": ("Sales lost for each $1 switched off in the test regions.", "It comes from a real comparison, not from platform reports.", "Trust it more than any model of past data."),
    "Try your own mix": ("One slider for each channel's weekly spend.", "Each extra dollar earns a little less than the one before.", "Your mix also appears as a choice on the tab Decide."),
    "Extra sales of your mix": ("What your sliders should add over 8 weeks, compared with today's budget.", "It shows whether your idea beats leaving things alone.", "Compare it with the suggested plan beside it."),
    "Suggested plan adds": ("Extra sales from the plan the app suggests.", "It is the mark your own mix has to beat.", "If you are far below it, move your sliders towards the plan."),
    "Weekly budget change": ("How much more or less your mix spends each week.", "Extra sales mean little if they cost more than they earn.", "Keep it near zero to move money without spending more."),
    "What the next dollar brings": ("Weekly sales a channel brings at each level of spend.", "A flat curve means more money adds little.", "Move spend from flat curves to steep ones."),
    "What each channel brings": ("Sales for each $1, from past data alone and after the test corrected it. The line shows where 8 in 10 results would fall.",
                                 "Past data alone can be far off, as the tested channel shows.", "Trust the tested channel most, and test the next one."),
    "The regional test": ("Average sales of the regions that stopped the ads and of their partners, where 100 is a usual week.", "The gap that opens in the shaded weeks is what the ads were worth.",
                          "The two lines should run together before the test. If they do not, be careful."),
    "Suggested budget": ("Weekly spend now and in the suggested plan.", "The total stays the same.", "Book it only after the decision is recorded."),
    "Checked against the truth": ("The forecast beside what the plan really adds in the generated data, where the truth is known.", "Real data never shows the truth, so the method is checked here first.",
                                  "A close match means the method works. It is not business impact."),
}
ABOUT = {
    "data": "It needs one row for each region and week: week (or date), region, sales, test_group, and one column of spend for each channel, such as spend_search. "
            "At least 40 weeks, 5 test regions, 5 control regions and 2 to 6 channels. Daily rows are added up. The test does not have to be the last weeks: the app finds it from the spend. The tab “Your data” has a sample file.",
    "method": "In a holdout test some regions switch one channel off, and similar regions keep it. The sales they lose show what the channel is worth. A marketing mix model then learns the other channels from past data and is pinned to the test. "
              "A budget optimizer moves money while the next dollar earns more elsewhere, within your limit.",
    "accuracy": shell.accuracy("On generated histories with known true effects, the scores are:"),
    "limits": "Only the tested channel rests on a real comparison. The others come from past data, which may be just as far off as it was for the tested one. It needs spend that differs between regions in the same week. It does not see how one channel helps another.",
    "tools": "Python with NumPy and pandas for the test, the mix model and the optimizer, Altair for the charts and Streamlit for the page. The model is small and written in the project, so every step can be checked.",
    "start": "Read the suggestion on the tab Decide. Then look at “What each channel brings” on the tab “Explore the data” to see how far past data was off.",
}


def tip(name: str) -> str:
    """For the `help` of a Streamlit element."""
    return md(NOTES[name])


def own(a: Analysis) -> list[tuple]:
    """Answers to questions only this app gets."""
    t, p, model = a.test, a.plan, a.calibrated
    mid, low, high = t.likely
    past, units = a.history_only.roi[t.channel][0], float(model.size.sum())

    def line(c: str) -> str:
        roi, lo, hi = model.roi[c]
        moved = f" The plan moves it {100 * (p.proposed[c] / p.current[c] - 1):+.0f}%, from {money(p.current[c] * units)} to {money(p.proposed[c] * units)} a week." if p.current[c] > 0 else ""
        return f"Each $1 of {c} brings about {cents(roi)} of sales, likely {cents(lo)} to {cents(hi)}, {'from the test' if c == t.channel else 'from past data only'}.{moved}"

    def channel(q: str) -> str | None:
        named = [c for c in a.channels if re.search(rf"\b{re.escape(c)}\b", q)]
        return " ".join(line(c) for c in named) if named and not re.search(r"past data|overstat|trust|test (work|done|run)", q) else None
    ranked = sorted(a.channels, key=lambda c: -model.roi[c][0])
    test = (f"{t.pairs} regions switched {t.channel} off for {t.cut.length} weeks ({t.when}), and {t.pairs} similar regions kept it. The first group lost {money(t.lost_sales)} of sales on {money(t.spend_removed)} of spend saved, "
            f"so each $1 of {t.channel} brought {cents(mid)}, likely {cents(low)} to {cents(high)}.")
    return [
        (r".", channel),
        (r"left out|not used|excluded|closed", " ".join(x + "." for x in t.left_out) if t.left_out else "Every pair of regions was used in the test."),
        (r"past data|history|overstat|platform|attribution|why not (trust|believe)|follow(s|ed)? demand", f"Past data alone puts {t.channel} at {cents(past)} for each $1, and the test found {cents(mid)}. Spend goes up when demand is high, so past data credits ads for sales that would have come anyway."),
        (r"(best|worst|which|strongest|weakest).*channel|channel.*(best|worst|most|least)|each channel|every channel|roi|return on", " ".join(line(c) for c in ranked)),
        (r"(how|what).*(test|experiment|holdout)|region|geo", test + (" " + " ".join(x + "." for x in t.left_out) if t.left_out else "")),
        (r"move|shift|plan|budget|spend more|reallocat|mix", f"The suggested mix: {change(a, p.proposed) or 'no change'}. The total stays the same. It should add {about(p.gain)} of sales over {HORIZON} weeks, likely {about(p.low)} to {about(p.high)}."),
        (r"limit|how far|too much", f"No channel moves more than {p.limit:.0%}. You can change that under Settings."),
    ]
