"""What only this page does: the sliders of the mix, the test it reads, and a file with its own channels."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from campaign import data, intake, pipeline
from campaign.notes import own

APP = str(Path(__file__).resolve().parent.parent / "campaign" / "app.py")


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")


def start(tab="Decide"):
    at = AppTest.from_file(APP, default_timeout=60).run()
    if tab:
        at.session_state["tab"] = tab
        at.run()
    assert not at.exception
    return at


def card(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_a_mix_is_tried_and_becomes_a_choice():
    at = start("Try a mix")
    assert card(at, "Weekly budget change").endswith("0") and all(m.proto.help for m in at.metric) and all(h.proto.help for h in at.header)
    at.slider(key="mix|search|30").set_value(-20).run()
    assert not at.exception and card(at, "Weekly budget change").startswith("-")
    at.session_state["tab"] = "Decide"
    at.run()
    assert at.slider(key="mix|search|30").value == -20 and any("Your mix: search -20%" in h.value for h in at.html)


def test_the_button_sets_the_exact_suggestion():
    at = start("Try a mix")
    at.button(key="use-plan").click().run()
    assert not at.exception and card(at, "Extra sales of your mix") == card(at, "Suggested plan adds")


@pytest.mark.parametrize("limit", [0, 50])
def test_any_limit_works(limit):
    at = start("Try a mix")
    at.slider(key="limit").set_value(limit).run()
    assert not at.exception and not at.error


def test_a_file_with_other_channels_works():
    f = data.generate(8).frame.rename(columns={"spend_video": "spend_connected_tv"})
    at = start("Explore the data")
    at.file_uploader(key="upload").upload("mine.csv", intake.to_csv(f).encode(), "text/csv")
    at.run()
    assert not at.exception and not at.error and any("Connected tv" in h.value for h in at.html) and not any("Checked against the truth" in h.value for h in at.header)


@pytest.mark.parametrize("question, said", [("how much does social bring?", "Each $1 of social brings about"), ("why not trust past data?", "Past data alone puts search at"), ("which channel is best?", "Each $1 of"),
                                            ("how was the test done?", "20 regions switched search off for 8 weeks"), ("what is the plan?", "The suggested mix"), ("were any regions left out?", "Every pair of regions was used")])
def test_questions_about_the_budget(question, said):
    answers = own(pipeline.run(data.generate(7).frame))
    assert said in next(a for a in ((say(question) if callable(say) else say) for pattern, say in answers if re.search(pattern, question)) if a)
