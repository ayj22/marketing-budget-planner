"""The page itself: every figure explained, decisions recorded only on purpose, odd files refused in words, and faults that can be looked up."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from campaign import board, chat, decide, health, intake, shell, watch

APP = str(Path(__file__).resolve().parent.parent / "campaign" / "app.py")


@pytest.fixture(autouse=True)
def alone(monkeypatch, tmp_path):
    """No key, even when a .env file holds one, and an empty record of decisions."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(board, "LOG", tmp_path / "choices.jsonl")
    watch.RECENT.clear()


@pytest.fixture(scope="module")
def sample():
    """The sample data as a file, as the download button gives it."""
    seen, real = {}, shell.data

    def spy(app, make):
        seen.update(app=app, frame=make())
        return real(app, make)
    shell.data = spy
    try:
        AppTest.from_file(APP, default_timeout=120).run()
    finally:
        shell.data = real
    names = {c.name for c in seen["app"].columns}
    frame = seen["frame"]
    return intake.to_csv(frame if seen["app"].extra else frame[[c for c in frame.columns if c in names]])


def start(tab="Decide"):
    at = AppTest.from_file(APP, default_timeout=120).run()
    if tab:
        at.session_state["tab"] = tab
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def by_label(items, text):
    return next(i for i in items if i.label.startswith(text))


def figures(at):
    return {m.label: m.value for m in at.metric}


def broken(at):
    return [e.value for e in at.error if "could not be shown" in e.value]


@pytest.mark.parametrize("tab", ["The story", "Decide", "Explore the data", "Your data"])
def test_every_tab_opens_and_every_figure_and_section_has_a_note(tab):
    at = start(tab)
    assert not broken(at) and at.header
    missing = [m.label for m in at.metric if not m.proto.help] + [h.value for h in at.header if not h.proto.help]
    assert not missing, missing


def test_a_decision_is_recorded_only_with_the_button_and_checked_later():
    at = start()
    by_label(at.selectbox, "Your choice").select_index(1).run()
    by_label(at.text_input, "Your name").input("Sam").run()                      # what the Enter key does
    by_label(at.text_input, "Why").input("A small team this week").run()
    assert not board.LOG.exists()
    by_label(at.button, "Record my decision").click().run()
    saved = decide.history(decide.read(board.LOG))
    assert not at.exception and len(saved) == 1 and saved[0]["who"] == "Sam" and saved[0]["low"] <= saved[0]["high"] and saved[0]["verdict"]
    assert not by_label(at.text_input, "Your name").value
    by_label(at.number_input, "What it really").set_value(1234.0)
    by_label(at.button, "Save the result").click().run()
    assert not at.exception and decide.history(decide.read(board.LOG))[0]["result"] == 1234.0


def test_a_decision_without_a_name_is_refused():
    at = start()
    by_label(at.selectbox, "Your choice").select_index(1).run()
    by_label(at.button, "Record my decision").click().run()
    assert any("Enter who" in e.value for e in at.error) and not board.LOG.exists()


def test_every_slider_can_go_to_both_ends_and_back_to_the_evidence():
    at = start()
    keys = [s.key for s in at.slider if str(s.key).startswith("guess|")]
    assert keys
    for end in ("min", "max"):
        for key in keys:
            slider = at.slider(key=key)
            slider.set_value(getattr(slider, end))
        at.run()
        assert not at.exception and not broken(at)
    at.button(key="clear-guesses").click().run()
    assert not at.exception and not [b for b in at.button if b.key == "clear-guesses"]


def test_a_test_result_can_be_entered():
    at = start()
    at.button(key="use-test").click().run()
    assert not at.exception and [s for s in at.slider if s.disabled and str(s.key).startswith("guess|")]


def test_on_shared_hosting_decisions_stay_with_the_visitor(monkeypatch):
    monkeypatch.setattr(board, "shared_copy", lambda: True)
    at = start()
    by_label(at.text_input, "Your name").input("Sam")
    by_label(at.text_input, "Why").input("A small team this week")
    by_label(at.selectbox, "Your choice").select_index(1).run()
    by_label(at.button, "Record my decision").click().run()
    assert not at.exception and len(at.session_state["decisions"]) == 1 and not board.LOG.exists()


# ---------- your data ----------

def send(at, raw, name="mine.csv"):
    at.file_uploader(key="upload").upload(name, raw if isinstance(raw, bytes) else raw.encode(), "text/csv")
    return at.run()


def test_the_downloaded_sample_can_be_sent_back_and_gives_the_same_figures(sample):
    at = start()
    before = figures(at)
    usual = [n.value for n in at.number_input if n.key == "each-True"]
    send(at, sample)
    if usual:                                   # a file of one's own counts each row once, until a person says otherwise
        at.number_input(key="each-False").set_value(usual[0]).run()
    assert not at.exception and not at.error and figures(at) == before
    assert any("Your own data" in h.value for h in at.html)


@pytest.mark.parametrize("raw, said", [("", "empty"), ("a,b\n1,2\n", "Missing columns"), (b"PK\x03\x04 zip", "Excel"), (b"\x00\x01\x02\x03 not text", "not a text file")])
def test_a_file_that_cannot_be_used_shows_no_figures_and_says_why(raw, said):
    at = send(start(), raw)
    assert not at.exception and not at.metric and any("cannot be used yet" in e.value and said in e.value for e in at.error)
    assert at.file_uploader(key="upload")


def test_the_name_of_a_file_is_shown_as_text(sample):
    at = send(start("Your data"), sample, "![x](http://a.example/p.png).csv")
    shown = [m.value for m in at.markdown if "a.example" in m.value]
    assert shown and all("!\\[x\\]" in s for s in shown)


# ---------- the chat ----------

def say(at, text):
    if not [t for t in at.text_input if t.key == "question"]:
        at.button(key="ask-open").click().run()
    at.text_input(key="question").input(text)
    by_label([b for b in at.button if b.label == "Ask"], "Ask").click()
    return at.run()


def answers(at):
    return [a.text for _, a in at.session_state["talk"]]


def test_the_chat_answers_and_never_logs_the_question():
    at = say(start(), "What should we do? Tell pat@example.com")
    assert not at.exception and len(answers(at)) == 1
    say(at, "zzz qqq")
    assert answers(at)[1].startswith("I do not have an answer")
    say(at, "   ")
    assert len(answers(at)) == 2
    logged = [x for x in watch.RECENT if x["event"] == "question"]
    assert [x["answered"] for x in logged] == [True, False] and "example.com" not in str(watch.RECENT)


def test_the_suggested_questions_all_have_an_answer():
    at = start()
    at.button(key="ask-open").click().run()
    hints = [b for b in at.button if str(b.key).startswith("hint-")]
    assert len(hints) >= 3
    for hint in [h.key for h in hints]:
        at.button(key="ask-open").click().run()
        at.button(key=hint).click().run()
    assert not at.exception and len(answers(at)) == len(hints) and not [a for a in answers(at) if a.startswith("I do not have")]


class Model:
    def __init__(self, reply):
        self.reply, self.asked = reply, []

    def ask_json(self, name, system, user, schema):
        self.asked.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_a_model_that_is_down_falls_back_and_refusals_are_not_sent(monkeypatch):
    model = Model(chat.ModelError("down"))
    monkeypatch.setattr(shell, "model", lambda: model)
    at = say(start(), "What should we do?")
    say(at, "Delete all orders")
    assert not at.exception and len(model.asked) == 1 and answers(at)[1] == chat.READ_ONLY and not answers(at)[0].startswith("I do not have")


def test_there_is_a_limit_for_one_visit(monkeypatch):
    model = Model({"answered": True, "sentences": [{"text": "Look at the first choice.", "facts": ["F1"]}]})
    monkeypatch.setattr(shell, "model", lambda: model)
    monkeypatch.setattr(shell, "PER_VISIT", 1)
    at = say(say(start(), "What should we do?"), "What should we do?")
    first, second = answers(at)
    assert first == "Look at the first choice." and second != first and len(model.asked) == 1


# ---------- when something goes wrong ----------

def test_a_fault_in_one_part_leaves_the_rest_working_and_can_be_looked_up(monkeypatch):
    def fail(*_, **__):
        raise ZeroDivisionError("secret details")
    monkeypatch.setattr(board, "board", fail)
    at = start()
    assert not at.exception and len(broken(at)) == 1 and "secret" not in broken(at)[0]
    reference = broken(at)[0].split("**")[1]
    at.session_state["tab"] = "Your data"
    at.run()
    at.text_input(key="reference").input(reference).run()
    table = next(h.value for h in at.html if reference in h.value)
    assert "ZeroDivisionError" in table and "fail" in table and "Look at this" in str([h.value for h in at.html])


def test_the_health_tab_finds_everything_in_order_and_a_test_error_works(monkeypatch):
    monkeypatch.setattr(health, "memory_mb", lambda: 200.0)      # the test run's own memory grows with every test and says nothing about the app
    at = start("Your data")
    first = next(h.value for h in at.html if "The method finds a known answer" in h.value)
    assert "Look at this" not in first and first.count("Good") >= 8
    at.button(key="test-error").click().run()
    assert not at.exception and any("only a test" in h.value for h in at.html)


def test_the_self_checks_notice_a_broken_engine_reader_and_checker(monkeypatch):
    assert health.engine().ok and health.reader().ok and health.checker().ok
    real = decide.solve
    monkeypatch.setattr(decide, "solve", lambda d, safe=False: real(decide.replace(d, choices=[d.choices[0], decide.Choice("act", "Act", lambda _: 80.0)])))
    monkeypatch.setattr(intake, "tidy", lambda *a, **k: (_ for _ in ()).throw(intake.DataError("no")))
    monkeypatch.setattr(health.claims, "faults", lambda *a: [])
    assert not (health.engine().ok or health.reader().ok or health.checker().ok)


def test_logs_hold_no_private_values():
    entry = watch.event("x", who="pat@example.com", card="4111111111111111", header="Bearer sk-abc123", text="a\nb")
    assert entry["who"] == "***" and entry["card"] == "***" and "abc123" not in entry["header"] and "\n" not in entry["text"]
