"""Text from a language model may say nothing beyond the facts it names, and a slow or broken service never stops the page."""
import json

import httpx
import pytest

from campaign import claims, llm
from campaign.claims import Fact
from campaign.llm import ModelError, OpenAIModel

FACTS = {"F1": Fact("Social brings $3.00 for each $1", "Social"), "F2": Fact("Search brings $1.44 for each $1", "Search"), "F3": Fact("512 messages came in, 7% more than last week"),
         "F4": Fact("Three of four shops are open")}


def wrong(text, *facts):
    return claims.faults([{"text": text, "facts": list(facts)}], FACTS)


@pytest.mark.parametrize("text, facts", [("Social brings $3.00 for each $1.", ["F1"]), ("Social brings $3 and Search $1.44 for each $1.", ["F1", "F2"]), ("There were 512 messages, 7 % more.", ["F3"]),
                                         ("Three of four shops are open.", ["F4"])])
def test_sentences_covered_by_their_facts_pass(text, facts):
    assert not wrong(text, *facts)


@pytest.mark.parametrize("text, facts", [
    ("Search brings $3.00 for each $1.", ["F1", "F2"]),             # the figure of another channel
    ("Social brings $4.00.", ["F1"]), ("512% more came in.", ["F3"]), ("$512 came in.", ["F3"]), ("7 messages came in.", ["F3"]),
    ("Social brings three dollars.", ["F1"]), ("Messages doubled.", ["F3"]), ("Half of the shops are open.", ["F4"]),
    ("Social is strong.", []), ("Social is strong.", ["F9"]), ("Social grew.", ["F2"])])
def test_sentences_that_say_more_are_stopped(text, facts):
    assert wrong(text, *facts)


class Scripted:
    """Gives these answers one after the other and remembers what it was asked."""
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def ask_json(self, name, system, user, schema):
        self.asked.append(user)
        return self.answers.pop(0)


def says(text, *facts, answered=True):
    return {"answered": answered, "sentences": [{"text": text, "facts": list(facts)}]}


def test_a_rejected_draft_gets_one_more_try_and_the_reason():
    model = Scripted(says("Social brings $9.", "F1"), says("Social brings $3.00.", "F1"))
    text, used = claims.ask(model.ask_json, "chat", "", "How is social?", list(FACTS.values()))
    assert text == ["Social brings $3.00."] and used == [FACTS["F1"]] and "was rejected: $9" in model.asked[1]


def test_after_two_bad_drafts_the_facts_are_the_brief():
    facts = ["Sales were 5", "Returns were 2"]
    out = claims.brief(Scripted(says("Sales rose 999%.", "F1"), says("Sales rose 998%.", "F1")), facts)
    assert out == {"headline": "Sales were 5", "points": ["Returns were 2"], "source": "facts"} == claims.brief(None, facts)
    assert claims.brief(Scripted(says("Sales were 5.", "F1")), facts)["source"] == "model"


@pytest.mark.parametrize("reply", [{}, {"answered": True, "sentences": "x"}, {"answered": True, "sentences": [1, {"text": ""}]}, says("Fine.", "F1", answered=False)])
def test_an_odd_reply_is_no_answer(reply):
    assert claims.ask(Scripted(reply).ask_json, "chat", "", "?", list(FACTS.values())) is None


# ---------- the connection ----------

class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def connect(monkeypatch, handler, clock=None, **env):
    monkeypatch.setenv("OPENAI_API_KEY", env.get("key", "sk-test"))
    monkeypatch.setenv("OPENAI_BASE_URL", env.get("base", "https://model.example/v1"))
    clock = clock or Clock()
    return OpenAIModel("m", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=clock.sleep, clock=clock), clock


def good(content='{"a": 1}'):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 3, "completion_tokens": 4}})


def test_a_short_fault_is_tried_again(monkeypatch):
    left = [httpx.Response(503), httpx.Response(429, headers={"retry-after": "2"}), good()]
    model, clock = connect(monkeypatch, lambda r: left.pop(0))
    assert model.ask_json("t", "s", "u", {}) == {"a": 1} and not left and clock.now >= 2


def test_nobody_waits_longer_than_the_limit(monkeypatch):
    clock = Clock()

    def slow(request):
        clock.now += 11
        return httpx.Response(503)
    model, _ = connect(monkeypatch, slow, clock)
    with pytest.raises(ModelError):
        model.ask_json("t", "s", "u", {})
    assert clock.now <= llm.SECONDS + 11
    model, clock = connect(monkeypatch, lambda r: httpx.Response(429, headers={"retry-after": "600"}))
    with pytest.raises(ModelError):
        model.ask_json("t", "s", "u", {})
    assert clock.now == 0


def test_after_three_failures_the_service_is_left_alone_for_a_minute(monkeypatch):
    asked = []
    model, clock = connect(monkeypatch, lambda r: asked.append(1) or httpx.Response(401, text="wrong key sk-abc"))
    for _ in range(3):
        with pytest.raises(ModelError, match="status 401") as found:
            model.ask_json("t", "s", "u", {})
        assert "sk-abc" not in str(found.value)
    with pytest.raises(ModelError, match="for a minute"):
        model.ask_json("t", "s", "u", {})
    assert len(asked) == 3
    clock.now += llm.PAUSE + 1
    with pytest.raises(ModelError, match="status 401"):
        model.ask_json("t", "s", "u", {})


def test_there_is_a_limit_for_a_day(monkeypatch):
    monkeypatch.setattr(llm, "PER_DAY", 2)
    model, _ = connect(monkeypatch, lambda r: good())
    assert model.ask_json("t", "s", "u", {}) and model.ask_json("t", "s", "u", {})
    with pytest.raises(ModelError, match="Today's limit"):
        model.ask_json("t", "s", "u", {})


@pytest.mark.parametrize("content", ["not json", "[1]", ""])
def test_a_reply_that_cannot_be_read_is_an_error_in_words(monkeypatch, content):
    model, _ = connect(monkeypatch, lambda r: good(content))
    with pytest.raises(ModelError, match="could not be read"):
        model.ask_json("t", "s", "u", {})


@pytest.mark.parametrize("env", [{"key": ""}, {"base": "http://model.example"}, {"base": "https://"}, {"base": "https://model.example:x"}])
def test_wrong_settings_are_refused_before_the_key_leaves(monkeypatch, env):
    with pytest.raises(ModelError):
        connect(monkeypatch, lambda r: good(), **env)


def test_recorded_replies_can_be_played_back(monkeypatch, tmp_path):
    path = tmp_path / "replies.json"
    model, _ = connect(monkeypatch, lambda r: good())
    model.record_to = path
    model.ask_json("t", "s", "u", {})
    reply = model.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    assert reply.input_tokens == 3
    replay = llm.ReplayModel(path)
    assert replay.ask_json("t", "other instructions", "u", {}) == {"a": 1} and replay.complete([{"role": "user", "content": "u"}]).text == '{"a": 1}'
    with pytest.raises(ModelError, match="No recorded reply"):
        replay.ask_json("t", "s", "new", {})
    assert set(json.loads(path.read_text())) == {llm.key_for("t", "u"), llm.talk_key([{"role": "user", "content": "u"}])}
