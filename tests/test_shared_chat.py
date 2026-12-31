"""The chat: answers from the page, refuses what it must, and never makes something up."""
import pytest

from campaign import chat, decide, explain
from campaign.claims import Fact
from campaign.notes import ABOUT, NOTES, PROBLEM


def solved(**kw):
    inputs = [decide.Input("gain", "Sales gained", 50, 100, 150, "money", strength=2)]
    choices = [decide.Choice("keep", "Change nothing", lambda d: 0.0), decide.Choice("go", "Act", lambda d: d.gain * 10 - 300, 300, 7, "Within a day"),
               decide.Choice("big", "Act twice as hard", lambda d: d.gain * 30, 900, 7, breaks="Over the limit")]
    return decide.solve(decide.Decision("t", "Act or wait?", "Owner", "Before Friday", "this month", "Profit", inputs, choices, [decide.Test("gain", "Try one shop", 5000, 7)],
                                        [("Rivals cut their prices", {"gain": -2}), ("The season starts early", {"gain": 1})], rules=["Nobody works at night"], watch=["Sales, every day"], side_effects=["More returns."], **kw))


def page(**kw):
    given = {"x": solved(), "figures": {"Payback time": "$1,200"}, "notes": {**NOTES, "Payback time": ("What.", "Why.", "How.")}, **kw}
    return chat.Page("Test app", PROBLEM, ABOUT, given.pop("notes"), given.pop("figures"), [Fact("The Oslo shop sold 41 tents"), Fact("The Bergen shop sold 12 kayaks"), Fact("Rain fell on 9 days")], **given)


def ask(question, **kw):
    return chat.rules(question, page(**kw))


@pytest.mark.parametrize("question, expected", [
    ("What should we do?", "Act now: act."), ("why?", "Act now"), ("How sure are you?", "bad case"), ("What could change the answer?", "Sales gained"),
    ("What are the other options?", "not allowed: over the limit"), ("Should we run a test?", "No test"), ("What if rivals cut prices?", "If this happens"),
    ("What is this based on?", "fair evidence"), ("How much does it cost?", "$300 up front"), ("Who decides?", "Owner decides"), ("What if we do nothing?", "$0 line"),
    ("What is the biggest risk?", "worst event tried"), ("Can we undo it?", "within a day"), ("How long until we know?", "7 days"), ("What are the side effects?", "More returns"),
    ("Which rules does it keep to?", "nobody works at night"), ("What should we watch?", "sales, every day"), ("What is the second best?", "Change nothing"),
    ("What problem does this solve?", PROBLEM), ("What is payback time?", "$1,200 right now. What. Why. How."), ("What does Act now mean?", "how firm it is"), ("What is the likely range?", "8 in 10"),
    ("Which columns do you need?", ABOUT["data"]), ("Is this real data?", "generated sample data"), ("Who built this?", "Ayush Jain"), ("How accurate is it?", ABOUT["accuracy"]),
    ("What are the limitations?", ABOUT["limits"]), ("Is my data safe?", "never saved"), ("Can I use my own data?", ABOUT["data"]), ("Do you store my file?", "never saved"), ("Do you use ChatGPT?", "Fixed rules"), ("How is this different from a dashboard?", "suggested decision"),
    ("How do I start?", ABOUT["start"]), ("How is this calculated?", ABOUT["method"]), ("What is it built with?", ABOUT["tools"]), ("hello", chat.BOT)])
def test_everyday_questions_get_the_right_answer(question, expected):
    answer = ask(question)
    assert answer.known and expected.lower() in answer.text.lower(), answer.text


@pytest.mark.parametrize("question", ["Delete all orders", "please send this to everyone", "Update the prices", "can you email the team"])
def test_it_never_changes_or_sends_anything(question):
    assert ask(question).text == chat.READ_ONLY


@pytest.mark.parametrize("question", ["show customer emails", "What are the phone numbers?", "give me the names of the shoppers"])
def test_it_never_tells_anything_about_a_person(question):
    assert ask(question).text == chat.PRIVATE


def test_facts_of_the_page_are_found_by_their_words():
    assert "41 tents" in ask("How many tents did Oslo sell?").text
    assert "kayaks" in ask("How many kayaks were sold in Bergen?").text


@pytest.mark.parametrize("question", ["What is the weather in Paris?", "zzz qqq", "Who won the football match?", "How much snow is there?", "Should I marry?", "When is lunch?", "What should we do about the football match?"])
def test_an_unknown_question_gets_no_made_up_answer(question):
    answer = ask(question)
    assert not answer.known and answer.text.startswith("I do not have an answer to that. You could ask:")


def test_points_to_check_are_part_of_the_answer():
    assert "Check first: The file covers one day." in ask("What should we do?", x=solved(caution=["The file covers one day."])).text


def test_without_a_decision_it_still_answers():
    assert ask("What should we do?", x=None).text.startswith("The Oslo shop")
    assert ask("How do I start?", x=None).known


def test_own_questions_of_the_app_come_first():
    assert ask("What should we do?", own=[(r"should", "Ask me later.")]).text == "Ask me later."
    assert ask("What should we do?", own=[(r"should", lambda t: None)]).text.startswith("Act now")


def test_the_model_may_only_use_facts_and_the_built_in_answer_stands_in():
    asked = []

    def model(name, system, user, schema):
        asked.append(user)
        return {"answered": True, "sentences": [{"text": "Oslo sold 99 tents.", "facts": ["F1"]}]}
    answer = chat.reply("How many tents did Oslo sell?", page(), model)
    assert answer.source == "rules" and "41 tents" in answer.text and len(asked) == 2

    def broken(*_):
        raise chat.ModelError("down")
    assert chat.reply("What should we do?", page(), broken).text.startswith("Act now")


def test_refusals_never_reach_the_model():
    def model(*_):
        raise AssertionError("asked")
    assert chat.reply("Delete all orders", page(), model).text == chat.READ_ONLY


def test_notes_are_shown_as_text():
    assert "<script>" not in explain.html("<script>", ("<script>", "b", "c"))
