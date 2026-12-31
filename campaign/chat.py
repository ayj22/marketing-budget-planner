"""Ask Scout AI: answers questions about the page you are on.

Fixed rules answer from the figures on the page. With an OpenAI key a language model may phrase the answer, but each sentence must
name the facts it rests on, and a sentence that says more than its facts is rejected (see claims.py)."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from . import claims, decide, explain
from .claims import Fact
from .decide import about, money, show, signed
from .llm import ModelError

BOT = "Scout AI"                   # change the name here
ASKS = ("What should we do?", "How sure are you?", "What could change the answer?")
READ_ONLY = "I can only read and explain. I cannot change, send or delete anything."
PRIVATE = "I cannot share anything about a single person."
SYSTEM = (f"You are {BOT}, an assistant inside a business app. Answer in at most four short, plain sentences. If the facts do not answer the question, set answered to false. "
          "You cannot take actions.")
GRADE = {1: "weak", 2: "fair", 3: "strong"}

WRITE = re.compile(r"^(please |can you |could you |now |go ahead and )*(delete|truncate|erase|insert|edit|send|e-?mail|remove|(drop|update|change)(?! (in|of|on|for|from|since|over|by)\b))\b", re.I)
PERSON = re.compile(r"\b(e-?mail addresses?|e-?mails? (of|for)|(customer|shopper|user|their) e-?mails?|phone numbers?|home address(es)?|passwords?|card numbers?"
                    r"|names? of (the |our |my )?(shoppers?|customers?|buyers?|people))\b", re.I)
TERMS = (                          # words people ask about: (pattern, name, meaning)
    (r"mix model|\bmmm\b", "A marketing mix model (MMM)", "compares months of spending and sales to estimate what each channel brings in. Past data alone often gives search too much credit, so a real test should correct it."),
    (r"holdout|hold.?back|held back", "A holdout test", "keeps something away from a group chosen at random. The difference between the two groups is what it caused."),
    (r"increment|extra sales|caused sales", "Extra sales", "are sales that would not have happened without the ads, the message or the change."),
    (r"uplift", "Uplift modelling", "predicts what a message changes for each customer. Someone who would buy anyway has no uplift, so a discount there only costs money."),
    (r"a\/?b.?test|split test", "An A/B test", "shows two versions to two random groups and compares them. It proves whether a change works before everyone gets it."),
    (r"likely range|\brange\b|interval|bad case|good case", "The likely range", "is where 8 in 10 results should fall. One in ten may be worse and one in ten better."),
    (r"possible futures|simulat|monte carlo|2,?000", "The 2,000 possible futures", "are 2,000 different draws of the uncertain figures. Every choice is tried against the same ones, so the comparison is fair."),
    (r"classifier|naive bayes|sorter", "The sorter", "is a small model that learned from messages people had labelled. It counts which words belong to which topic."),
    (r"significan|p.?value", "Significant", "means that a difference is too large to be explained by chance alone."),
    (r"act now|test first|check first|lean this way|\bhold\b|verdict|labels? mean", "The label on a suggestion", "says how firm it is. Act now: it comes out ahead in at least 3 of 4 futures and holds in most events. Test first: a small test is worth more "
     "than it costs. Check first: the data has open points. Lean this way: it is the best choice, but not a safe one. Hold: change nothing."),
    (r"worth up to|value of (information|knowing)", "“Worth up to”", "is the most a test could add by changing the decision. A test that costs more than that is not worth running."),
    (r"\broi\b|return on investment", "Return on investment (ROI)", "compares what something brings in with what it costs."),
    (r"\bdots?\b|circles", "The 20 dots", "are 20 equally likely results. Orange ones come out ahead of changing nothing. Many grey ones mean a real chance of losing money."),
    (r"randomi[sz]ed|\brandom\b", "Random", "means that chance decided who got what. Then the groups differ only by what they got, so the difference is its effect."),
)
STOP = set("a an the is are was were be been do does did can could would should will shall i we you they it its this that these those to of for in on at and or with by from our us my me your what which who whom "
           "how why when where there here have has had get gets got give tell show say please about any some much many more most less than as so if not no yes just also then".split())


@dataclass(frozen=True)
class Answer:
    text: str
    source: str = "rules"                       # "rules" or "model"
    facts: tuple = ()
    known: bool = True


@dataclass
class Page:
    """What the person is looking at."""
    name: str
    problem: str
    about: dict                                 # answers on the app itself: data, method, accuracy, limits, tools, start
    notes: dict
    figures: dict
    facts: list
    x: object = None                            # the solved decision, if there is one
    sample: bool = True
    own: Sequence = ()                          # this app's questions: (pattern, text or function of the question)
    items: Sequence = ()                        # names whose figures must not be mixed up
    asks: Sequence = field(default_factory=lambda: ASKS)
    connected: bool = False


def _lower(s: str) -> str:
    return s if s[:2].isupper() else s[:1].lower() + s[1:]


def _keyed(s: str) -> str:
    return " " + re.sub(r"[^a-z0-9$%]+", " ", s.lower()).strip() + " "


def _stem(w: str) -> str:
    return {"lost": "los", "losing": "los", "sold": "sel", "bought": "buy"}.get(w) or re.sub(r"(ing|ed|es|s|ly|al|e)$", "", re.sub(r"ies$", "y", w))


def _telling(s: str) -> list[str]:
    """The words that carry the meaning, without their endings."""
    return list(dict.fromkeys(_stem(w) for w in _keyed(s).split() if w not in STOP))


NEUTRAL = {_stem(w) for w in "team company business manager boss people everyone customer customers shop store today tomorrow week month year now thing things case point way really actually exactly".split()}


def _vocabulary(page: Page) -> set[str]:
    """Every word this page knows something about."""
    said = [f.text for f in facts_of(page)] + [w for name, note in page.notes.items() for w in (name, *note)]
    return NEUTRAL | {w for text in said for w in _telling(text)}


WHOLE = re.compile(r"what (should|can|must|do|would|shall) (we|i|you|they) (do|decide)( now| next| first| here| (about|with) (it|this|that))?\s*([?.!,]|$)|what (to do|now|next)\s*([?.!,]|$)")


def _asker(t: str, page: Page) -> Callable:
    """Tests a question against a pattern. A match on everyday words alone, such as "who" or "how much", counts only when
    this page knows most of the other words too. So "Who won the match?" is not answered with who decides."""
    words = _telling(t)
    known = not words or bool(WHOLE.search(t)) or 2 * len(_vocabulary(page) & set(words)) > len(words)

    def has(pattern: str):
        found = re.search(pattern, t)
        return found if found and (known or _telling(found.group())) else None
    return has


def welcome(page: Page) -> str:
    return "Ask what to do, how sure it is, what could change it, or what a word on this page means."


def unknown(page: Page) -> str:
    return f"I do not have an answer to that. You could ask: {' '.join(page.asks[:3])}"


# ---------- the facts of the page ----------

def facts_of(page: Page) -> list[Fact]:
    """Everything a language model may use, one fact at a time."""
    out = [Fact(f"This app is for this problem: {page.problem}"), *(Fact(f"{k}: {v}") for k, v in page.figures.items()), *claims.as_facts(page.facts)]
    x = page.x
    if x is not None:
        d, b = x.decision, x.best
        out += [Fact(f"The question: {d.question} {d.owner} decides. By when: {_lower(d.due)}. Goal: {_lower(d.goal)}."),
                Fact(f"The suggestion: {b.choice.name}. Label: {x.verdict}. {x.why} {x.against}")]
        out += [Fact(f"To check first: {c}") for c in d.caution]
        out += [Fact(f"Choice “{r.choice.name}”: expected {signed(r.mean)} {d.period}, likely {about(r.low)} to {about(r.high)}, up-front cost {money(r.choice.cost)}, "
                     f"{r.choice.days} days until you know. Can it be undone: {_lower(r.choice.undo)}." + (f" Not allowed: {_lower(r.choice.breaks)}." if r.choice.breaks else ""), r.choice.name) for r in x.rows]
        out += [Fact(f"{i.label}: usually {show(i.mid, i.kind)}, likely {show(i.low, i.kind)} to {show(i.high, i.kind)}. {i.source}. The evidence is {GRADE[i.strength]}.", i.label) for i in d.inputs]
        out += [Fact(f"If this happens: {_lower(s.name)}, the suggestion gives {signed(s.value)}. " + ("It stays the best choice." if s.holds else f"Then “{s.other.name}” is better.")) for s in x.scenarios]
        out += [Fact(f"A possible test for “{v.input.label}”: {_lower(v.test.name)}. It costs {money(v.test.cost)}, takes {v.test.days} days and is worth up to {about(v.worth)}.") for v in x.drivers if v.test]
        out += [Fact(f"Across the likely range of “{v.input.label}”, the result goes from {about(v.low)} to {about(v.high)}.") for v in x.drivers if v.swing > 1]
    return out + [Fact(v) for v in page.about.values()]


# ---------- questions about the app itself ----------

def _about(t: str, page: Page, has: Callable) -> str | None:
    said = page.about
    if has(r"(different|difference|better|compared?|versus|vs)\b.*(dashboard|\bbi\b|tableau|power bi|looker)"):
        return "A dashboard shows what happened. This page ends in a suggested decision: its likely result, its risk, what would change the answer, and who decided."
    if has(r"(who|what) (built|made|created|is behind|wrote|designed)|(built|made|created) (by|this)|your (creator|maker)"):
        return "Ayush Jain built this as a personal project, with AI assistance (Claude Code). It uses no employer's data or code."
    if has(r"privacy|\b(do|are|will) you (store|save|track|record|send|keep|share|sell)|who (else )?(can )?sees?\b|\b(safe|secure|security|protected|gdpr|compliant|confidential|private)\b"
           r"|what (happens|do you do) (to|with) (my|our)|where does (my|our) (data|file) go|cookies?\b"):
        return "Your file is read into memory for this visit only and is never saved. " + ("Your question and the facts on this page go to the OpenAI API." if page.connected else "Nothing is sent anywhere.")
    if has(r"(what|which|format|need|require|columns?).*\b(data|columns?|file|csv|format)\b|\b(columns?|file format)\b|how (do|can|should) i (upload|load|send)|\bupload\b|(my|our) (own )?(data|company|file|numbers|figures)\b"):
        return f"{'Yes. ' if has(r'^(can|could|may|is it)') else ''}{said['data']}"
    if has(r"(real|actual|live|true|fake|invented|made.?up|synthetic|dummy|sample) (data|company|shop|customers?|figures|numbers|business)|data (real|fake|invented|from)|is (this|it|the data) (real|fake)|where (does|do|is|are) the (data|numbers|figures)"):
        return ("No. This is generated sample data with known answers, so the method can be checked against the truth. Open “Your data” to use your own file." if page.sample
                else "These figures come from the file you sent. Open “Your data” to see what was checked.")
    if has(r"tech(nology| stack|nical)|which (tools|language|framework)|built with|\b(python|streamlit|javascript)\b|how (was|is) (this|it) (built|made)"):
        return said["tools"]
    if has(r"(chat ?gpt|openai|claude|\bllm|language model|\bai\b).*(you|this|here|use|behind)|(use|using|uses|run|runs|based) .*(chat ?gpt|openai|claude|\bllm|language model|\bai\b)|are you (an? )?(ai|bot|real|human|person)"):
        return ("A language model phrases my answers from the figures on this page. Each sentence is checked against the facts it names." if page.connected
                else "Fixed rules answer from the figures on this page. With an OpenAI key, a language model phrases the answer and every figure is checked.")
    if has(r"(what|which).*(limitations?|limits?\b(?! is| on|\?$)|weakness(es)?|not do\b|cannot do|can.?t do)|what is missing|what can.t|limits of (this|it)|shortcoming|when (is|does) (it|this) (wrong|fail)"):
        return said["limits"]
    if has(r"how (accurate|good|reliable|often (is it )?(right|correct))|accura(cy|te)|\bscorecard\b|(was|is|has) (it|this) (been )?(tested|checked|validated)|does (it|this) (really )?work\b"):
        return said["accuracy"]
    if has(r"(anyone|anybody|who|companies|people) (is |are )?(using|uses?) (this|it)|in production|production.ready|live customers"):
        return "No. This is a portfolio project, not a product in use. " + said["limits"]
    if has(r"(changed|new|different|happened).*(since|yesterday|last (week|month|time))|what.s new"):
        return "The app reads one file at a time and keeps no earlier one, so it cannot compare with last week. Decisions you record are kept with their forecast."
    if has(r"(start|begin)\b|where (do|should) i|how (do|does|can|should) (i|we|this|it) (use|work)\b|walk me|\btour\b|get going"):
        return said["start"]
    if has(r"how (is|are|was|were|do you|does it|did you).*(calculat|comput|work(ed)? out|measur|estimat|determin)|\bformula\b|\bmethod\b|what is the math|how do you (know|get)"):
        return said["method"]
    if has(r"source code|github|see the code|repository"):
        return "The code of each app is on GitHub under ayj22."
    if has(r"contact (him|you|them|ayush|the (author|maker))|get in touch|\bhire|resume|\bcv\b|linkedin"):
        return "Write to Ayush Jain on LinkedIn: linkedin.com/in/syayush."
    return None


def _explained(t: str, page: Page) -> str | None:
    """A figure or section of the page that is asked about by its name."""
    q = _keyed(t)
    notes = {**page.notes, **explain.SHELL, **(explain.BOARD if re.search(r"mean|explain|section|\bcard\b", t) else {})}
    names = [n for n in {**notes, **page.figures} if len(n) > 3 and _keyed(n) in q]
    if not names:
        return None
    name = max(names, key=len)
    said = f"{name} is {page.figures[name]} right now. " if name in page.figures else ""
    return (said + " ".join(notes.get(name, ()))).strip()


# ---------- questions about the decision ----------

def _named_choice(t: str, x):
    """The choice a question names, when it names one clearly."""
    words = set(_telling(t))
    best, second = (None, 0.0), 0.0
    for r in x.rows:
        mine = set(_telling(r.choice.name.split(":")[0])) - {"keep"}
        score = len(mine & words) / (len(mine) or 1) if len(mine & words) >= min(2, len(mine)) else 0.0
        if score > best[1]:
            best, second = (r, score), best[1]
        else:
            second = max(second, score)
    return best[0] if best[1] >= 0.5 and best[1] > second else None


def _decision(t: str, x, has: Callable) -> str | None:
    q = _keyed(t)
    d, b = x.decision, x.best
    label = f"{x.verdict}: {_lower(b.choice.name)}."
    for s in x.scenarios:
        if sum(len(w) > 4 and f" {w} " in q for w in _keyed(s.name).split()) > 1:
            return (f"If this happens ({_lower(s.name)}), the suggestion gives {signed(s.value)}. " + ("It would still be the best choice." if s.holds else f"“{s.other.name}” would be better."))
    if has(r"do nothing|nothing changes|ignore (it|this)|(don.t|do not|not) (do anything|act)|leave (it|things) (alone|as)|if we wait"):
        return ("That is the suggestion. " + x.against if x.nothing else
                f"Changing nothing is the $0 line that every choice is compared with. You would give up about {about(b.mean)} {d.period}, the expected result of “{b.choice.name}”.")
    if has(r"what if|scenario|go(es)? wrong|differently"):
        return " ".join(f"{s.name}: {signed(s.value)}{'' if s.holds else f', and “{s.other.name}” becomes better'}." for s in x.scenarios)
    if has(r"\bcheck(s|ed)? first|open points?|before (we|i) (act|start)") and d.caution:
        return "Check these points first: " + " ".join(d.caution)
    if has(r"\btests?\b|find out|experiment|before (we|i) (commit|decide)"):
        if x.test:
            v = x.test
            return f"Yes, one is worth running first: {_lower(v.test.name)}. It costs {money(v.test.cost)}, takes {v.test.days} days and is worth up to {about(v.worth)}."
        return "No test is worth its cost right now. The answer would be unlikely to change the decision."
    if has(r"chang\w* (the |this |my |your )?(answer|result|decision|mind|suggestion)|could change|driv(es?|ers?)|sensitiv|matters? (the )?most|most important|depends?\b|\bflip|biggest (factor|lever|input)"):
        v = x.drivers[0] if x.drivers else None
        if v is None or v.swing <= 1:
            return "Nothing moves the result, because the suggestion is to change nothing. " + x.against
        return f"The input that matters most is “{v.input.label}”. Across its likely range the result goes from {about(v.low)} to {about(v.high)}. {x.against}"
    if has(r"biggest risk|main risk|\brisks?\b|worst|reason not|downside|\blose\b|go(es)? wrong|\bcatch\b|doubt|against (it|this)"):
        bad = min(x.scenarios, key=lambda s: s.value, default=None)
        return (x.against + ("" if x.nothing else f" A bad case is {about(b.low)}.") + (f" The worst event tried is “{_lower(bad.name)}”: {signed(bad.value)}." if bad and not x.nothing else ""))
    if has(r"\bsure\b|confiden|certain|trust|believe|how likely|chances?\b|probab|\bodds\b"):
        if x.nothing:
            return f"The suggestion is to change nothing. {x.against}"
        weak = sum(i.strength == 1 for i in d.inputs)
        return (f"It comes out ahead in {decide.chance(b.ahead)} of the futures tried. A bad case is {about(b.low)} and a good case is {about(b.high)}. {x.why} "
                f"{weak} of {len(d.inputs)} inputs are starting assumptions." + (" Check first: " + " ".join(d.caution) if d.caution else ""))
    if has(r"second.?best|runner.?up|next best|plan b"):
        other = sorted((r for r in x.rows if r is not b and not r.choice.breaks), key=lambda r: -r.mean)
        return f"The next best is “{other[0].choice.name}”, with {signed(other[0].mean)} {d.period}." if other else None
    named = _named_choice(t, x)
    if named and (has(r"\bwhy not\b|instead|what about|how about|should|would|\bif we\b|worth|better|compare") or named is not b):
        r = named
        if r is b:
            return f"That is the suggestion. {x.why}"
        if r is x.rows[0]:
            return f"“{r.choice.name}” is the $0 line that every choice is compared with. The suggestion is expected to bring {signed(b.mean)} {d.period}."
        return (f"“{r.choice.name}” is expected to bring {signed(r.mean)} {d.period}, against {signed(b.mean)} for the suggestion." + (f" It is not allowed: {_lower(r.choice.breaks)}." if r.choice.breaks else ""))
    if has(r"option|choices?\b|alternative|compare|instead|what else"):
        return "The choices are: " + "; ".join(f"{r.choice.name} ({signed(r.mean)}{', not allowed: ' + _lower(r.choice.breaks) if r.choice.breaks else ''})" for r in x.rows) + "."
    if has(r"evidence|\bsources?\b|based on|assum|\binputs?\b"):
        return "The result rests on: " + "; ".join(f"{_lower(i.label)} {show(i.mid, i.kind)} ({GRADE[i.strength]} evidence)" for i in d.inputs) + "."
    if has(r"undo|undone|revers|go back|stop it"):
        return f"“{b.choice.name}”: {_lower(b.choice.undo)}."
    if has(r"how long|how (soon|quick|fast|many (days|weeks))|\bwhen (will|do) (we|i) (know|see)|time to"):
        return f"About {b.choice.days} days until you know whether “{b.choice.name}” worked. The result is counted {d.period}." if b.choice.days else f"The result is counted {d.period}."
    if has(r"side effects?|consequence|affect(s|ed)? (other|else)"):
        return "Plan for these: " + " ".join(d.side_effects)
    if has(r"\brules?\b|constraint|guardrail"):
        return "The suggestion keeps to these rules: " + "; ".join(_lower(r) for r in d.rules) + "."
    if has(r"\bwatch\b|monitor|track|keep an eye|after (we|i) decide"):
        return "Watch these: " + "; ".join(_lower(w) for w in d.watch) + "."
    if has(r"how much|\bcosts?\b|\bprice\b|\bbudget\b|worth\b|\bprofit\b|\bgain\b|expected"):
        return (f"“{b.choice.name}” costs {money(b.choice.cost)} up front and is expected to bring {about(b.mean)} {d.period}, likely between {about(b.low)} and {about(b.high)}." if not x.nothing
                else f"Changing nothing costs nothing. {x.why}")
    if has(r"\bwho\b|\bwhen\b|deadline|owner|approv|responsible|in charge|sign.?off"):
        return f"{d.owner} decides. By when: {_lower(d.due)}. The app only suggests, and it keeps who decided and why."
    if has(r"should|recommend|suggest|\bdo\b|action|best|\bwhy\b|decid|\bnext\b|answer|summar|in short|overview|new to|like i|simple|bottom line|takeaway"):
        if x.nothing:
            return f"{label} No allowed choice is expected to do better {d.period}. {x.against}"
        first = " Check first: " + " ".join(d.caution) if d.caution else ""
        return f"{label} It is expected to bring {about(b.mean)} {d.period}, and it comes out ahead in {decide.chance(b.ahead)} of the futures tried. {x.why if has('why') else x.against}{first}"
    return None


def _found(t: str, page: Page) -> tuple[str, tuple] | None:
    """The facts of the page that share the rarest words with the question."""
    words, known = _telling(t), claims.as_facts(page.facts)
    if not words or not known:
        return None
    bags = [set(_telling(f.text)) for f in known]
    seen = {w: sum(w in bag for bag in bags) for w in words}
    if not any(0 < n <= max(1, len(known) // 3) for n in seen.values()):
        return None
    scores = [sum(1 / seen[w] for w in words if w in bag) for bag in bags]
    top = max(scores)
    if sum(w in bags[scores.index(top)] for w in words) < min(2, len(words)):
        return None
    hits = [f for f, s in zip(known, scores) if s >= 0.75 * top][:2]
    return " ".join(f.text.rstrip(".") + "." for f in hits), tuple(hits)


def rules(question: str, page: Page) -> Answer:
    """An answer without a language model. It never guesses: an unclear question gets a hint instead."""
    t = question.lower().replace("’", "'").strip()
    if WRITE.search(t):
        return Answer(READ_ONLY)
    if PERSON.search(t):
        return Answer(PRIVATE)
    if re.search(r"^(hi|hello|hey|help|thanks|thank you)\b[\s!.]*$|what can (you|i) (do|ask)|who are you", t):
        return Answer(f"I am {BOT}. {welcome(page)} For example: {page.asks[0]}")
    for pattern, say in page.own:
        if re.search(pattern, t):
            text = say(t) if callable(say) else say
            if text:
                return Answer(text)
    asks_word = re.search(r"\bwhat(?:'s| is| are| does| do)\b|\bmeans?\b|\bmeaning\b|\bexplain\b|\bdefine\b", t)
    said = _explained(t, page)
    if said and not (re.search(r"\bshould\b", t) and page.x is not None):
        return Answer(said)
    if re.search(r"(what|which) problem|\bpurpose\b|what (is|does) (this|it) (app|tool|page|for|do)|^what is this\??$|why (does )?(this|it) (app|exist)", t):
        return Answer(f"This app is for this problem: {page.problem}")
    if asks_word:
        term = next((f"{name} {meaning}" for pattern, name, meaning in TERMS if re.search(pattern, t)), None)
        if term and not re.search(r"\b(our|your|the) (result|roi|return)\b", t):
            return Answer(term)
    has = _asker(t, page)
    text = _about(t, page, has)
    if text:
        return Answer(text)
    found = _found(t, page)
    strong = found and len(_telling(t)) >= 2 and re.search(r"how many|how much|which|what share|how often|\bwho (has|gets|owns)\b", t)
    if strong:
        return Answer(found[0], facts=found[1])
    if page.x is not None:
        text = _decision(t, page.x, has)
        if text:
            return Answer(text)
    elif re.search(r"should|recommend|suggest|\bdo\b|best|summar|next|happening|overview", t) and page.facts:
        return Answer(" ".join(f.text.rstrip(".") + "." for f in claims.as_facts(page.facts)[:3]))
    if found:
        return Answer(found[0], facts=found[1])
    return Answer(unknown(page), known=False)


def reply(question: str, page: Page, model: Callable | None = None, earlier: Sequence[tuple[str, str]] = ()) -> Answer:
    """The answer to show. Refusals never reach the model, and the built-in answer is always there as a fallback."""
    question = question.strip()[:300]
    fixed = rules(question, page)
    if model is None or fixed.text in (READ_ONLY, PRIVATE):
        return fixed
    notes = [Fact(f"Meaning of {n}: {' '.join(v)}") for n, v in {**page.notes, **explain.BOARD}.items() if _keyed(n) in _keyed(question)]
    names = [*page.items, *([r.choice.name for r in page.x.rows] + [i.label for i in page.x.decision.inputs] if page.x is not None else [])]
    try:
        found = claims.ask(model, "chat", SYSTEM, question, [*facts_of(page), *notes], names, earlier)
    except ModelError:
        return fixed
    return Answer(" ".join(found[0]), "model", tuple(found[1])) if found else fixed
