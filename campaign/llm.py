"""The OpenAI API, used only when a key is set, and a replay of recorded replies for tests.

One request never takes longer than 25 seconds in all, tries included. After three failures in a row nobody waits for a minute."""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .watch import event

LOCAL = ("localhost", "127.0.0.1", "::1")
AGAIN = (408, 409, 429, 500, 502, 503, 504)
SECONDS = 25.0                     # for one request, waiting and trying again included
FAILS, PAUSE = 3, 60.0
PER_DAY = 2_000                    # requests from this copy of the app, so that nobody can run up a bill


class ModelError(RuntimeError):
    """Said in words for the person. It never holds the provider's own message, which can quote parts of a key."""


@dataclass
class Reply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


def key_for(name: str, user: str) -> str:
    """Recordings are matched on the task and its input, so rewording the instructions does not orphan them."""
    return hashlib.sha256(f"{name}\n{user}".encode()).hexdigest()[:20]


def talk_key(messages: list[dict]) -> str:
    """The same for a conversation, without its system prompt."""
    turns = [m for m in messages if m["role"] != "system"]
    return hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest()[:20]


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class OpenAIModel:
    def __init__(self, model: str, record_to: Path | None = None, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.model, self.record_to = model, record_to
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        try:
            address = urlparse(self.base)
            host, _ = address.hostname, address.port
        except ValueError as exc:
            raise ModelError("OPENAI_BASE_URL is not a valid address.") from exc
        if not host or (address.scheme != "https" and not (address.scheme == "http" and host in LOCAL)):
            raise ModelError("OPENAI_BASE_URL must use https, so the key is never sent in the clear.")
        if not self.key:
            raise ModelError("OPENAI_API_KEY is not set (copy .env.example to .env).")
        self.client = client or httpx.Client(timeout=10)
        self.sleep, self.clock = sleep, clock
        self._lock = threading.Lock()
        self._failed, self._open_at, self._day, self._asked = 0, 0.0, "", 0

    def ask_json(self, name: str, system: str, user: str, schema: dict) -> dict:
        """One request whose reply must match `schema`. `name` labels the task."""
        reply = self._ask(name, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                          {"response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}})
        try:
            data = json.loads(reply.text)
            if not isinstance(data, dict):
                raise TypeError
        except (ValueError, TypeError) as exc:
            raise ModelError("The model service sent a reply that could not be read.") from exc
        self._record(key_for(name, user), data)
        return data

    def complete(self, messages: list[dict]) -> Reply:
        """The next turn of a conversation, as text."""
        reply = self._ask("answer", messages, {})
        self._record(talk_key(messages), reply.__dict__)
        return reply

    def _record(self, key: str, value) -> None:
        if self.record_to:
            saved = json.loads(self.record_to.read_text()) if self.record_to.exists() else {}
            saved[key] = value
            self.record_to.write_text(json.dumps(saved, indent=1, sort_keys=True))

    def _allow(self) -> None:
        with self._lock:
            if self.clock() < self._open_at:
                raise ModelError("The model service is not answering, so the built-in answer is used for a minute.")
            today = time.strftime("%Y-%m-%d", time.gmtime())
            if today != self._day:
                self._day, self._asked = today, 0
            if self._asked >= PER_DAY:
                raise ModelError("Today's limit for the model is used up. The built-in answer is used until tomorrow.")
            self._asked += 1

    def _result(self, ok: bool) -> None:
        with self._lock:
            self._failed = 0 if ok else self._failed + 1
            if self._failed >= FAILS:
                self._failed, self._open_at = 0, self.clock() + PAUSE
                event("model paused", "warning", seconds=PAUSE)

    def _ask(self, name: str, messages: list[dict], extra: dict) -> Reply:
        self._allow()
        start = self.clock()
        try:
            reply = self._send({"model": self.model, "messages": messages, **extra}, start)
        except ModelError as exc:
            self._result(False)
            event("model", "warning", task=name, ok=False, ms=round((self.clock() - start) * 1000), reason=str(exc))
            raise
        self._result(True)
        event("model", task=name, ok=True, ms=round((self.clock() - start) * 1000))
        return reply

    def _send(self, body: dict, start: float) -> Reply:
        attempt = 0
        while True:
            left = SECONDS - (self.clock() - start)
            if left <= 0.5:
                raise ModelError("The model service took too long.")
            wait = min(8.0, 0.5 * 2 ** attempt) * random.uniform(0.5, 1.0)      # nosec B311 - spreads tries out, not a secret
            try:
                r = self.client.post(f"{self.base}/chat/completions", headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=left)
            except httpx.InvalidURL as exc:
                raise ModelError("OPENAI_BASE_URL is not a valid address.") from exc
            except httpx.HTTPError as exc:
                reason = "The model service could not be reached."
                if attempt == 2:
                    raise ModelError(reason) from exc
            else:
                if r.status_code == 200:
                    return self._read(r, self.clock() - start)
                reason = f"The model service refused the request (status {r.status_code})."
                if r.status_code not in AGAIN or attempt == 2:
                    raise ModelError(reason + (" Check the API key and model name." if r.status_code in (400, 401, 403, 404) else ""))
                asked = _retry_after(r.headers.get("retry-after"))
                wait = wait if asked is None else asked
            if wait >= SECONDS - (self.clock() - start):
                raise ModelError(reason)
            self.sleep(wait)
            attempt += 1

    @staticmethod
    def _read(r: httpx.Response, seconds: float) -> Reply:
        try:
            data = r.json()
            message = data["choices"][0]["message"]
            if message.get("refusal"):
                raise ModelError("The model declined to answer.")
            usage = data.get("usage") or {}
            return Reply(message["content"] or "", usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), seconds)
        except (ValueError, LookupError, TypeError, AttributeError) as exc:
            raise ModelError("The model service sent a reply that could not be read.") from exc


class ReplayModel:
    """Answers from recorded replies, so tests need no key and cost nothing."""

    def __init__(self, path: Path, model: str = "replay"):
        self.model = model
        self.saved = json.loads(Path(path).read_text())

    def _find(self, key: str):
        found = self.saved.get(key)
        if found is None:
            raise ModelError("No recorded reply for this request: run the live evaluation to record it")
        return found

    def ask_json(self, name: str, system: str, user: str, schema: dict) -> dict:
        return self._find(key_for(name, user))

    def complete(self, messages: list[dict]) -> Reply:
        return Reply(**self._find(talk_key(messages)))
