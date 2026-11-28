"""Warm ``agy acp`` session reuse.

Hermes sends the whole OpenAI-shaped history on every call. A cold call starts ``agy acp``, opens a session and
sends that whole history; the reply then sits in agy's own session history. Instead of throwing that process away,
:class:`WarmPool` parks it. On the next call, if the incoming history is exactly what the parked session has
already seen, followed by agy's own reply and then only new non-assistant messages (tool results, a new user turn),
only those new messages are sent to the parked session, so agy's backend can serve the old context from cache.

Anything else (history edited or compressed, a retry of the same request, a reply that came from a fallback model,
a different model/effort/tool list/cwd) is a miss, and the caller takes the cold path. A miss never changes what
the model sees; it only loses the speed-up.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import os
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

WARM_SESSIONS_ENV_VAR = "HERMES_ANTIGRAVITY_ACP_WARM_SESSIONS"
WARM_TTL_ENV_VAR = "HERMES_ANTIGRAVITY_ACP_WARM_TTL_SECONDS"
DEFAULT_WARM_SESSIONS = 2
DEFAULT_WARM_TTL_SECONDS = 900.0
_REAPER_INTERVAL_SECONDS = 30.0
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_REPLY_TEXT_COMPARE_CHARS = 120


def warm_capacity() -> int:
    """Max idle warm sessions kept (``HERMES_ANTIGRAVITY_ACP_WARM_SESSIONS``; 0 disables reuse)."""
    raw = os.environ.get(WARM_SESSIONS_ENV_VAR, "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_WARM_SESSIONS
    except ValueError:
        return DEFAULT_WARM_SESSIONS


def warm_ttl_seconds() -> float:
    raw = os.environ.get(WARM_TTL_ENV_VAR, "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_WARM_TTL_SECONDS
    except ValueError:
        return DEFAULT_WARM_TTL_SECONDS


class ACPConnection:
    """One ``agy acp`` child process with stdout/stderr pump threads and a JSON-RPC id counter."""

    def __init__(self, proc: Any) -> None:
        self.proc = proc
        self.inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        self.stderr_tail: deque[str] = deque(maxlen=40)
        self.session: dict[str, Any] = {}
        self.session_id = ""
        self.init_result: Any = None
        self._next_id = 0
        self._closed = False
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        self.stderr_pump = threading.Thread(target=self._pump_stderr, daemon=True)
        self.stderr_pump.start()

    def _pump_stdout(self) -> None:
        for line in self.proc.stdout or ():
            try:
                self.inbox.put(json.loads(line))
            except Exception:
                self.inbox.put({"raw": line.rstrip("\n")})

    def _pump_stderr(self) -> None:
        for line in self.proc.stderr or ():
            self.stderr_tail.append(line.rstrip("\n"))

    def next_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def alive(self) -> bool:
        return not self._closed and self.proc.poll() is None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.proc.terminate()
            self.proc.wait(timeout=2)
        except Exception:
            with contextlib.suppress(Exception):
                self.proc.kill()


def _canonical_arguments(arguments: Any) -> Any:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except ValueError:
            return arguments.strip()
    return arguments if arguments is not None else {}


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)


def _image_refs(content: Any) -> list[str]:
    refs = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                image = item.get("image_url")
                url = image.get("url") if isinstance(image, dict) else image
                refs.append(hashlib.sha256(str(url).encode("utf-8")).hexdigest()[:16])
    return refs


def _tool_call_names(message: dict[str, Any]) -> tuple[str, ...]:
    names = []
    for call in message.get("tool_calls") or ():
        if isinstance(call, dict):
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            names.append(str(fn.get("name") or ""))
    return tuple(names)


def message_payload(message: Any) -> dict[str, Any]:
    """The parts of a message that matter for reuse (role, text, images, tool calls/results); ids and extras dropped."""
    if not isinstance(message, dict):
        return {"role": "?", "content": repr(message)}
    calls = []
    for call in message.get("tool_calls") or ():
        if isinstance(call, dict):
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            calls.append([str(fn.get("name") or ""), _canonical_arguments(fn.get("arguments"))])
    payload = {
        "role": str(message.get("role") or ""),
        "content": _content_text(message.get("content")).strip(),
        "images": _image_refs(message.get("content")),
        "tool_calls": calls,
        "tool_call_id": str(message.get("tool_call_id") or ""),
        "name": str(message.get("name") or ""),
    }
    return payload


def payload_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def message_key(message: Any) -> str:
    """Stable digest of :func:`message_payload`."""
    return payload_key(message_payload(message))


_DIFF_SNIPPET_CHARS = 60


def describe_change(old: dict[str, Any] | None, new: dict[str, Any]) -> str:
    """Short description of how a message changed: field, lengths, first differing offset and snippets."""
    if not isinstance(old, dict):
        return f"role={new.get('role')}"
    fields = [k for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
    parts = [f"role={old.get('role')}->{new.get('role')}" if old.get("role") != new.get("role") else f"role={new.get('role')}"]
    parts.append("fields=" + ",".join(fields))
    if "content" in fields:
        a, b = str(old.get("content") or ""), str(new.get("content") or "")
        offset = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        lo = max(0, offset - 20)
        parts.append(f"len={len(a)}->{len(b)}")
        parts.append(f"at={offset}")
        parts.append(f"old={a[lo:offset + _DIFF_SNIPPET_CHARS]!r}")
        parts.append(f"new={b[lo:offset + _DIFF_SNIPPET_CHARS]!r}")
    for key in ("tool_calls", "tool_call_id", "name", "images"):
        if key in fields:
            parts.append(f"{key}: {str(old.get(key))[:80]!r}->{str(new.get(key))[:80]!r}")
    return " ".join(parts)


def _collapse(text: str) -> str:
    return " ".join(str(text or "").split())


def reply_signature(reply_text: str) -> tuple[tuple[str, ...], str]:
    """``(tool names, visible text)`` of a raw agy reply, to recognise it when Hermes echoes it back."""
    names = []
    for block in _TOOL_CALL_BLOCK_RE.findall(reply_text or ""):
        try:
            payload = json.loads(block)
        except ValueError:
            names.append("?")
            continue
        fn = payload.get("function") if isinstance(payload, dict) and isinstance(payload.get("function"), dict) else {}
        names.append(str(fn.get("name") or (payload.get("name") if isinstance(payload, dict) else "") or ""))
    visible = _TOOL_CALL_BLOCK_RE.sub(" ", reply_text or "")
    return tuple(names), _collapse(visible)


def assistant_matches(message: dict[str, Any], signature: tuple[tuple[str, ...], str]) -> bool:
    """Whether Hermes's stored assistant message is the reply agy gave (tool names equal, text agrees)."""
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    names, text = signature
    if "?" not in names and _tool_call_names(message) != names:
        return False
    stored = _collapse(_TOOL_CALL_BLOCK_RE.sub(" ", _content_text(message.get("content"))))
    if stored == text:
        return True
    if not stored or not text:
        return bool(names)  # tool-call-only reply: Hermes may keep no text, or agy's preamble text
    n = _REPLY_TEXT_COMPARE_CHARS
    return stored[:n] == text[:n] or stored.startswith(text[:n]) or text.startswith(stored[:n])


@dataclass
class WarmSession:
    conn: ACPConnection
    config_key: str
    seen_keys: list[str]
    reply: tuple[tuple[str, ...], str]
    model_key: str = ""
    seen_payloads: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 1
    created: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)


def match_delta_start(ws: WarmSession, messages: list[dict[str, Any]]) -> tuple[int | None, str]:
    """Index of the first new message if ``messages`` extends ``ws``'s history, else ``(None, reason)``."""
    seen = ws.seen_keys
    n = len(seen)
    if len(messages) < n + 2:
        return None, "no-new-messages"
    for idx in range(n):
        payload = message_payload(messages[idx])
        if payload_key(payload) != seen[idx]:
            old = ws.seen_payloads[idx] if idx < len(ws.seen_payloads) else None
            return None, f"history-changed@{idx}/{n}[{describe_change(old, payload)}]"
    if not assistant_matches(messages[n], ws.reply):
        return None, "reply-differs"
    delta = messages[n + 1 :]
    if any(isinstance(m, dict) and m.get("role") == "assistant" for m in delta):
        return None, "foreign-assistant"
    return n + 1, "hit"


class WarmPool:
    """Process-wide pool of idle warm sessions (LRU, capped, idle TTL)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: list[WarmSession] = []
        self._reaper: threading.Thread | None = None

    def checkout(self, config_key: str, messages: list[dict[str, Any]]) -> tuple[WarmSession | None, int, str]:
        """Lease the session ``messages`` continues; ``(None, 0, reason)`` on a miss."""
        self.reap()
        reasons = []
        other_config = 0
        with self._lock:
            idle_total = len(self._idle)
            for ws in sorted(self._idle, key=lambda w: w.last_used, reverse=True):
                if ws.config_key != config_key:
                    other_config += 1
                    continue
                start, reason = match_delta_start(ws, messages)
                if start is None:
                    reasons.append(reason)
                    continue
                self._idle.remove(ws)
                break
            else:
                ws = None
        if ws is None:
            if reasons:
                return None, 0, "miss:" + ",".join(reasons)
            if other_config:
                return None, 0, f"miss:other-config(idle={idle_total})"
            return None, 0, "miss:none-idle"
        if not ws.conn.alive():
            ws.conn.close()
            return None, 0, "miss:process-exited"
        return ws, start, "hit"

    def checkin(self, ws: WarmSession) -> None:
        capacity = warm_capacity()
        evicted: list[WarmSession] = []
        with self._lock:
            ws.last_used = time.monotonic()
            if capacity <= 0 or not ws.conn.alive():
                evicted.append(ws)
            else:
                self._idle.append(ws)
                self._idle.sort(key=lambda w: w.last_used)
                while len(self._idle) > capacity:
                    evicted.append(self._idle.pop(0))
            self._ensure_reaper()
        for old in evicted:
            old.conn.close()

    def reap(self) -> None:
        ttl = warm_ttl_seconds()
        now = time.monotonic()
        with self._lock:
            stale = [w for w in self._idle if now - w.last_used > ttl or not w.conn.alive()]
            self._idle = [w for w in self._idle if w not in stale]
        for ws in stale:
            ws.conn.close()

    def clear(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        for ws in idle:
            ws.conn.close()

    def idle_count(self) -> int:
        with self._lock:
            return len(self._idle)

    def _ensure_reaper(self) -> None:
        if self._reaper is not None and self._reaper.is_alive():
            return
        self._reaper = threading.Thread(target=self._reap_loop, name="antigravity-acp-warm-reaper", daemon=True)
        self._reaper.start()

    def _reap_loop(self) -> None:
        while True:
            time.sleep(_REAPER_INTERVAL_SECONDS)
            self.reap()
            with self._lock:
                if not self._idle:
                    self._reaper = None
                    return


POOL = WarmPool()
atexit.register(POOL.clear)
