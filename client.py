"""Google Antigravity ACP client built on Hermes's public :class:`ACPClient`."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from agent.acp_client import ACPClient
from agent.reasoning_effort import clamp_effort

from .catalog import (
    ARGS_ENV_VAR,
    COMMAND_ENV_VARS,
    DEFAULT_ARGS,
    DEFAULT_COMMAND,
    LOGIN_ARGS,
    MARKER_BASE_URL,
    PLACEHOLDER_MODEL,
    extract_thought_level_options,
    parse_session_catalog,
    split_model_and_effort,
    strip_provider_prefix,
)
from .quota import classify_quota, parse_quota_details, summarize_quota
from .warm import POOL, ACPConnection, WarmSession, message_payload, payload_key, reply_signature, warm_capacity

logger = logging.getLogger(__name__)

_AUTH_STDERR_MARKERS = (
    "not logged in",
    "login required",
    "authentication required",
    "unauthenticated",
    "unauthorized",
    "oauth",
)
_SUBCOMMAND_STDERR_MARKERS = ("unknown command", "unknown subcommand")
_CALL_STATE_ATTRS = (
    "requested_effort",
    "image_blocks",
    "usage",
    "context_size",
    "active_model",
    "system_append",
    "user_prompt",
    "system_prompt_attached",
    "trace",
    "messages",
    "warm_key",
)
_DELTA_HEADER = "New messages since your last reply:"
_TRACE_MAX_TOOLS = 12
_TRACE_PREVIEW_CHARS = 200
_SLOW_CALL_SECONDS = 60.0
# Env var names (never values) worth reporting: they can switch agy from the Google login to an API key/Vertex.
_AUTH_ENV_RE = re.compile(r"^(GEMINI|GOOGLE|GCLOUD|CLOUDSDK|VERTEX|ANTIGRAVITY|AGY)[A-Z0-9_]*$")
DUMP_DIR_ENV_VAR = "HERMES_ANTIGRAVITY_ACP_DUMP_DIR"
# agy acp truncates session/prompt user text around ~192 KB; keep prompt payloads comfortably below it
# and pass system/memory/tool context (plus overflow history) via _meta.antigravity.systemPrompt.append.
_MAX_PROMPT_BYTES = 160_000
_INITIALIZE_PARAMS = {
    "protocolVersion": 1,
    "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}},
    "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
}
_PROMPT_PREAMBLE = (
    "You are being used as the active ACP agent backend for Hermes.",
    "Use ACP capabilities to complete tasks.",
    "IMPORTANT: If you take an action with a tool, you MUST output tool calls using <tool_call>{...}</tool_call> blocks with JSON exactly in OpenAI function-call shape.",
    "If no tool is needed, answer normally.",
)
_TOOL_CALL_CONTRACT = (
    "Available tools (OpenAI function schema). "
    "When using a tool, emit ONLY <tool_call>{...}</tool_call> with one JSON object "
    "containing id/type/function{name,arguments}. arguments must be a JSON string."
)
_ROLE_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool",
    "context": "Context",
}
_PROMPT_FOOTER = "Continue the conversation from the latest user request."
_SYSTEM_PROMPT_HEADER = "System instructions:"
# agy acp 1.5.x answers some instruction-style text sent via _meta.antigravity.systemPrompt.append with a bogus
# "RESOURCE_EXHAUSTED (code 429)" after ~150 s of internal retries, on every model, while the same text in the
# session/prompt user turn works. So the default ("prompt") sends system/tool context in the prompt and only spills
# what does not fit under _MAX_PROMPT_BYTES into systemPrompt.append; "append" restores the v1.0.1 routing.
SYSTEM_PROMPT_MODE_ENV_VAR = "HERMES_ANTIGRAVITY_ACP_SYSTEM_PROMPT_MODE"
_SYSTEM_IN_PROMPT_MAX_SHARE = 0.75


def _system_prompt_mode() -> str:
    mode = os.environ.get(SYSTEM_PROMPT_MODE_ENV_VAR, "").strip().lower()
    return "append" if mode == "append" else "prompt"
_MAX_ERROR_DATA_CHARS = 2000
# ``agy acp`` reports upstream failures it gave up retrying as a plain reply, e.g.
# "⚠ RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota)."
_AGY_REPLY_ERROR_RE = re.compile(r"^\s*(?:⚠\ufe0f?\s*)?([A-Z][A-Z_]+)\s*\(code\s*(\d{3})\)\s*:\s*(.+?)\s*$", re.DOTALL)
_AGY_REPLY_ERROR_MAX_CHARS = 2000


def _agy_error_from_reply(text: str) -> dict[str, Any] | None:
    """Turn an ``agy`` error-as-reply into a JSON-RPC-style error dict, or None for a normal reply."""
    if not text or len(text) > _AGY_REPLY_ERROR_MAX_CHARS:
        return None
    match = _AGY_REPLY_ERROR_RE.match(text)
    if not match:
        return None
    status, code, message = match.group(1), int(match.group(2)), match.group(3)
    if not 400 <= code < 600:
        return None
    upstream: dict[str, Any] = {"code": code, "status": status, "message": message}
    if code == 429 or status == "RESOURCE_EXHAUSTED":
        upstream["details"] = [{"reason": "AGY_RETRIES_EXHAUSTED"}]
    return {"code": code, "message": text.strip(), "data": {"source": "agy reply text", "error": upstream}}


class AntigravityACPError(RuntimeError):
    """A JSON-RPC error from ``agy acp`` that keeps the raw ``code``/``data`` for Hermes's classifier.

    ``status_code`` is 429 when the payload is a Google ``RESOURCE_EXHAUSTED``/quota failure, and
    ``body`` mirrors the ``{"error": {...}}`` shape Hermes reads ``message``/``retry_after`` from.
    """

    def __init__(self, text: str, *, method: str, error: Any, http_status: int | None = None) -> None:
        super().__init__(text)
        self.method = method
        self.rpc_error = error if isinstance(error, dict) else {"message": str(error)}
        self.rpc_code = self.rpc_error.get("code")
        self.rpc_data = self.rpc_error.get("data")
        self.quota = parse_quota_details(self.rpc_error)
        self.quota_kind = classify_quota(self.quota)
        self.status_code: int | None = http_status or (429 if self.quota else None)
        body_error: dict[str, Any] = {"message": str(self.rpc_error.get("message") or text)}
        if self.quota.get("status"):
            body_error["status"] = self.quota["status"]
        if isinstance(self.quota.get("retry_after"), (int, float)) and self.quota["retry_after"] > 0:
            body_error["retry_after"] = self.quota["retry_after"]
        self.body: dict[str, Any] = {"error": body_error}


def _supports_system_prompt_append(init_result: Any) -> bool:
    if not isinstance(init_result, dict):
        return True
    caps = init_result.get("agentCapabilities")
    if not isinstance(caps, dict):
        return True
    meta = caps.get("_meta")
    ag_meta = meta.get("antigravity") if isinstance(meta, dict) else None
    sys_prompt = ag_meta.get("systemPrompt") if isinstance(ag_meta, dict) else None
    return bool(isinstance(sys_prompt, dict) and sys_prompt.get("append"))


def _split_utf8_tail(text: str, max_tail_bytes: int) -> tuple[str, str]:
    """Split ``text`` into ``(head, tail)`` where ``tail`` fits within ``max_tail_bytes`` UTF-8 bytes."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_tail_bytes:
        return "", text
    if max_tail_bytes <= 0:
        return text, ""
    split_at = len(encoded) - max_tail_bytes
    # Advance past any UTF-8 continuation bytes (0b10xxxxxx) to stay on a valid codepoint boundary.
    while split_at < len(encoded) and (encoded[split_at] & 0xC0) == 0x80:
        split_at += 1
    head = encoded[:split_at].decode("utf-8", errors="ignore").rstrip()
    tail = encoded[split_at:].decode("utf-8", errors="ignore").lstrip()
    return head, tail


def _empty_usage_totals() -> dict[str, int]:
    return {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "thought_tokens": 0,
        "total_tokens": 0,
    }


class AntigravityACPClient(ACPClient):
    """ACP stdio client targeting Google Antigravity CLI (``agy acp --stdio``)."""

    default_command = DEFAULT_COMMAND
    default_args = DEFAULT_ARGS
    command_env_vars = COMMAND_ENV_VARS
    args_env_var = ARGS_ENV_VAR
    marker_base_url = MARKER_BASE_URL
    placeholder_model = PLACEHOLDER_MODEL
    label = "Antigravity ACP"
    missing_command_hint = (
        "Install the Google Antigravity CLI (`agy`) or set "
        "HERMES_ANTIGRAVITY_ACP_COMMAND / AGY_CLI_PATH."
    )
    auth_required_hint = (
        f"Run `{DEFAULT_COMMAND} {' '.join(LOGIN_ARGS)}` to sign in with Google, then retry."
    )
    unsupported_transport_hint = (
        "Ensure your `agy` CLI supports `agy acp --stdio`, or set "
        "HERMES_ANTIGRAVITY_ACP_COMMAND / HERMES_ANTIGRAVITY_ACP_ARGS."
    )

    _state_lock = threading.Lock()
    _cached_session_info: dict[str, Any] | None = None
    _cached_session_at: float = 0.0
    _context_sizes: dict[str, int] = {}
    _local_usage: dict[str, int] = _empty_usage_totals()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._cancelled = threading.Event()
        self._call_state = threading.local()
        self._leased: set[ACPConnection] = set()
        self._lease_lock = threading.Lock()

    @classmethod
    def _store_session_info(cls, info: dict[str, Any]) -> None:
        with cls._state_lock:
            cls._cached_session_info = dict(info)
            cls._cached_session_at = time.monotonic()

    @classmethod
    def get_cached_session_info(cls, *, max_age_seconds: float | None = None) -> dict[str, Any] | None:
        """Return cached ``session/new`` catalog metadata if present and within ``max_age_seconds``."""
        with cls._state_lock:
            if cls._cached_session_info is None:
                return None
            if max_age_seconds is not None and (time.monotonic() - cls._cached_session_at) > max_age_seconds:
                return None
            return dict(cls._cached_session_info)

    @classmethod
    def get_cached_context_length(cls, model: str) -> int | None:
        """Return the last server-reported context size for ``model`` or its effort-stripped base."""
        key = strip_provider_prefix(model)
        if not key:
            return None
        with cls._state_lock:
            if key in cls._context_sizes:
                return cls._context_sizes[key]
            base_model, _ = split_model_and_effort(key, cls._context_sizes.keys())
            return cls._context_sizes.get(base_model)

    @classmethod
    def get_local_usage_totals(cls) -> dict[str, int]:
        """Return a snapshot copy of process-local Antigravity ACP usage counters."""
        with cls._state_lock:
            return dict(cls._local_usage)

    @classmethod
    def clear_caches(cls) -> None:
        """Reset cached session catalog, context window measurements, and local usage counters."""
        with cls._state_lock:
            cls._cached_session_info = None
            cls._cached_session_at = 0.0
            cls._context_sizes.clear()
            cls._local_usage = _empty_usage_totals()
        POOL.clear()

    def cancel(self) -> None:
        """Mark the client cancelled and terminate active ACP child processes."""
        self._cancelled.set()
        self.close()

    def close(self) -> None:
        """Terminate this client's in-flight ACP processes; parked warm sessions in the shared pool survive."""
        with self._lease_lock:
            leased, self._leased = list(self._leased), set()
        for conn in leased:
            conn.close()
        super().close()

    def _spawn(self) -> Any:
        if self._cancelled.is_set():
            raise RuntimeError("Antigravity ACP request cancelled.")
        proc = super()._spawn()
        if self._cancelled.is_set():
            self._release_process(proc)
            raise RuntimeError("Antigravity ACP request cancelled.")
        self._trace_child(proc)
        return proc

    def _trace_child(self, proc: Any) -> None:
        """Record the child's pid, HOME, resolved command and auth-related env var *names* in the trace."""
        trace = getattr(self._call_state, "trace", None)
        pid = getattr(proc, "pid", None)
        if not isinstance(trace, dict) or not isinstance(pid, int):
            return
        env: dict[str, str] | None = None
        # Right after spawn the child may not have exec'd yet: /proc/<pid>/environ reads empty. Retry briefly.
        for _ in range(20):
            try:
                with open(f"/proc/{pid}/environ", "rb") as fh:
                    raw = fh.read().decode("utf-8", errors="replace")
            except OSError:
                env = None
                break
            env = dict(item.split("=", 1) for item in raw.split("\0") if "=" in item)
            if env:
                break
            time.sleep(0.025)
        if not env:
            env = None
        source = env if env is not None else dict(os.environ)
        trace["child"] = {
            "pid": pid,
            "env_source": "proc" if env is not None else "parent",
            "home": source.get("HOME"),
            "cmd": shutil.which(self._acp_command, path=source.get("PATH")) or self._acp_command,
            "auth_env": sorted(name for name in source if _AUTH_ENV_RE.match(name)),
        }

    @staticmethod
    def _extract_image_blocks(messages: list[dict[str, Any]] | None) -> list[dict[str, str]]:
        """Extract base64 ``image_url`` data URIs from OpenAI-shaped messages into ACP image blocks."""
        blocks: list[dict[str, str]] = []
        for message in messages or ():
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                image_url = part.get("image_url")
                raw_url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if not isinstance(raw_url, str):
                    continue
                url = raw_url.strip()
                if not url.lower().startswith("data:"):
                    continue
                header, sep, payload = url[5:].partition(",")
                if not sep:
                    continue
                header_parts = [segment.strip() for segment in header.split(";") if segment.strip()]
                if not header_parts or not any(seg.lower() == "base64" for seg in header_parts[1:]):
                    continue
                mime_type = header_parts[0].lower()
                if not mime_type.startswith("image/"):
                    continue
                b64_data = "".join(payload.split())
                if b64_data:
                    blocks.append({"type": "image", "data": b64_data, "mimeType": mime_type})
        return blocks

    @staticmethod
    def _extract_requested_effort(
        reasoning_effort: str | None,
        extra_body: dict[str, Any] | None,
    ) -> str | None:
        """Normalize requested reasoning effort from top-level arg or ``extra_body.reasoning``."""
        if isinstance(reasoning_effort, str) and reasoning_effort.strip():
            return reasoning_effort.strip().lower()
        if isinstance(extra_body, dict):
            reasoning = extra_body.get("reasoning")
            if isinstance(reasoning, dict):
                effort = reasoning.get("effort")
                if isinstance(effort, str) and effort.strip():
                    return effort.strip().lower()
        return None

    @staticmethod
    def _build_usage_namespace(usage_data: dict[str, Any]) -> SimpleNamespace:
        prompt_tokens = int(usage_data.get("inputTokens") or 0)
        completion_tokens = int(usage_data.get("outputTokens") or 0)
        total_tokens = int(usage_data.get("totalTokens") or (prompt_tokens + completion_tokens))
        return SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=SimpleNamespace(
                cached_tokens=int(usage_data.get("cachedReadTokens") or 0),
            ),
            completion_tokens_details=SimpleNamespace(
                reasoning_tokens=int(usage_data.get("thoughtTokens") or 0),
            ),
        )

    def _clear_call_state(self) -> None:
        for attr in _CALL_STATE_ATTRS:
            if hasattr(self._call_state, attr):
                delattr(self._call_state, attr)

    @staticmethod
    def _render_message_content(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, dict):
            if "text" in content:
                return str(content.get("text") or "").strip()
            inner = content.get("content")
            return inner.strip() if isinstance(inner, str) else json.dumps(content, ensure_ascii=False)
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str) and item.strip():
                    parts.append(item.strip())
                elif isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                    parts.append(item["text"].strip())
            return "\n".join(parts).strip()
        return str(content).strip()

    @classmethod
    def _render_message_entry(cls, message: dict[str, Any]) -> tuple[str, str]:
        """Render one OpenAI-shaped message into ``(role, formatted_entry)``."""
        role = str(message.get("role") or "unknown").strip().lower()
        label = _ROLE_LABELS.get(role, "Context")
        body_parts: list[str] = []

        if role == "tool":
            tool_name = str(message.get("name") or "").strip()
            call_id = str(message.get("tool_call_id") or "").strip()
            meta = [part for part in (f"name={tool_name}" if tool_name else "", f"id={call_id}" if call_id else "") if part]
            if meta:
                body_parts.append(f"[{', '.join(meta)}]")

        text_content = cls._render_message_content(message.get("content"))
        if text_content:
            body_parts.append(text_content)

        tool_calls = message.get("tool_calls")
        if role == "assistant" and isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, dict):
                    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                    payload = {
                        "id": call.get("id") or "",
                        "type": call.get("type") or "function",
                        "function": {
                            "name": fn.get("name") or "",
                            "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}, ensure_ascii=False),
                        },
                    }
                    body_parts.append(f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>")

        rendered = "\n".join(part for part in body_parts if part).strip()
        if not rendered:
            return role, ""
        if role in ("system", "developer"):
            return role, rendered
        return role, f"{label}:\n{rendered}"

    @staticmethod
    def _render_tool_sections(tools: list[dict[str, Any]] | None, tool_choice: Any = None) -> list[str]:
        specs: list[dict[str, Any]] = []
        for tool in tools or ():
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function")
            name = fn.get("name") if isinstance(fn, dict) else None
            if not isinstance(name, str) or not name.strip():
                continue
            specs.append(
                {
                    "name": name.strip(),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )
        sections: list[str] = []
        if specs:
            sections.append(_TOOL_CALL_CONTRACT + "\n" + json.dumps(specs, ensure_ascii=False))
        if tool_choice is not None:
            sections.append(f"Tool choice hint: {json.dumps(tool_choice, ensure_ascii=False)}")
        return sections

    @classmethod
    def _split_prompt_payload(
        cls,
        messages: list[dict[str, Any]] | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any = None,
        *,
        max_prompt_bytes: int = _MAX_PROMPT_BYTES,
        system_in_prompt: bool | None = None,
    ) -> tuple[str, str]:
        """Return ``(systemPrompt.append text, session/prompt text)`` with the prompt kept under ``max_prompt_bytes``.

        ``system_in_prompt`` (default: the ``HERMES_ANTIGRAVITY_ACP_SYSTEM_PROMPT_MODE`` setting, "prompt") puts the
        system/memory/tool context at the top of the prompt; only overflow history spills into ``systemPrompt.append``.
        """
        system_sections: list[str] = [*_PROMPT_PREAMBLE, *cls._render_tool_sections(tools, tool_choice)]
        transcript_entries: list[str] = []

        for message in messages or ():
            if not isinstance(message, dict):
                continue
            role, rendered = cls._render_message_entry(message)
            if not rendered:
                continue
            if role in ("system", "developer"):
                system_sections.append(rendered)
            else:
                transcript_entries.append(rendered)

        if system_in_prompt is None:
            system_in_prompt = _system_prompt_mode() == "prompt"
        if system_in_prompt:
            system_text = "\n\n".join(s.strip() for s in system_sections if s and s.strip())
            system_block = f"{_SYSTEM_PROMPT_HEADER}\n\n{system_text}" if system_text else ""
            system_bytes = len(system_block.encode("utf-8")) + 2
            if system_bytes <= max_prompt_bytes * _SYSTEM_IN_PROMPT_MAX_SHARE:
                overflow_append, rest_prompt = cls._split_transcript(
                    [], transcript_entries, max_prompt_bytes=max_prompt_bytes - system_bytes
                )
                if overflow_append:
                    logger.warning(
                        "Antigravity ACP: %d bytes of older history exceed the prompt budget and go via "
                        "systemPrompt.append, which agy may reject with a bogus 429.",
                        len(overflow_append.encode("utf-8")),
                    )
                prompt = f"{system_block}\n\n{rest_prompt}" if system_block else rest_prompt
                return overflow_append, prompt
            logger.warning(
                "Antigravity ACP: system context is %d bytes (prompt budget %d); sending it via systemPrompt.append, "
                "which agy may reject with a bogus 429. Lower memory_char_limit to keep it in the prompt.",
                system_bytes,
                max_prompt_bytes,
            )
        return cls._split_transcript(system_sections, transcript_entries, max_prompt_bytes=max_prompt_bytes)

    @staticmethod
    def _split_transcript(
        system_sections: list[str],
        transcript_entries: list[str],
        *,
        max_prompt_bytes: int,
    ) -> tuple[str, str]:
        """Keep the newest transcript entries in the prompt; append older ones to ``system_sections``."""
        system_sections = list(system_sections)
        if not transcript_entries:
            system_append = "\n\n".join(s.strip() for s in system_sections if s and s.strip())
            return system_append, _PROMPT_FOOTER

        footer_bytes = len(("\n\n" + _PROMPT_FOOTER).encode("utf-8"))
        header_overhead = len("Conversation transcript:\n\n".encode("utf-8"))
        budget = max(1, max_prompt_bytes - footer_bytes - header_overhead)

        kept_reversed: list[str] = []
        used_bytes = 0
        overflow_end = 0

        for idx in range(len(transcript_entries) - 1, -1, -1):
            entry = transcript_entries[idx]
            sep_bytes = 2 if kept_reversed else 0
            entry_bytes = len(entry.encode("utf-8"))
            if used_bytes + sep_bytes + entry_bytes <= budget:
                kept_reversed.append(entry)
                used_bytes += sep_bytes + entry_bytes
            else:
                overflow_end = idx + 1
                break

        kept = list(reversed(kept_reversed))
        overflow = transcript_entries[:overflow_end]

        if overflow:
            system_sections.append("Earlier conversation history:\n\n" + "\n\n".join(overflow))

        if not kept:
            latest = transcript_entries[-1]
            prefix, _, body = latest.partition(":\n")
            if body:
                label_prefix = f"{prefix}:\n"
                tail_budget = max(1, budget - len(label_prefix.encode("utf-8")))
                head, tail = _split_utf8_tail(body, tail_budget)
                if head:
                    system_sections.append(
                        f"Earlier portion of the latest {prefix.lower()} message (continued in prompt):\n\n{head}"
                    )
                kept = [f"{label_prefix}{tail}" if tail else label_prefix.rstrip()]
            else:
                head, tail = _split_utf8_tail(latest, budget)
                if head:
                    system_sections.append("Earlier portion of the latest message (continued in prompt):\n\n" + head)
                kept = [tail] if tail else []

        prompt_parts: list[str] = []
        if kept:
            prompt_parts.append("Conversation transcript:\n\n" + "\n\n".join(kept))
        prompt_parts.append(_PROMPT_FOOTER)

        system_append = "\n\n".join(s.strip() for s in system_sections if s and s.strip())
        user_prompt = "\n\n".join(p.strip() for p in prompt_parts if p and p.strip())
        return system_append, user_prompt

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        reasoning_effort: str | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        system_append, user_prompt = self._split_prompt_payload(messages, tools, tool_choice)
        self._call_state.requested_effort = self._extract_requested_effort(reasoning_effort, extra_body)
        self._call_state.image_blocks = self._extract_image_blocks(messages)
        self._call_state.system_append = system_append
        self._call_state.user_prompt = user_prompt
        self._call_state.system_prompt_attached = True
        self._call_state.usage = None
        self._call_state.context_size = None
        self._call_state.active_model = model
        self._call_state.messages = list(messages) if isinstance(messages, list) else None
        self._call_state.warm_key = self._warm_key(model, tools, tool_choice)
        try:
            result = super()._create_chat_completion(
                model=model,
                messages=[],
                timeout=timeout,
                tools=None,
                tool_choice=None,
                stream=stream,
                **kwargs,
            )
            raw_usage = getattr(self._call_state, "usage", None)
            if isinstance(raw_usage, dict):
                usage_ns = self._build_usage_namespace(raw_usage)
                if stream:
                    if result:
                        result[-1].usage = usage_ns
                else:
                    result.usage = usage_ns
            return result
        finally:
            self._clear_call_state()

    def _open_connection(self) -> ACPConnection:
        """Spawn ``agy acp``; the process is owned by the returned connection, not the client's process set."""
        proc = self._spawn()
        with self._active_process_lock:
            self._active_processes.discard(proc)
        conn = ACPConnection(proc)
        with self._lease_lock:
            self._leased.add(conn)
        return conn

    def _release_connection(self, conn: ACPConnection, *, keep: bool) -> None:
        with self._lease_lock:
            self._leased.discard(conn)
        if not keep:
            conn.close()

    def _conn_request(
        self,
        conn: ACPConnection,
        method: str,
        params: dict[str, Any],
        *,
        deadline: float,
        text_parts: list[str] | None = None,
        reasoning_parts: list[str] | None = None,
        allow_file_requests: bool = True,
    ) -> Any:
        proc = conn.proc
        request_id = conn.next_id()
        started = time.monotonic()
        try:
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            if not isinstance(exc, BrokenPipeError) and exc.errno != errno.EINVAL:
                raise
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)
            if proc.poll() is None:
                raise
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                msg = conn.inbox.get(timeout=0.1)
            except queue.Empty:
                continue
            if self._handle_server_message(
                msg,
                process=proc,
                cwd=self._acp_cwd,
                text_parts=text_parts,
                reasoning_parts=reasoning_parts,
                allow_file_requests=allow_file_requests,
            ) or msg.get("id") != request_id:
                continue
            self._trace_timing(method, time.monotonic() - started, error="error" in msg)
            if "error" in msg:
                err = msg.get("error") or {}
                raise AntigravityACPError(self._request_error(method, err), method=method, error=err)
            return msg.get("result")
        if proc.poll() is not None:
            conn.stderr_pump.join(timeout=1.0)
            stderr_text = "\n".join(conn.stderr_tail).strip()
            if (vendor_error := self.early_exit_error(stderr_text)) is not None:
                raise RuntimeError(vendor_error)
            raise RuntimeError(f"{self.label} process exited early: {stderr_text or f'exit code {proc.returncode}'}")
        raise TimeoutError(f"Timed out waiting for {self.label} response to {method}.")

    def _drain_connection(self, conn: ACPConnection) -> None:
        """Answer/discard messages a parked session emitted after its last reply (late updates, stray requests)."""
        while True:
            try:
                msg = conn.inbox.get_nowait()
            except queue.Empty:
                return
            self._handle_server_message(
                msg, process=conn.proc, cwd=self._acp_cwd, text_parts=None, reasoning_parts=None,
            )

    def _start_session(
        self,
        conn: ACPConnection,
        *,
        deadline: float,
        allow_file_requests: bool = True,
        system_prompt_append: str | None = None,
    ) -> dict[str, Any]:
        """``initialize`` + ``session/new`` on ``conn``; returns the ``session/new`` result."""

        def _request(method: str, params: dict[str, Any]) -> Any:
            return self._conn_request(conn, method, params, deadline=deadline, allow_file_requests=allow_file_requests)

        conn.init_result = _request("initialize", _INITIALIZE_PARAMS)
        use_sys_meta = bool(system_prompt_append) and _supports_system_prompt_append(conn.init_result)
        self._call_state.system_prompt_attached = use_sys_meta
        session_params: dict[str, Any] = {"cwd": self._acp_cwd, "mcpServers": []}
        if use_sys_meta:
            session_params["_meta"] = {"antigravity": {"systemPrompt": {"append": system_prompt_append}}}
        session = _request("session/new", session_params) or {}
        conn.session = session
        conn.session_id = str(session.get("sessionId") or "").strip()
        if not conn.session_id:
            raise RuntimeError(f"{self.label} did not return a sessionId.")
        return session

    @contextlib.contextmanager
    def _session(
        self,
        timeout_seconds: float,
        *,
        allow_file_requests: bool = True,
        system_prompt_append: str | None = None,
    ) -> Iterator[tuple[dict[str, Any], Any]]:
        """Start a throwaway ACP session and yield its ``session/new`` result plus a request callable."""
        deadline = time.monotonic() + timeout_seconds
        conn = self._open_connection()
        try:
            session = self._start_session(
                conn, deadline=deadline, allow_file_requests=allow_file_requests, system_prompt_append=system_prompt_append
            )

            def _request(method: str, params: dict[str, Any], **kw: Any) -> Any:
                return self._conn_request(conn, method, params, deadline=deadline, allow_file_requests=allow_file_requests, **kw)

            yield session, _request
        finally:
            self._release_connection(conn, keep=False)

    @classmethod
    def _record_usage(cls, usage: dict[str, Any]) -> None:
        input_tokens = int(usage.get("inputTokens") or 0)
        output_tokens = int(usage.get("outputTokens") or 0)
        cached_tokens = int(usage.get("cachedReadTokens") or 0)
        thought_tokens = int(usage.get("thoughtTokens") or 0)
        total_tokens = int(usage.get("totalTokens") or (input_tokens + output_tokens))
        with cls._state_lock:
            cls._local_usage["requests"] += 1
            cls._local_usage["input_tokens"] += input_tokens
            cls._local_usage["output_tokens"] += output_tokens
            cls._local_usage["cached_tokens"] += cached_tokens
            cls._local_usage["thought_tokens"] += thought_tokens
            cls._local_usage["total_tokens"] += total_tokens

    @classmethod
    def _record_context_size(cls, model_key: str, size: Any) -> None:
        if model_key and isinstance(size, int) and not isinstance(size, bool) and size > 0:
            with cls._state_lock:
                cls._context_sizes[model_key] = size

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        trace = self._new_trace(model)
        self._call_state.trace = trace
        error: BaseException | None = None
        text = ""
        try:
            text, reasoning = self._run_prompt_inner(prompt_text, timeout_seconds=timeout_seconds, model=model)
            return text, reasoning
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._log_trace(trace, text=text, error=error)

    def _warm_key(self, model: str | None, tools: Any, tool_choice: Any) -> str:
        """Everything a parked session is bound to besides history: command, cwd, model/effort, tools, routing."""
        payload = [
            self._acp_command,
            list(self._acp_args),
            self._acp_cwd,
            strip_provider_prefix(model or ""),
            getattr(self._call_state, "requested_effort", None),
            tools or [],
            tool_choice,
            _system_prompt_mode(),
        ]
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _run_prompt_inner(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        deadline = time.monotonic() + timeout_seconds
        messages = getattr(self._call_state, "messages", None)
        warm_key = getattr(self._call_state, "warm_key", None)
        trace = getattr(self._call_state, "trace", None)
        pool_key = warm_key if warm_key and isinstance(messages, list) and messages and warm_capacity() > 0 else None
        if pool_key is None:
            if isinstance(trace, dict):
                trace["warm"] = "off"
            return self._run_cold(prompt_text, deadline=deadline, model=model, pool_key=None)
        ws, start, reason = POOL.checkout(pool_key, messages)
        if ws is not None:
            delta_prompt = self._render_delta_prompt(messages[start:])
            if delta_prompt is not None:
                if isinstance(trace, dict):
                    trace["warm"] = f"hit(turn={ws.turns + 1})"
                return self._run_warm(ws, messages, start, delta_prompt, deadline=deadline, model=model)
            ws.conn.close()
            reason = "miss:delta-too-large"
        if isinstance(trace, dict):
            trace["warm"] = reason
        return self._run_cold(prompt_text, deadline=deadline, model=model, pool_key=pool_key)

    @classmethod
    def _render_delta_prompt(cls, delta: list[dict[str, Any]]) -> str | None:
        """Prompt text for the messages added since a warm session's last reply, or None if it cannot be sent."""
        entries = []
        for message in delta:
            if not isinstance(message, dict):
                continue
            role, rendered = cls._render_message_entry(message)
            if not rendered:
                continue
            entries.append(f"System:\n{rendered}" if role in ("system", "developer") else rendered)
        if not entries:
            return None
        text = f"{_DELTA_HEADER}\n\n" + "\n\n".join(entries) + f"\n\n{_PROMPT_FOOTER}"
        return text if len(text.encode("utf-8")) <= _MAX_PROMPT_BYTES else None

    def _finish_prompt(
        self,
        prompt_result: Any,
        *,
        text_parts: list[str],
        model_key: str,
        system_append: str | None,
        effective_prompt: str,
    ) -> str:
        """Record usage/context size and turn agy's error-as-reply into an exception; returns the reply text."""
        usage = prompt_result.get("usage") if isinstance(prompt_result, dict) else None
        trace = getattr(self._call_state, "trace", None)
        if isinstance(trace, dict) and isinstance(prompt_result, dict):
            trace["stop_reason"] = prompt_result.get("stopReason")
            trace["usage"] = usage
        if isinstance(usage, dict):
            self._call_state.usage = usage
            self._record_usage(usage)
        self._record_context_size(model_key, getattr(self._call_state, "context_size", None))
        reply_text = "".join(text_parts)
        if not isinstance(usage, dict) and (reply_error := _agy_error_from_reply(reply_text)) is not None:
            self._dump_failed_request(system_append, effective_prompt)
            raise AntigravityACPError(
                self._request_error("session/prompt", reply_error),
                method="session/prompt",
                error=reply_error,
                http_status=reply_error["code"],
            )
        return reply_text

    def _run_warm(
        self,
        ws: WarmSession,
        messages: list[dict[str, Any]],
        start: int,
        delta_prompt: str,
        *,
        deadline: float,
        model: str | None,
    ) -> tuple[str, str]:
        conn = ws.conn
        with self._lease_lock:
            self._leased.add(conn)
        keep = False
        try:
            self._drain_connection(conn)
            image_blocks = self._extract_image_blocks(messages[start:])
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            prompt_result = self._conn_request(
                conn,
                "session/prompt",
                {"sessionId": conn.session_id, "prompt": [{"type": "text", "text": delta_prompt}, *image_blocks]},
                deadline=deadline,
                text_parts=text_parts,
                reasoning_parts=reasoning_parts,
            )
            trace = getattr(self._call_state, "trace", None)
            if isinstance(trace, dict):
                trace.update(
                    system_append_bytes=0,
                    prompt_bytes=len(delta_prompt.encode("utf-8")),
                    images=len(image_blocks),
                    system_attached=None,
                    active_model=ws.model_key or strip_provider_prefix(model or ""),
                )
            reply_text = self._finish_prompt(
                prompt_result,
                text_parts=text_parts,
                model_key=ws.model_key,
                system_append=None,
                effective_prompt=delta_prompt,
            )
            ws.seen_payloads = [message_payload(m) for m in messages]
            ws.seen_keys = [payload_key(p) for p in ws.seen_payloads]
            ws.reply = reply_signature(reply_text)
            ws.turns += 1
            keep = True
            return reply_text, "".join(reasoning_parts)
        finally:
            self._release_connection(conn, keep=keep)
            if keep:
                POOL.checkin(ws)

    def _run_cold(
        self,
        prompt_text: str,
        *,
        deadline: float,
        model: str | None,
        pool_key: str | None,
    ) -> tuple[str, str]:
        requested_model = strip_provider_prefix(model or "")
        system_append = getattr(self._call_state, "system_append", None)
        user_prompt = getattr(self._call_state, "user_prompt", None)
        messages = getattr(self._call_state, "messages", None)
        conn = self._open_connection()
        keep = False

        def _request(method: str, params: dict[str, Any], **kw: Any) -> Any:
            return self._conn_request(conn, method, params, deadline=deadline, **kw)

        try:
            session = self._start_session(conn, deadline=deadline, system_prompt_append=system_append)
            session_id = conn.session_id
            catalog = parse_session_catalog(session)
            self._store_session_info(catalog)

            base_model, suffix_effort = split_model_and_effort(requested_model, catalog["model_ids"])
            config_options = session.get("configOptions") or []

            if base_model and base_model != self.placeholder_model and base_model in catalog["model_ids"]:
                try:
                    opt_resp = _request(
                        "session/set_config_option",
                        {"sessionId": session_id, "configId": "model", "value": base_model},
                    )
                    if isinstance(opt_resp, dict) and "configOptions" in opt_resp:
                        config_options = opt_resp["configOptions"] or []
                except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
                    logger.warning(
                        "%s model config selection for %r failed; continuing with session default: %s",
                        self.label,
                        base_model,
                        exc,
                    )
            elif (
                requested_model
                and requested_model != self.placeholder_model
                and requested_model in catalog["available_model_ids"]
            ):
                try:
                    _request("session/set_model", {"sessionId": session_id, "modelId": requested_model})
                except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
                    logger.warning(
                        "%s legacy model selection for %r failed; continuing with session default: %s",
                        self.label,
                        requested_model,
                        exc,
                    )
            elif requested_model and requested_model != self.placeholder_model:
                logger.warning("%s does not offer model %r; using the session default.", self.label, requested_model)

            target_effort = suffix_effort or getattr(self._call_state, "requested_effort", None)
            supported_levels = extract_thought_level_options(config_options)
            if target_effort and supported_levels:
                try:
                    clamped = clamp_effort(target_effort, supported_levels)
                    if clamped:
                        matched = next(
                            (lvl for lvl in supported_levels if lvl.lower() == str(clamped).strip().lower()),
                            clamped,
                        )
                        _request(
                            "session/set_config_option",
                            {"sessionId": session_id, "configId": "thought_level", "value": matched},
                        )
                except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError, ValueError) as exc:
                    logger.warning(
                        "%s thought_level selection (%r) failed; continuing with default: %s",
                        self.label,
                        target_effort,
                        exc,
                    )

            effective_prompt = user_prompt if user_prompt is not None else prompt_text
            if system_append and not getattr(self._call_state, "system_prompt_attached", True):
                effective_prompt = f"{system_append}\n\n{effective_prompt}" if effective_prompt else system_append

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            image_blocks = getattr(self._call_state, "image_blocks", None) or []
            prompt_blocks: list[dict[str, Any]] = [{"type": "text", "text": effective_prompt}, *image_blocks]
            prompt_result = _request(
                "session/prompt",
                {"sessionId": session_id, "prompt": prompt_blocks},
                text_parts=text_parts,
                reasoning_parts=reasoning_parts,
            )

            trace = getattr(self._call_state, "trace", None)
            if isinstance(trace, dict):
                trace["system_append_bytes"] = len((system_append or "").encode("utf-8"))
                trace["prompt_bytes"] = len((effective_prompt or "").encode("utf-8"))
                trace["images"] = len(image_blocks)
                trace["system_attached"] = bool(getattr(self._call_state, "system_prompt_attached", False))
                trace["active_model"] = base_model or requested_model or catalog.get("current_model")

            model_key = base_model or requested_model or str(catalog.get("current_model") or "").strip()
            reply_text = self._finish_prompt(
                prompt_result,
                text_parts=text_parts,
                model_key=model_key,
                system_append=system_append,
                effective_prompt=effective_prompt,
            )
            if pool_key is not None and isinstance(messages, list):
                payloads = [message_payload(m) for m in messages]
                ws = WarmSession(
                    conn=conn,
                    config_key=pool_key,
                    seen_keys=[payload_key(p) for p in payloads],
                    seen_payloads=payloads,
                    reply=reply_signature(reply_text),
                    model_key=model_key,
                )
                keep = True
            return reply_text, "".join(reasoning_parts)
        finally:
            self._release_connection(conn, keep=keep)
            if keep:
                POOL.checkin(ws)

    def _handle_server_message(
        self,
        msg: dict[str, Any],
        *,
        process: Any,
        cwd: str,
        text_parts: list[str] | None,
        reasoning_parts: list[str] | None,
        allow_file_requests: bool = True,
    ) -> bool:
        self._trace_server_message(msg)
        if msg.get("method") == "session/update":
            params = msg.get("params")
            update = params.get("update") if isinstance(params, dict) else None
            if isinstance(update, dict) and str(update.get("sessionUpdate") or "").strip() == "usage_update":
                size = update.get("size")
                if isinstance(size, int) and not isinstance(size, bool) and size > 0:
                    self._call_state.context_size = size
                return True
        return super()._handle_server_message(
            msg,
            process=process,
            cwd=cwd,
            text_parts=text_parts,
            reasoning_parts=reasoning_parts,
            allow_file_requests=allow_file_requests,
        )

    def _dump_failed_request(self, system_append: str | None, prompt: str | None) -> None:
        """Opt-in (``HERMES_ANTIGRAVITY_ACP_DUMP_DIR``): save the failing request so it can be replayed by hand."""
        target = os.environ.get(DUMP_DIR_ENV_VAR, "").strip()
        if not target:
            return
        try:
            os.makedirs(target, mode=0o700, exist_ok=True)
            for name, content in (("last-error-system-append.txt", system_append), ("last-error-prompt.txt", prompt)):
                path = os.path.join(target, name)
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(content or "")
                os.chmod(path, 0o600)
            logger.warning("%s saved the failing request to %s", self.label, target)
        except OSError as exc:
            logger.warning("%s could not save the failing request to %s: %s", self.label, target, exc)

    def _new_trace(self, model: str | None) -> dict[str, Any]:
        return {
            "started": time.monotonic(),
            "model": model,
            "cwd": self._acp_cwd,
            "timings": [],
            "updates": Counter(),
            "tools": [],
            "permissions": [],
            "client_requests": Counter(),
            "first_text_at": None,
        }

    def _trace_timing(self, method: str, seconds: float, *, error: bool) -> None:
        trace = getattr(self._call_state, "trace", None)
        if isinstance(trace, dict):
            trace["timings"].append(f"{method}={seconds:.1f}s{'!' if error else ''}")

    def _trace_server_message(self, msg: dict[str, Any]) -> None:
        trace = getattr(self._call_state, "trace", None)
        method = msg.get("method")
        if not isinstance(trace, dict) or not isinstance(method, str):
            return
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if method == "session/update":
            update = params.get("update") if isinstance(params.get("update"), dict) else {}
            kind = str(update.get("sessionUpdate") or "?")
            trace["updates"][kind] += 1
            if kind == "agent_message_chunk" and trace["first_text_at"] is None:
                trace["first_text_at"] = time.monotonic() - trace["started"]
            if kind == "tool_call" and len(trace["tools"]) < _TRACE_MAX_TOOLS:
                title = str(update.get("title") or update.get("kind") or "?")[:80]
                trace["tools"].append(f"{title}[{update.get('status') or '?'}]")
            return
        if method == "session/request_permission":
            tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
            if len(trace["permissions"]) < _TRACE_MAX_TOOLS:
                trace["permissions"].append(str(tool_call.get("title") or tool_call.get("kind") or "?")[:80])
            else:
                trace["permissions"].append("...")
            return
        if "id" in msg:
            trace["client_requests"][method] += 1

    def _log_trace(self, trace: dict[str, Any], *, text: str, error: BaseException | None) -> None:
        """One line per ACP call: timings, update kinds, agy-internal tool use and the reply preview."""
        elapsed = time.monotonic() - trace["started"]
        preview = " ".join(str(text or "").split())[:_TRACE_PREVIEW_CHARS]
        usage = trace.get("usage") if isinstance(trace.get("usage"), dict) else {}
        first_text = trace.get("first_text_at")
        fields = [
            f"model={trace.get('active_model') or trace.get('model')}",
            f"elapsed={elapsed:.1f}s",
            f"first_text={'%.1fs' % first_text if isinstance(first_text, float) else 'none'}",
            f"stop={trace.get('stop_reason')}",
            f"warm={trace.get('warm')}",
            f"usage(in={usage.get('inputTokens')},out={usage.get('outputTokens')},cached={usage.get('cachedReadTokens')})",
            f"sys_append={trace.get('system_append_bytes')}B(attached={trace.get('system_attached')})",
            f"prompt={trace.get('prompt_bytes')}B",
            f"images={trace.get('images')}",
            f"cwd={trace.get('cwd')}",
            "rpc=[" + ",".join(trace["timings"]) + "]",
            "updates={" + ",".join(f"{k}:{v}" for k, v in sorted(trace["updates"].items())) + "}",
        ]
        child = trace.get("child")
        if isinstance(child, dict):
            fields.append(
                f"child(pid={child.get('pid')},HOME={child.get('home')},cmd={child.get('cmd')},"
                f"auth_env=[{','.join(child.get('auth_env') or [])}],env={child.get('env_source')})"
            )
        if trace["tools"]:
            fields.append("agy_tools=[" + "; ".join(trace["tools"]) + "]")
        if trace["permissions"]:
            fields.append(f"permissions_denied={len(trace['permissions'])}[" + "; ".join(trace["permissions"]) + "]")
        if trace["client_requests"]:
            fields.append("client_requests={" + ",".join(f"{k}:{v}" for k, v in sorted(trace["client_requests"].items())) + "}")
        if error is not None:
            fields.append(f"error={type(error).__name__}: {str(error)[:300]}")
        fields.append(f"reply={len(text or '')}ch {preview!r}")
        slow = elapsed >= _SLOW_CALL_SECONDS or error is not None or not text or bool(trace["permissions"])
        logger.log(logging.WARNING if slow else logging.INFO, "%s call: %s", self.label, " ".join(fields))

    def probe_session(self, *, timeout_seconds: float = 15.0) -> dict[str, Any]:
        """Start a short-lived discovery session, cache its parsed catalog, and return it."""
        with self._session(timeout_seconds, allow_file_requests=False) as (session, _):
            info = parse_session_catalog(session)
            self._store_session_info(info)
            return info

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        """Return advertised base model IDs from a short-lived ACP session."""
        return self.probe_session(timeout_seconds=timeout_seconds)["model_ids"]

    def _request_error(self, method: str, err: Any) -> str:
        """Base Hermes error text plus the JSON-RPC ``code``/``data`` (quota metric, retry delay, reset time)."""
        text = super()._request_error(method, err)
        if not isinstance(err, dict):
            return text
        extras: list[str] = []
        if err.get("code") is not None:
            extras.append(f"code={err.get('code')}")
        summary = summarize_quota(parse_quota_details(err))
        if summary:
            extras.append(summary)
        data = err.get("data")
        if data not in (None, "", {}, []):
            try:
                rendered = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                rendered = repr(data)
            if len(rendered) > _MAX_ERROR_DATA_CHARS:
                rendered = rendered[:_MAX_ERROR_DATA_CHARS] + "...(truncated)"
            extras.append(f"data={rendered}")
        if extras:
            text = f"{text} [{' | '.join(extras)}]"
        if self._is_quota_error_text(text):
            logger.warning("%s", text)
        return text

    @staticmethod
    def _is_quota_error_text(text: str) -> bool:
        lower = text.lower()
        return "429" in lower or "resource_exhausted" in lower or "quota" in lower

    def early_exit_error(self, stderr_text: str) -> str | None:
        """Translate known ``agy acp`` early-exit stderr messages into actionable user guidance."""
        text = str(stderr_text or "").strip()
        lower = text.lower()
        login_cmd = f"{DEFAULT_COMMAND} {' '.join(LOGIN_ARGS)}"
        if any(marker in lower for marker in _AUTH_STDERR_MARKERS):
            return (
                f"{self.label} is not authenticated. Run `{login_cmd}` to sign in with Google, then retry."
                + (f"\n{text}" if text else "")
            )
        if any(marker in lower for marker in _SUBCOMMAND_STDERR_MARKERS):
            return (
                f"`{self._acp_command}` does not support the `acp` subcommand. "
                f"Run `agy update` to upgrade the Antigravity CLI, or set {' / '.join(self.command_env_vars)}."
                + (f"\n{text}" if text else "")
            )
        return None
