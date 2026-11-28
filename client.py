"""Google Antigravity ACP client built on Hermes's public :class:`ACPClient`."""

from __future__ import annotations

import logging
import threading
import time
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
)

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
_CALL_STATE_ATTRS = ("requested_effort", "image_blocks", "usage", "context_size", "active_model")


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
        key = str(model or "").strip()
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

    def cancel(self) -> None:
        """Mark the client cancelled and terminate active ACP child processes."""
        self._cancelled.set()
        self.close()

    def _spawn(self) -> Any:
        if self._cancelled.is_set():
            raise RuntimeError("Antigravity ACP request cancelled.")
        proc = super()._spawn()
        if self._cancelled.is_set():
            self._release_process(proc)
            raise RuntimeError("Antigravity ACP request cancelled.")
        return proc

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
        self._call_state.requested_effort = self._extract_requested_effort(reasoning_effort, extra_body)
        self._call_state.image_blocks = self._extract_image_blocks(messages)
        self._call_state.usage = None
        self._call_state.context_size = None
        self._call_state.active_model = model
        try:
            result = super()._create_chat_completion(
                model=model,
                messages=messages,
                timeout=timeout,
                tools=tools,
                tool_choice=tool_choice,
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
        requested_model = str(model or "").strip()
        with self._session(timeout_seconds) as (session, _request):
            session_id = str(session.get("sessionId") or "").strip()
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

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            image_blocks = getattr(self._call_state, "image_blocks", None) or []
            prompt_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}, *image_blocks]
            prompt_result = _request(
                "session/prompt",
                {"sessionId": session_id, "prompt": prompt_blocks},
                text_parts=text_parts,
                reasoning_parts=reasoning_parts,
            )

            usage = prompt_result.get("usage") if isinstance(prompt_result, dict) else None
            if isinstance(usage, dict):
                self._call_state.usage = usage
                self._record_usage(usage)

            model_key = base_model or requested_model or str(catalog.get("current_model") or "").strip()
            self._record_context_size(model_key, getattr(self._call_state, "context_size", None))
            return "".join(text_parts), "".join(reasoning_parts)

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

    def probe_session(self, *, timeout_seconds: float = 15.0) -> dict[str, Any]:
        """Start a short-lived discovery session, cache its parsed catalog, and return it."""
        with self._session(timeout_seconds, allow_file_requests=False) as (session, _):
            info = parse_session_catalog(session)
            self._store_session_info(info)
            return info

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        """Return advertised base model IDs from a short-lived ACP session."""
        return self.probe_session(timeout_seconds=timeout_seconds)["model_ids"]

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
