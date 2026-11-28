"""Parse Google ``429 RESOURCE_EXHAUSTED`` details out of ``agy acp`` JSON-RPC errors.

``agy`` forwards Cloud Code / Gemini API failures as JSON-RPC errors whose ``message`` and ``data``
may carry a ``google.rpc.Status`` payload (sometimes JSON-encoded inside a string)::

    {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "...",
               "details": [{"@type": ".../google.rpc.ErrorInfo", "reason": "QUOTA_EXHAUSTED",
                            "metadata": {"quotaResetDelay": "2h3m", "quotaResetTimeStamp": "..."}},
                           {"@type": ".../google.rpc.QuotaFailure",
                            "violations": [{"quotaMetric": "...", "quotaId": "...PerDay..."}]},
                           {"@type": ".../google.rpc.RetryInfo", "retryDelay": "41s"}]}}

:func:`parse_quota_details` walks whatever shape arrives and returns a flat summary that the client
surfaces in its error text and the profile uses to tell a short per-minute throttle (retry) from a
hard quota/window exhaustion (fail over immediately instead of re-sending a 100k-token prompt).
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any

# A provider-declared wait longer than this is not worth riding out in the retry loop.
HARD_QUOTA_RETRY_THRESHOLD_SECONDS = 120.0

# AGY_RETRIES_EXHAUSTED: synthetic reason for a 429 that ``agy acp`` already retried internally (~140 s)
# before handing it back as reply text; retrying it again from Hermes only repeats that wait.
_HARD_REASONS = frozenset({"QUOTA_EXHAUSTED", "INSUFFICIENT_QUOTA", "BILLING_DISABLED", "AGY_RETRIES_EXHAUSTED"})
_CAPACITY_REASONS = frozenset({"MODEL_CAPACITY_EXHAUSTED", "CAPACITY_EXHAUSTED", "SERVER_OVERLOADED"})
_RATE_REASONS = frozenset({"RATE_LIMIT_EXCEEDED", "RESOURCE_EXHAUSTED"})
_HARD_TEXT_MARKERS = (
    "exhausted your capacity",
    "exhausted your quota",
    "quota will reset",
    "quota exceeded for quota metric",
    "daily limit",
    "per day",
    "perday",
    "insufficient quota",
)
_CAPACITY_TEXT_MARKERS = ("no capacity available", "model is overloaded", "model_capacity_exhausted")
_RATE_TEXT_MARKERS = ("resource_exhausted", "resource exhausted", "rate limit", "ratelimit", "too many requests", "429", "quota")
_DAILY_QUOTA_RE = re.compile(r"per\s*day|perday|daily", re.IGNORECASE)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", re.IGNORECASE)
_DURATION_TEXT_RE = re.compile(
    r"(?:reset|retry)[a-z ]*?(?:after|in)\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)",
    re.IGNORECASE,
)
_MAX_WALK_DEPTH = 8


def parse_duration_seconds(value: Any) -> float | None:
    """Parse ``"41s"``, ``"1.5s"``, ``"2h3m4s"``, ``"500ms"`` or a bare number into seconds."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    if isinstance(value, dict):
        # protobuf Duration JSON: {"seconds": "41", "nanos": 0}
        try:
            return float(value.get("seconds") or 0) + float(value.get("nanos") or 0) / 1e9
        except (TypeError, ValueError):
            return None
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        return float(text)
    except ValueError:
        pass
    total, matched = 0.0, False
    for number, unit in _DURATION_PART_RE.findall(text):
        matched = True
        amount = float(number)
        unit = unit.lower()
        total += amount * {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}[unit]
    return total if matched else None


def _parse_timestamp(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value) / (1000.0 if value > 1e12 else 1.0)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _maybe_json(value: str) -> Any:
    start = value.find("{")
    if start < 0:
        return None
    for end in (len(value), value.rfind("}") + 1):
        try:
            return json.loads(value[start:end])
        except (ValueError, TypeError):
            continue
    return None


def parse_quota_details(*sources: Any, now: float | None = None) -> dict[str, Any]:
    """Collect status/reason/quota metric/retry delay/reset time from arbitrarily nested error payloads.

    Returns an empty dict when nothing quota-related is found. Keys (all optional):
    ``http_status``, ``status``, ``reasons``, ``quota_metrics``, ``quota_ids``, ``retry_after``
    (seconds), ``reset_at`` (epoch seconds), ``message``.
    """
    now = time.time() if now is None else now
    found: dict[str, Any] = {"reasons": [], "quota_metrics": [], "quota_ids": []}
    delays: list[float] = []
    resets: list[float] = []
    texts: list[str] = []

    def _add_unique(key: str, value: Any) -> None:
        if isinstance(value, str) and value.strip() and value.strip() not in found[key]:
            found[key].append(value.strip())

    def _walk(node: Any, depth: int) -> None:
        if depth > _MAX_WALK_DEPTH:
            return
        if isinstance(node, str):
            texts.append(node)
            parsed = _maybe_json(node) if "{" in node else None
            if parsed is not None:
                _walk(parsed, depth + 1)
            return
        if isinstance(node, list):
            for item in node:
                _walk(item, depth + 1)
            return
        if not isinstance(node, dict):
            return
        code = node.get("code")
        if isinstance(code, int) and not isinstance(code, bool) and 400 <= code < 600:
            found.setdefault("http_status", code)
        status = node.get("status")
        if isinstance(status, str) and status.isupper():
            found.setdefault("status", status)
        if isinstance(node.get("reason"), str):
            _add_unique("reasons", node["reason"].upper())
        for key in ("quotaMetric", "quota_metric"):
            _add_unique("quota_metrics", node.get(key))
        for key in ("quotaId", "quota_id", "quotaLimit"):
            _add_unique("quota_ids", node.get(key))
        for key in ("retryDelay", "retry_delay", "quotaResetDelay", "retryAfter", "retry_after"):
            seconds = parse_duration_seconds(node.get(key))
            if seconds is not None:
                delays.append(seconds)
        for key in ("quotaResetTimeStamp", "quotaResetTime", "resetTime", "reset_at", "resetAt"):
            ts = _parse_timestamp(node.get(key))
            if ts is not None:
                resets.append(ts)
        if isinstance(node.get("message"), str) and "message" not in found:
            found["message"] = node["message"].strip()
        for key, value in node.items():
            if key in ("code", "status", "reason"):
                continue
            if isinstance(value, (dict, list, str)):
                _walk(value, depth + 1)

    for source in sources:
        _walk(source, 0)

    for text in texts:
        match = _DURATION_TEXT_RE.search(text)
        if match:
            seconds = parse_duration_seconds(match.group(1))
            if seconds is not None:
                delays.append(seconds)

    if delays:
        found["retry_after"] = max(delays)
    future_resets = [ts for ts in resets if ts > now]
    if future_resets:
        found["reset_at"] = max(future_resets)
        found.setdefault("retry_after", max(0.0, found["reset_at"] - now))
    elif "retry_after" in found:
        found["reset_at"] = now + found["retry_after"]

    blob = " ".join(texts).lower()
    is_quota = (
        found.get("http_status") == 429
        or found.get("status") == "RESOURCE_EXHAUSTED"
        or any(r in _HARD_REASONS | _CAPACITY_REASONS | _RATE_REASONS for r in found["reasons"])
        or any(m in blob for m in _HARD_TEXT_MARKERS + _CAPACITY_TEXT_MARKERS + _RATE_TEXT_MARKERS)
    )
    if not is_quota:
        return {}
    found["_text"] = blob
    return {k: v for k, v in found.items() if v not in ([], None)}


def classify_quota(details: dict[str, Any]) -> str | None:
    """Return ``"hard"`` (window/daily quota spent), ``"capacity"`` (server-side), ``"rate"`` or None."""
    if not details:
        return None
    reasons = set(details.get("reasons") or ())
    blob = str(details.get("_text") or "")
    if reasons & _CAPACITY_REASONS or any(m in blob for m in _CAPACITY_TEXT_MARKERS):
        return "capacity"
    quota_names = " ".join([*details.get("quota_metrics", ()), *details.get("quota_ids", ())])
    retry_after = details.get("retry_after")
    if (
        reasons & _HARD_REASONS
        or _DAILY_QUOTA_RE.search(quota_names)
        or any(m in blob for m in _HARD_TEXT_MARKERS)
        or (isinstance(retry_after, (int, float)) and retry_after > HARD_QUOTA_RETRY_THRESHOLD_SECONDS)
    ):
        return "hard"
    return "rate"


def summarize_quota(details: dict[str, Any], *, now: float | None = None) -> str:
    """One-line human summary, e.g. ``reason=QUOTA_EXHAUSTED; metric=...; retry in 2h3m; resets 2026-...Z``."""
    if not details:
        return ""
    now = time.time() if now is None else now
    parts: list[str] = []
    if details.get("status"):
        parts.append(f"status={details['status']}")
    if details.get("reasons"):
        parts.append("reason=" + ",".join(details["reasons"]))
    if details.get("quota_metrics"):
        parts.append("metric=" + ",".join(details["quota_metrics"]))
    if details.get("quota_ids"):
        parts.append("quota=" + ",".join(details["quota_ids"]))
    retry_after = details.get("retry_after")
    if isinstance(retry_after, (int, float)):
        parts.append(f"retry in {_format_seconds(retry_after)}")
    reset_at = details.get("reset_at")
    if isinstance(reset_at, (int, float)) and reset_at > now:
        parts.append("resets " + datetime.fromtimestamp(reset_at, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    kind = classify_quota(details)
    if kind:
        parts.append(f"kind={kind}")
    return "; ".join(parts)


def _format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s".replace(".0s", "s")
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return "".join(f"{v}{u}" for v, u in ((hours, "h"), (minutes, "m"), (secs, "s")) if v) or "0s"
