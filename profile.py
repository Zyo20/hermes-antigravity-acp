"""ProviderProfile implementation for Google Antigravity ACP."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from providers.base import ProviderProfile

if TYPE_CHECKING:
    from agent.account_usage import AccountUsageSnapshot

from .catalog import (
    ARGS_ENV_VAR,
    COMMAND_ENV_VARS,
    DEFAULT_ARGS,
    DEFAULT_AUX_MODEL,
    DEFAULT_COMMAND,
    DEFAULT_THOUGHT_LEVELS,
    FALLBACK_MODELS,
    LOGIN_ARGS,
    MARKER_BASE_URL,
    MODEL_ALIASES,
    MODEL_CAPABILITIES,
    PROVIDER_ALIASES,
    PROVIDER_NAME,
    build_account_usage_snapshot,
    split_model_and_effort,
    strip_provider_prefix,
)
from .client import AntigravityACPClient
from .quota import classify_quota, parse_quota_details, summarize_quota

logger = logging.getLogger(__name__)

_AUTH_ERROR_MARKERS = ("login", "auth", "unauthorized", "unauthenticated", "-32000")


def _quota_details_for(error: Any, message: str, error_code: Any, body: Any) -> dict[str, Any]:
    details = getattr(error, "quota", None)
    if isinstance(details, dict) and details:
        return details
    return parse_quota_details(getattr(error, "rpc_error", None), body, message, str(error_code or ""), str(error or ""))


def _classify_antigravity_error(
    error: Any,
    *,
    status_code: int | None = None,
    error_code: Any = None,
    message: str = "",
    body: Any = None,
    model: str | None = None,
) -> dict[str, Any] | None:
    """Classify Antigravity ACP auth and quota/rate-limit failures for retry vs. failover.

    * hard quota (``QUOTA_EXHAUSTED``, a per-day quota, "quota will reset after 3h", or a declared
      wait over two minutes): ``billing`` verdict, not retryable, fall back now. Hermes arms the
      primary's cooldown until ``reset_at`` instead of re-sending a 100k-token prompt N times.
    * server capacity (``MODEL_CAPACITY_EXHAUSTED``): ``overloaded``, retry with backoff then fall back.
    * short throttle (``RATE_LIMIT_EXCEEDED`` with a seconds-scale ``retryDelay``): ``rate_limit``.
    """
    del model
    details = _quota_details_for(error, message, error_code, body)
    kind = classify_quota(details) if details or status_code == 429 else None
    if status_code == 429 and kind is None:
        kind = "rate"
    if kind is not None:
        context: dict[str, Any] = {"antigravity_quota_kind": kind}
        if isinstance(details.get("reset_at"), (int, float)):
            context["reset_at"] = details["reset_at"]
        if isinstance(details.get("retry_after"), (int, float)):
            context["retry_after"] = details["retry_after"]
        summary = summarize_quota(details)
        if summary:
            context["antigravity_quota"] = summary
        if kind == "hard":
            context["quota_exhausted"] = True
            return {"reason": "billing", "retryable": False, "should_fallback": True, "error_context": context}
        if kind == "capacity":
            return {"reason": "overloaded", "retryable": True, "should_fallback": True, "error_context": context}
        return {"reason": "rate_limit", "retryable": True, "should_fallback": True, "error_context": context}
    text = f"{message or ''} {error_code or ''} {error or ''}".lower()
    if any(marker in text for marker in _AUTH_ERROR_MARKERS):
        return {"reason": "auth", "retryable": False, "should_fallback": True}
    return None


class AntigravityACPProfile(ProviderProfile):
    """Hermes ProviderProfile backed by ``agy acp --stdio``."""

    def __init__(self, **overrides: Any) -> None:
        defaults: dict[str, Any] = {
            "name": PROVIDER_NAME,
            "aliases": PROVIDER_ALIASES,
            "display_name": "Antigravity (Google ACP)",
            "description": "Google Antigravity subscription and models via the official agy ACP server",
            "signup_url": "https://antigravity.google/",
            "auth_type": "external_process",
            "api_mode": "chat_completions",
            "base_url": MARKER_BASE_URL,
            "process_command": DEFAULT_COMMAND,
            "process_args": DEFAULT_ARGS,
            "process_command_env_vars": COMMAND_ENV_VARS,
            "process_args_env_var": ARGS_ENV_VAR,
            "login_args": LOGIN_ARGS,
            "supports_health_check": False,
            "supports_model_listing": True,
            "supports_vision": True,
            "default_aux_model": DEFAULT_AUX_MODEL,
            "fallback_models": FALLBACK_MODELS,
            "model_aliases": dict(MODEL_ALIASES),
            "model_capabilities": dict(MODEL_CAPABILITIES),
            "strict_client": True,
            "classify_api_error": _classify_antigravity_error,
            "setup_reasoning_efforts": self.supported_reasoning_efforts,
        }
        defaults.update(overrides)
        super().__init__(**defaults)

    def create_client(self, **client_kwargs: Any) -> AntigravityACPClient:
        return AntigravityACPClient(**client_kwargs)

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        from hermes_cli.auth import resolve_external_process_provider_credentials
        from hermes_cli.auth_constants import AuthError

        try:
            creds = resolve_external_process_provider_credentials(PROVIDER_NAME)
        except AuthError as exc:
            return {
                "available": False,
                "logged_in": False,
                "plan": "",
                "detail": str(exc),
                "login_command": None,
            }

        command = creds["command"]
        args = creds.get("args", list(DEFAULT_ARGS))
        login_command = [command, *LOGIN_ARGS]
        client = self.create_client(command=command, args=args)

        try:
            info = client.probe_session(timeout_seconds=12.0)
        except Exception as exc:
            err_text = str(exc)
            lower = err_text.lower()
            if "auth" in lower or "login" in lower or "-32000" in lower:
                return {
                    "available": True,
                    "logged_in": False,
                    "plan": "",
                    "detail": f"Not signed in to Antigravity. Run `{DEFAULT_COMMAND} {' '.join(LOGIN_ARGS)}`.",
                    "login_command": login_command,
                }
            return {
                "available": False,
                "logged_in": False,
                "plan": "",
                "detail": err_text,
                "login_command": None,
            }

        tier = info.get("tier") if isinstance(info, dict) else None
        tier_name = ((tier or {}).get("name") if isinstance(tier, dict) else None) or "Antigravity"
        model_ids = (info.get("model_ids") if isinstance(info, dict) else None) or []
        return {
            "available": True,
            "logged_in": True,
            "plan": tier_name,
            "detail": f"Signed in ({tier_name}; {len(model_ids)} models via agy acp)",
            "login_command": login_command,
        }

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        del kwargs
        cached = AntigravityACPClient.get_cached_session_info(max_age_seconds=30.0)
        if isinstance(cached, dict) and cached.get("models"):
            return list(cached["models"])
        try:
            info = self.create_client().probe_session(timeout_seconds=15.0)
        except Exception as exc:
            logger.debug("discover_models(%s) failed: %s", self.name, exc)
            return None
        models = info.get("models") if isinstance(info, dict) else None
        return list(models) if models else None

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 15.0,
    ) -> list[str] | None:
        del api_key, base_url
        rows: list[dict[str, Any]] | None
        if timeout == 15.0:
            rows = self.discover_models()
        else:
            cached = AntigravityACPClient.get_cached_session_info(max_age_seconds=30.0)
            if isinstance(cached, dict) and cached.get("models"):
                rows = list(cached["models"])
            else:
                try:
                    info = self.create_client().probe_session(timeout_seconds=timeout)
                    raw_models = info.get("models") if isinstance(info, dict) else None
                    rows = list(raw_models) if raw_models else None
                except Exception as exc:
                    logger.debug("fetch_models(%s) failed: %s", self.name, exc)
                    rows = None
        if not rows:
            return None
        ids = [str(row["id"]) for row in rows if isinstance(row, dict) and row.get("id")]
        return ids or None

    def fetch_account_usage(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> AccountUsageSnapshot | None:
        del base_url, api_key
        probe_info = AntigravityACPClient.get_cached_session_info(max_age_seconds=60.0)
        unavailable_reason: str | None = None
        if probe_info is None:
            try:
                probe_info = self.create_client().probe_session(timeout_seconds=6.0)
            except Exception as exc:
                unavailable_reason = str(exc)
        return build_account_usage_snapshot(
            provider=self.name,
            probe_info=probe_info,
            local_usage=AntigravityACPClient.get_local_usage_totals(),
            unavailable_reason=unavailable_reason,
        )

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del context
        if isinstance(reasoning_config, dict) and reasoning_config.get("enabled") is not False:
            effort = str(reasoning_config.get("effort") or "").strip().lower()
            if effort:
                return ({}, {"reasoning_effort": effort})
        return ({}, {})

    def normalize_model_id(self, model: str, *, api_key: str = "") -> str | None:
        del api_key
        cleaned = strip_provider_prefix(model)
        if not cleaned:
            return None
        return MODEL_ALIASES.get(cleaned.lower(), cleaned)

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        model_id = strip_provider_prefix(model or "")
        if not model_id:
            return None
        cached = AntigravityACPClient.get_cached_session_info()
        if isinstance(cached, dict):
            by_model = cached.get("thought_levels_by_model") or {}
            if model_id in by_model:
                return tuple(by_model[model_id])
            base_model, _ = split_model_and_effort(model_id, by_model.keys())
            if base_model in by_model:
                return tuple(by_model[base_model])
        if model_id in DEFAULT_THOUGHT_LEVELS:
            return DEFAULT_THOUGHT_LEVELS[model_id]
        base_model, _ = split_model_and_effort(model_id, DEFAULT_THOUGHT_LEVELS.keys())
        if base_model in DEFAULT_THOUGHT_LEVELS:
            return DEFAULT_THOUGHT_LEVELS[base_model]
        return None

    def get_model_context_length(self, model: str) -> int | None:
        model_id = strip_provider_prefix(model or "")
        if not model_id:
            return None
        cached = AntigravityACPClient.get_cached_context_length(model_id)
        if cached is not None:
            return cached
        cap = MODEL_CAPABILITIES.get(model_id)
        if cap is None:
            base_model, _ = split_model_and_effort(model_id, MODEL_CAPABILITIES.keys())
            cap = MODEL_CAPABILITIES.get(base_model)
        if isinstance(cap, dict) and isinstance(cap.get("context_window"), int):
            return cap["context_window"]
        return None

    def invalidate_catalog_cache(self) -> None:
        AntigravityACPClient.clear_caches()


ANTIGRAVITY_ACP_PROFILE = AntigravityACPProfile()
