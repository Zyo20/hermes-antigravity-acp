"""Catalog constants, model capability metadata, and ACP session parsers for Antigravity."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.account_usage import AccountUsageSnapshot

PROVIDER_NAME = "antigravity-acp"
PROVIDER_ALIASES = ("antigravity", "agy", "agy-acp")
_PROVIDER_PREFIXES = tuple(p.lower() for p in (PROVIDER_NAME, *PROVIDER_ALIASES))
MARKER_BASE_URL = "acp://antigravity"
PLACEHOLDER_MODEL = "antigravity-acp"
DEFAULT_COMMAND = "agy"
DEFAULT_ARGS = ("acp", "--stdio")
COMMAND_ENV_VARS = ("HERMES_ANTIGRAVITY_ACP_COMMAND", "AGY_CLI_PATH")
ARGS_ENV_VAR = "HERMES_ANTIGRAVITY_ACP_ARGS"
LOGIN_ARGS = ("acp", "--login")
DEFAULT_AUX_MODEL = "gemini-3.8-flash"

# Longest-first so "-xhigh" is matched before "-high".
EFFORT_SUFFIXES = ("xhigh", "high", "medium", "low")
_EFFORT_ORDER = ("low", "medium", "high", "xhigh")

FALLBACK_MODELS = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "gpt-oss-120b-medium",
    "gemini-pro-orchestrator-neon",
    "gemini-pro-orchestrator",
    "gemini-pro-orchestrator-argon",
)

MODEL_ALIASES = {
    "neon": "gemini-4-neon",
    "carbon": "gemini-4-carbon",
    "argon": "gemini-4-argon",
    "hydrogen": "gemini-4-hydrogen",
    "flash": "gemini-3.8-flash",
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
    "gpt-oss": "gpt-oss-120b-medium",
    "orchestrator": "gemini-pro-orchestrator-neon",
}

DEFAULT_THOUGHT_LEVELS: dict[str, tuple[str, ...]] = {
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-argon": ("low", "medium", "high"),
    "gemini-3.8-flash": ("low", "medium", "high"),
    "claude-opus-5-5": ("low", "medium", "high"),
    "claude-sonnet-5-5": ("low", "medium", "high"),
    "gpt-oss-120b-medium": (),
    "gemini-pro-orchestrator-neon": (),
    "gemini-pro-orchestrator": (),
    "gemini-pro-orchestrator-argon": (),
}


def _model_family(model_id: str) -> str:
    if model_id.startswith("claude-"):
        return "claude"
    if model_id.startswith("gpt-oss"):
        return "gpt-oss"
    return "gemini"


def _context_window_for(model_id: str) -> int:
    if model_id.startswith("claude-"):
        return 200_000
    if model_id == "gpt-oss-120b-medium":
        return 131_072
    return 1_048_576


MODEL_CAPABILITIES: dict[str, dict[str, Any]] = {
    model_id: {
        "supports_reasoning": bool(DEFAULT_THOUGHT_LEVELS.get(model_id)),
        "supports_vision": model_id != "gpt-oss-120b-medium",
        "supports_tools": True,
        "context_window": _context_window_for(model_id),
        "model_family": _model_family(model_id),
    }
    for model_id in FALLBACK_MODELS
}


def extract_thought_level_options(config_options: Any) -> tuple[str, ...]:
    """Return advertised thought-level option values from ACP ``configOptions``."""
    if not isinstance(config_options, Iterable) or isinstance(config_options, (str, bytes, dict)):
        return ()
    for item in config_options:
        if not isinstance(item, dict):
            continue
        if item.get("category") != "thought_level" and item.get("id") != "thought_level":
            continue
        options = item.get("options")
        if not isinstance(options, Iterable) or isinstance(options, (str, bytes, dict)):
            return ()
        levels: list[str] = []
        seen: set[str] = set()
        for opt in options:
            if not isinstance(opt, dict) or "value" not in opt:
                continue
            value = str(opt["value"]).strip()
            if value and value not in seen:
                seen.add(value)
                levels.append(value)
        return tuple(levels)
    return ()


def strip_provider_prefix(model: str) -> str:
    """Strip a leading ``<provider>/`` or ``<provider>:`` prefix when present."""
    text = str(model or "").strip()
    if not text:
        return ""
    lower = text.lower()
    for prefix in _PROVIDER_PREFIXES:
        for sep in ("/", ":"):
            marker = prefix + sep
            if lower.startswith(marker):
                return text[len(marker) :].strip()
    return text


def split_model_and_effort(requested_model: str, base_models: Iterable[str]) -> tuple[str, str | None]:
    """Split an effort suffix from ``requested_model`` when the prefix is a known base model."""
    requested = strip_provider_prefix(requested_model)
    base_set = {str(m).strip() for m in base_models if str(m).strip()}
    if not requested:
        return ("", None)
    if requested in base_set:
        return (requested, None)
    for suffix in EFFORT_SUFFIXES:
        marker = f"-{suffix}"
        if requested.endswith(marker):
            prefix = requested[: -len(marker)]
            if prefix in base_set:
                return (prefix, suffix)
    return (requested, None)


def _find_model_config_option(config_options: Any) -> dict[str, Any] | None:
    if not isinstance(config_options, Iterable) or isinstance(config_options, (str, bytes, dict)):
        return None
    for item in config_options:
        if isinstance(item, dict) and (item.get("category") == "model" or item.get("id") == "model"):
            return item
    return None


def parse_session_catalog(session: dict[str, Any]) -> dict[str, Any]:
    """Parse ACP ``session/new`` output into normalized model, effort, and tier metadata."""
    session = session if isinstance(session, dict) else {}
    config_options = session.get("configOptions") or []
    models_block = session.get("models") if isinstance(session.get("models"), dict) else {}

    available_model_ids: list[str] = []
    seen_available: set[str] = set()
    raw_available = models_block.get("availableModels") or []
    for entry in raw_available:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("modelId") or "").strip()
        if model_id and model_id not in seen_available:
            seen_available.add(model_id)
            available_model_ids.append(model_id)

    base_entries: list[tuple[str, str]] = []
    seen_base: set[str] = set()
    model_opt = _find_model_config_option(config_options)
    if model_opt and isinstance(model_opt.get("options"), Iterable):
        for opt in model_opt["options"]:
            if not isinstance(opt, dict):
                continue
            base_id = str(opt.get("value") or "").strip()
            if not base_id or base_id in seen_base:
                continue
            seen_base.add(base_id)
            label = str(opt.get("name") or "").strip() or base_id
            base_entries.append((base_id, label))

    if not base_entries:
        for entry in raw_available:
            if not isinstance(entry, dict):
                continue
            raw_id = str(entry.get("modelId") or "").strip()
            if not raw_id:
                continue
            base_id, _ = split_model_and_effort(raw_id, FALLBACK_MODELS)
            if base_id and base_id not in seen_base:
                seen_base.add(base_id)
                label = str(entry.get("name") or "").strip() if base_id == raw_id else base_id
                base_entries.append((base_id, label or base_id))

    model_ids = [base_id for base_id, _ in base_entries]
    raw_current = ""
    if model_opt is not None:
        raw_current = str(model_opt.get("currentValue") or "").strip()
    if not raw_current:
        raw_current = str(models_block.get("currentModelId") or "").strip()
    current_model, _ = split_model_and_effort(raw_current, model_ids or FALLBACK_MODELS)

    avail_set = set(available_model_ids)
    live_thought_levels = extract_thought_level_options(config_options)
    thought_levels_by_model: dict[str, tuple[str, ...]] = {}
    model_rows: list[dict[str, str]] = []

    for base_id, label in base_entries:
        matched = tuple(effort for effort in _EFFORT_ORDER if f"{base_id}-{effort}" in avail_set)
        if matched:
            levels = matched
        elif base_id == current_model and live_thought_levels:
            levels = live_thought_levels
        else:
            levels = DEFAULT_THOUGHT_LEVELS.get(base_id, ())
        thought_levels_by_model[base_id] = levels
        model_rows.append(
            {
                "id": base_id,
                "label": label or base_id,
                "note": f"efforts: {'/'.join(levels)}" if levels else "",
            }
        )

    meta = session.get("_meta")
    ag_meta = meta.get("antigravity") if isinstance(meta, dict) else None
    raw_tier = ag_meta.get("tier") if isinstance(ag_meta, dict) else None
    tier = dict(raw_tier) if isinstance(raw_tier, dict) else None

    return {
        "models": model_rows,
        "model_ids": model_ids,
        "available_model_ids": available_model_ids,
        "thought_levels_by_model": thought_levels_by_model,
        "tier": tier,
        "current_model": current_model,
    }


def build_account_usage_snapshot(
    *,
    provider: str,
    probe_info: dict[str, Any] | None,
    local_usage: dict[str, int],
    unavailable_reason: str | None = None,
) -> AccountUsageSnapshot | None:
    """Build an honest ``AccountUsageSnapshot`` from ACP tier metadata and local token totals."""
    from agent.account_usage import AccountUsageSnapshot

    tier = probe_info.get("tier") if isinstance(probe_info, dict) else None
    tier_name = str(tier.get("name") or "").strip() or None if isinstance(tier, dict) else None
    tier_id = str(tier.get("id") or "").strip() if isinstance(tier, dict) else ""

    details: list[str] = []
    if tier_id:
        details.append(f"Tier: {tier_id}")
    if isinstance(probe_info, dict):
        model_count = len(probe_info.get("model_ids") or ())
        details.append(f"Models available: {model_count}")

    requests = int((local_usage or {}).get("requests", 0) or 0)
    if requests > 0:
        in_tok = int(local_usage.get("input_tokens", 0) or 0)
        out_tok = int(local_usage.get("output_tokens", 0) or 0)
        cached_tok = int(local_usage.get("cached_tokens", 0) or 0)
        thought_tok = int(local_usage.get("thought_tokens", 0) or 0)
        total_tok = int(local_usage.get("total_tokens", 0) or 0)
        details.append(
            f"Session usage: {requests} request(s) · {total_tok} tokens "
            f"({in_tok} in / {out_tok} out / {cached_tok} cached / {thought_tok} thought)"
        )

    return AccountUsageSnapshot(
        provider=provider,
        source="antigravity_acp",
        fetched_at=datetime.now(timezone.utc),
        title="Antigravity Account",
        plan=tier_name,
        windows=(),
        details=tuple(details),
        unavailable_reason=unavailable_reason,
    )
