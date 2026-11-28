"""Google Antigravity ACP model-provider plugin for Hermes Agent."""

from __future__ import annotations

from providers import register_provider

from .client import AntigravityACPClient
from .profile import ANTIGRAVITY_ACP_PROFILE, AntigravityACPProfile

__all__ = [
    "ANTIGRAVITY_ACP_PROFILE",
    "AntigravityACPClient",
    "AntigravityACPProfile",
    "register",
]


def register() -> None:
    """Register the Antigravity ACP provider profile with Hermes."""
    register_provider(ANTIGRAVITY_ACP_PROFILE)


register_provider(ANTIGRAVITY_ACP_PROFILE)
