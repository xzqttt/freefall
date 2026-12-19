"""Local Magpie proxy (127.0.0.1:3425), OpenAI-compatible Chat Completions.

Models such as ``workbuddy/hy4flash-free`` emit mandatory reasoning tokens
that count against ``max_tokens``. ``REASONING_HEADROOM`` reserves enough
budget so short ping checks and 600-token planner turns still produce content.
"""

from __future__ import annotations

from typing import Sequence

from .base import Frame, Message
from .openai_compatible import OpenAICompatibleProvider

DEFAULT_MODEL = "workbuddy/hy4flash-free"
REASONING_HEADROOM = 2048


class MagpieProvider(OpenAICompatibleProvider):
    """Streaming Chat Completions client for the local Magpie proxy."""

    DEFAULT_MODEL = DEFAULT_MODEL
    REASONING_HEADROOM = REASONING_HEADROOM
    vendor = "magpie"

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens + self.REASONING_HEADROOM)
        if not self.reasoning_effort:
            p["thinking"] = {"type": "disabled"}
        return p


def create(model: str, config) -> MagpieProvider:
    """Create a Magpie provider from config (defaults to the free vision model)."""
    return MagpieProvider(
        model or DEFAULT_MODEL,
        config.api_key("magpie"),
        config.base_url("magpie"),
        vendor="magpie",
        reasoning_effort=config.reasoning_effort,
    )
