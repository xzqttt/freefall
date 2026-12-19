"""Offline unit tests for the local Magpie proxy provider."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.cli import _key_vendor
from freefall.config import Config, load_config
from freefall.decide import get_decider
from freefall.providers import _http, get_provider
from freefall.providers.base import Message
from freefall.providers.magpie import DEFAULT_MODEL, REASONING_HEADROOM
from freefall.safety import egress
from freefall.types import Frame

FRAME = Frame(b"jpg", 400, 200, 0.0)
MSGS = [Message("system", "sys"), Message("user", "click submit")]


def _sse(events: list[dict]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


@pytest.fixture
def mock_http(monkeypatch):
    seen: list[httpx.Request] = []

    def install(handler):
        def wrapped(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        c = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
        monkeypatch.setattr(_http, "client", lambda base_url="": c)
        return seen

    return install


def _collect(provider, max_tokens: int = 50, images=(FRAME,)) -> str:
    async def go():
        return "".join([c async for c in provider.stream(MSGS, images=images, max_tokens=max_tokens)])

    return asyncio.run(go())


@pytest.mark.parametrize("spec", ["magpie:", f"magpie:{DEFAULT_MODEL}"])
def test_magpie_defaults_headroom_thinking_and_stream(mock_http, monkeypatch, spec):
    monkeypatch.delenv("MAGPIE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    seen = mock_http(
        lambda r: _sse(
            [
                {"choices": [{"delta": {"content": "click 300 140\n"}}]},
                {
                    "choices": [{"delta": {"content": 'done "ok"\n'}}],
                    "usage": {"prompt_tokens": 88, "completion_tokens": 46},
                },
            ]
        )
    )
    p = get_provider(spec, Config())
    assert p.model == DEFAULT_MODEL
    assert p.coordinate_space == "pixels"
    assert _collect(p, max_tokens=50) == 'click 300 140\ndone "ok"\n'

    req = seen[0]
    assert str(req.url) == "http://127.0.0.1:3425/v1/chat/completions"
    assert "authorization" not in req.headers
    body = json.loads(req.content)
    assert body["model"] == DEFAULT_MODEL
    assert body["max_tokens"] == 50 + REASONING_HEADROOM
    assert body["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in body
    assert p.timing.input_tokens == 88 and p.timing.output_tokens == 46


def test_magpie_reasoning_effort_overrides_thinking_disabled(mock_http, monkeypatch):
    monkeypatch.delenv("MAGPIE_API_KEY", raising=False)
    seen = mock_http(lambda r: _sse([{"choices": [{"delta": {"content": 'done "ok"\n'}}]}]))
    cfg = Config(reasoning_effort="low")
    p = get_provider("magpie:workbuddy/hy4flash-free", cfg)
    _collect(p, max_tokens=100, images=())
    body = json.loads(seen[0].content)
    assert body["reasoning_effort"] == "low"
    assert "thinking" not in body
    assert body["max_tokens"] == 100 + REASONING_HEADROOM


def test_magpie_key_is_isolated_from_openai_compatible(mock_http, monkeypatch):
    monkeypatch.delenv("MAGPIE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "other-key")
    seen = mock_http(lambda r: _sse([{"choices": [{"delta": {"content": "wait 1\n"}}]}]))
    _collect(get_provider("magpie:", Config()), images=())
    assert "authorization" not in seen[0].headers

    monkeypatch.setenv("MAGPIE_API_KEY", "magpie-secret")
    _collect(get_provider("magpie:", Config()), images=())
    assert seen[1].headers["authorization"] == "Bearer magpie-secret"


def test_magpie_egress_is_not_treated_as_local():
    cfg = Config(provider=f"magpie:{DEFAULT_MODEL}")
    assert not egress.is_local("provider", cfg.provider, cfg)
    assert egress.check("provider", cfg.provider, cfg) == cfg.provider
    assert _key_vendor(cfg.provider) is None


def test_magpie_routing_company_for_app_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_PROVIDER", raising=False)
    same = tmp_path / "same.toml"
    same.write_text('provider = "magpie:workbuddy/other"\n')
    cfg_same = load_config(same, app_provider=f"magpie:{DEFAULT_MODEL}")
    assert cfg_same.provider == "magpie:workbuddy/other"

    other = tmp_path / "other.toml"
    other.write_text('provider = "magpie:deepseek/deepseek-flash"\n')
    cfg_other = load_config(other, app_provider=f"magpie:{DEFAULT_MODEL}")
    assert cfg_other.provider == f"magpie:{DEFAULT_MODEL}"
    assert "on another service" in cfg_other.provider_note


def test_magpie_works_as_structured_decider(mock_http, monkeypatch):
    monkeypatch.delenv("MAGPIE_API_KEY", raising=False)
    reply = '{"answers":[{"name":"risky","type":"predicate","probability":0.1}]}'
    mock_http(lambda r: _sse([{"choices": [{"delta": {"content": reply}}]}]))
    decider = get_decider(f"structured:magpie:{DEFAULT_MODEL}", Config())
    from freefall.decide.base import Question

    ans = asyncio.run(decider.decide([Question("risky", "predicate", "risky?")], text="click", images=()))
    assert len(ans) == 1 and ans[0].probability == 0.1
