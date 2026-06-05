"""Tests for the API server boot LLM self-test.

Validates that ``_boot_llm_selftest`` correctly classifies upstream
responses and returns a human-readable failure reason for the operator.

Catches the bug class that motivated this work: a gateway happily
binds its port and advertises ``connected`` even when the upstream
LLM is unreachable / 401 / 404.  After this change, the gateway
refuses to start in those cases and the operator sees a clear
error message in the boot log.
"""

import asyncio
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.platforms.api_server import APIServerAdapter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_adapter(**overrides):
    """Construct a minimal APIServerAdapter for self-test unit tests.

    Skips the full BasePlatformAdapter __init__ to avoid pulling in
    config.yaml, model resolution, and the actual platform wiring.
    """
    defaults = dict(
        name="test",
        host="127.0.0.1",
        port=8650,
        model_name="MiniMax-M3",
        api_key="sk-test-key",
    )
    defaults.update(overrides)
    adapter = APIServerAdapter.__new__(APIServerAdapter)
    for k, v in defaults.items():
        if k == "name":
            # Bypass the read-only `name` property by writing to __dict__.
            adapter.__dict__["name"] = v
        else:
            setattr(adapter, f"_{k}", v)
    return adapter


def _mock_response(status: int):
    """Build a mock aiohttp response that yields the given HTTP status."""
    resp = MagicMock()
    resp.status = status
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=None)
    return resp


def _patched_session_with(response):
    """Return a MagicMock that stands in for ``aiohttp.ClientSession``.

    The real call chain in the self-test is::

        async with aiohttp.ClientSession(timeout=...) as session:
            async with session.get(url, headers=...) as resp:
                status = resp.status

    So the mocked class needs to be an async-context-manager factory
    whose __aenter__ yields a session whose .get() returns another
    async-context-manager (the response).
    """
    session = MagicMock()
    session.get = MagicMock(return_value=response)
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)

    session_cls = MagicMock(return_value=session)
    session_cls.__aenter__ = AsyncMock(return_value=session)
    session_cls.__aexit__ = AsyncMock(return_value=None)
    return session_cls


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestBootLlmSelftestHappyPath:
    """The upstream is reachable and the credentials work."""

    @pytest.mark.asyncio
    async def test_200_returns_ok(self):
        adapter = _make_adapter()
        with patch.dict(os.environ, {"MINIMAX_BASE_URL": "https://api.example.com/v1"}, clear=False):
            with patch("aiohttp.ClientSession", _patched_session_with(_mock_response(200))):
                ok, err = await adapter._boot_llm_selftest()
        assert ok is True
        assert err == ""

    @pytest.mark.asyncio
    async def test_no_model_configured_passes(self):
        """Adapters without a model (CLI test harness) must not block boot."""
        adapter = _make_adapter(model_name="")
        ok, err = await adapter._boot_llm_selftest()
        assert ok is True
        assert err == ""


# ---------------------------------------------------------------------------
# Credential failures
# ---------------------------------------------------------------------------


class TestBootLlmSelftestAuthFailures:
    """The provider rejects the configured credentials."""

    @pytest.mark.asyncio
    async def test_401_returns_helpful_error(self):
        adapter = _make_adapter()
        with patch.dict(os.environ, {"MINIMAX_BASE_URL": "https://api.example.com/v1"}, clear=False):
            with patch("aiohttp.ClientSession", _patched_session_with(_mock_response(401))):
                ok, err = await adapter._boot_llm_selftest()
        assert ok is False
        assert "401" in err
        assert "API key" in err

    @pytest.mark.asyncio
    async def test_403_returns_helpful_error(self):
        adapter = _make_adapter()
        with patch.dict(os.environ, {"MINIMAX_BASE_URL": "https://api.example.com/v1"}, clear=False):
            with patch("aiohttp.ClientSession", _patched_session_with(_mock_response(403))):
                ok, err = await adapter._boot_llm_selftest()
        assert ok is False
        assert "403" in err


# ---------------------------------------------------------------------------
# Base-URL / transport failures
# ---------------------------------------------------------------------------


class TestBootLlmSelftestBaseUrlFailures:
    """The upstream exists but the URL/route is wrong."""

    @pytest.mark.asyncio
    async def test_404_returns_base_url_hint(self):
        adapter = _make_adapter()
        with patch.dict(os.environ, {"MINIMAX_BASE_URL": "https://api.minimax.io/anthropic"}, clear=False):
            with patch("aiohttp.ClientSession", _patched_session_with(_mock_response(404))):
                ok, err = await adapter._boot_llm_selftest()
        assert ok is False
        assert "404" in err
        assert "base URL" in err.lower() or "anthropic" in err.lower()


# ---------------------------------------------------------------------------
# Upstream / network failures
# ---------------------------------------------------------------------------


class TestBootLlmSelftestNetworkFailures:
    """Network-layer problems — provider is down, DNS broken, etc."""

    @pytest.mark.asyncio
    async def test_timeout_returns_descriptive_error(self):
        adapter = _make_adapter()
        with patch.dict(os.environ, {"MINIMAX_BASE_URL": "https://api.example.com/v1"}, clear=False):
            with patch("aiohttp.ClientSession", _patched_session_with(_mock_response(200))):
                # Override .get to raise TimeoutError on context-entry
                with patch("aiohttp.ClientSession") as SessionCls:
                    session = MagicMock()
                    session.__aenter__ = AsyncMock(return_value=session)
                    session.__aexit__ = AsyncMock(return_value=None)
                    session.get = MagicMock()
                    session.get.return_value.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError())
                    session.get.return_value.__aexit__ = AsyncMock(return_value=None)
                    SessionCls.return_value.__aenter__ = AsyncMock(return_value=session)
                    SessionCls.return_value.__aexit__ = AsyncMock(return_value=None)
                    ok, err = await adapter._boot_llm_selftest()
        assert ok is False
        assert "timeout" in err.lower()

    @pytest.mark.asyncio
    async def test_500_returns_upstream_degraded_error(self):
        adapter = _make_adapter()
        with patch.dict(os.environ, {"MINIMAX_BASE_URL": "https://api.example.com/v1"}, clear=False):
            with patch("aiohttp.ClientSession", _patched_session_with(_mock_response(500))):
                ok, err = await adapter._boot_llm_selftest()
        assert ok is False
        assert "500" in err
        assert "degraded" in err.lower() or "upstream" in err.lower()


# ---------------------------------------------------------------------------
# Missing configuration
# ---------------------------------------------------------------------------


class TestBootLlmSelftestMissingConfig:
    """No credentials in the environment at all."""

    @pytest.mark.asyncio
    async def test_no_api_key_returns_clear_error(self):
        adapter = _make_adapter(api_key="")
        with patch.dict(os.environ, {}, clear=True):
            ok, err = await adapter._boot_llm_selftest()
        assert ok is False
        assert "no API key" in err.lower() or "MINIMAX_API_KEY" in err

    @pytest.mark.asyncio
    async def test_aiohttp_unavailable_does_not_block_boot(self):
        """If aiohttp is somehow not importable, the self-test passes
        through (degraded safety: do not block boot on a missing dep)."""
        adapter = _make_adapter()
        with patch.dict(os.environ, {}, clear=True):
            with patch.dict(sys.modules, {"aiohttp": None}):
                ok, err = await adapter._boot_llm_selftest()
        assert ok is True
        assert err == ""
