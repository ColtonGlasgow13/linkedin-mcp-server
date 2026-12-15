"""A detached frame is a lost tab, not a portal, a CAPTCHA or a dead session.

Measured on the deployed server: on a LinkedIn page embedding cross-origin
frames, the page's main frame ended up bound to a subframe (an invisible
reCAPTCHA Enterprise anchor, a CDN beacon). Every later ``goto`` on that tab
failed with "Frame was detached" and ``page.url`` named the subframe, which the
off-LinkedIn check reported as a captive portal. A fresh tab in the same
context loaded LinkedIn normally with the same session.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from patchright.async_api import Error as PatchrightError

from linkedin_mcp_server import dependencies
from linkedin_mcp_server.core.browser import BrowserManager
from linkedin_mcp_server.core.exceptions import (
    BrowserTabLostError,
    OffLinkedInLandingError,
    is_frame_detached,
)
from linkedin_mcp_server.dependencies import READ_ONLY_TOOLS, tool_errors
from linkedin_mcp_server.error_handler import raise_tool_error
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

DETACHED = (
    "Page.goto: Frame was detached\nCall log:\n"
    '  - navigating to "https://www.linkedin.com/in/someone/", '
    'waiting until "domcontentloaded"\n'
)


class TestRecognition:
    def test_the_driver_message(self):
        assert is_frame_detached(PatchrightError(DETACHED))

    def test_through_whatever_it_was_turned_into(self):
        try:
            try:
                raise PatchrightError(DETACHED)
            except PatchrightError:
                raise OffLinkedInLandingError("https://www.google.com")
        except OffLinkedInLandingError as converted:
            assert is_frame_detached(converted)

    def test_a_real_portal_is_not_one(self):
        assert not is_frame_detached(OffLinkedInLandingError("https://portal.invalid"))
        assert not is_frame_detached(PatchrightError("net::ERR_TIMED_OUT"))

    def test_the_report_names_it_a_glitch_and_not_a_block(self):
        with pytest.raises(ToolError) as raised:
            raise_tool_error(BrowserTabLostError(), "get_person_profile")
        text = str(raised.value)
        assert "not a LinkedIn block, CAPTCHA or network problem" in text
        assert "captive portal" not in text
        assert "Run the tool again" in text


class TestTheNavigation:
    async def test_is_reported_as_a_lost_tab_before_any_portal_check(self, mock_page):
        navigator = PageNavigator(PageSession(mock_page))
        mock_page.url = (
            "https://www.google.com/recaptcha/enterprise/anchor?size=invisible"
        )
        mock_page.goto = AsyncMock(side_effect=PatchrightError(DETACHED))

        with patch(
            "linkedin_mcp_server.linkedin.navigation.resolve_remember_me_prompt",
            new_callable=AsyncMock,
        ) as remember_me:
            with pytest.raises(BrowserTabLostError):
                await navigator._goto_with_auth_checks(
                    "https://www.linkedin.com/in/someone/"
                )

        # Nothing was clicked on the subframe standing in for the page.
        remember_me.assert_not_awaited()


class TestTheBrowserManager:
    async def test_opens_the_new_tab_before_closing_the_old_one(self):
        manager = BrowserManager.__new__(BrowserManager)
        order: list[str] = []
        old, fresh = MagicMock(), MagicMock()
        old.is_closed.return_value = False
        old.close = AsyncMock(side_effect=lambda: order.append("close old"))

        async def new_page() -> Any:
            order.append("open new")
            return fresh

        manager._context = MagicMock(new_page=new_page)
        manager._page = old
        with patch.object(
            BrowserManager,
            "_windowless",
            new_callable=lambda: property(lambda _: False),
        ):
            assert await manager.replace_page() is fresh

        assert manager.page is fresh
        assert order == ["open new", "close old"]


def _wrapped(name: str, failures: list[BaseException]) -> tuple[Any, AsyncMock]:
    """A tool named *name* that fails with each of *failures*, then answers."""
    body = AsyncMock(side_effect=[*failures, {"ok": True}])

    async def tool(ctx: Any = None) -> dict[str, Any]:
        return await body()

    tool.__name__ = name
    tool.__qualname__ = name
    return tool_errors(tool), body


class TestTheToolBoundary:
    async def test_a_read_runs_again_on_a_fresh_tab(self):
        tool, body = _wrapped("get_person_profile", [PatchrightError(DETACHED)])
        with patch.object(
            dependencies, "replace_lost_tab", AsyncMock(return_value=True)
        ) as replace:
            assert await tool() == {"ok": True}
        assert body.await_count == 2
        replace.assert_awaited_once()

    async def test_a_portal_verdict_built_on_it_is_retried_too(self):
        try:
            try:
                raise PatchrightError(DETACHED)
            except PatchrightError:
                raise OffLinkedInLandingError("https://www.google.com")
        except OffLinkedInLandingError as converted:
            failure = converted
        tool, body = _wrapped("get_company_employees", [failure])
        with patch.object(
            dependencies, "replace_lost_tab", AsyncMock(return_value=True)
        ):
            assert await tool() == {"ok": True}
        assert body.await_count == 2

    async def test_a_read_is_retried_only_once(self):
        tool, body = _wrapped(
            "get_person_profile",
            [PatchrightError(DETACHED), PatchrightError(DETACHED)],
        )
        with patch.object(
            dependencies, "replace_lost_tab", AsyncMock(return_value=True)
        ) as replace:
            with pytest.raises(ToolError) as raised:
                await tool()
        assert body.await_count == 2
        assert replace.await_count == 2, "the second lost tab is replaced as well"
        assert "happened again on a fresh tab" in str(raised.value)

    async def test_a_write_is_never_repeated(self):
        tool, body = _wrapped("connect_with_person", [PatchrightError(DETACHED)])
        with patch.object(
            dependencies, "replace_lost_tab", AsyncMock(return_value=True)
        ) as replace:
            with pytest.raises(ToolError) as raised:
                await tool()
        assert body.await_count == 1
        replace.assert_awaited_once()
        assert "browser glitch" in str(raised.value)

    async def test_no_retry_when_the_tab_could_not_be_replaced(self):
        tool, body = _wrapped("get_person_profile", [PatchrightError(DETACHED)])
        with patch.object(
            dependencies, "replace_lost_tab", AsyncMock(return_value=False)
        ):
            with pytest.raises(ToolError):
                await tool()
        assert body.await_count == 1

    async def test_other_failures_are_untouched(self):
        tool, body = _wrapped(
            "get_person_profile", [OffLinkedInLandingError("https://portal.invalid")]
        )
        with patch.object(dependencies, "replace_lost_tab", AsyncMock()) as replace:
            with pytest.raises(ToolError) as raised:
                await tool()
        assert body.await_count == 1
        replace.assert_not_awaited()
        assert "captive portal" in str(raised.value)


async def test_the_retry_list_matches_the_read_only_annotations():
    from linkedin_mcp_server.tools.company import register_company_tools
    from linkedin_mcp_server.tools.feed import register_feed_tools
    from linkedin_mcp_server.tools.job import register_job_tools
    from linkedin_mcp_server.tools.messaging import register_messaging_tools
    from linkedin_mcp_server.tools.network import register_network_tools
    from linkedin_mcp_server.tools.person import register_person_tools
    from linkedin_mcp_server.tools.post import register_post_tools

    mcp = FastMCP("annotations")
    for register in (
        register_person_tools,
        register_company_tools,
        register_job_tools,
        register_messaging_tools,
        register_network_tools,
        register_feed_tools,
        register_post_tools,
    ):
        register(mcp, tool_timeout=60)

    read_only = {
        tool.name
        for tool in await mcp.list_tools()
        if tool.annotations is not None and tool.annotations.read_only_hint
    }
    assert read_only == READ_ONLY_TOOLS
