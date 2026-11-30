"""Invitation actions taken on a loaded person page.

``connection.py`` answers what a profile's action area *says* about the
relationship and stays browser-free; this module is everything that reads
or touches that area: the structural signal probe, the More menu, the
incoming-request Accept click, the invite dialog, the non-submitting
note-quota probe and the verification re-read after a write.

Per the AGENTS.md LinkedIn Page Rules every decision here rests on a URL pattern
(``/preload/custom-invite/?vanityName=USER``, ``/in/USER/edit/intro/``,
``/messaging/compose/``), on the *presence* of an ARIA attribute
(``aria-label`` on a button versus an anchor, ``aria-expanded`` on the menu
opener) or on a structural count. No label value is read anywhere, so a
German or an opaquely labelled page classifies exactly as an English one;
``tests/test_action_signals_dom.py`` holds that line against a real DOM in
all four label sets.

The write gate is the reason the order of the checks below matters: the
invite deeplink fires only after ``has_invite_anchor`` is true, and the only
other thing that may open it is the note-quota probe, which never clicks a
primary button.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote_plus

import asyncio
import logging

from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.debug_trace import record_page_trace
from linkedin_mcp_server.core.destination import (
    linkedin_element,
    linkedin_handle,
    raise_if_off_linkedin,
)
from linkedin_mcp_server.core.exceptions import OffLinkedInLandingError
import linkedin_mcp_server.linkedin.connection as connection
from linkedin_mcp_server.linkedin.connection import ActionSignals
from linkedin_mcp_server.linkedin.invitations import (
    _LOAD_MORE_JS,
    _LOAD_MORE_LABELS,
    _LOAD_MORE_PAUSE,
    _MAIN_TEXT_LENGTH_JS,
    invitation_manager_url,
)
from linkedin_mcp_server.linkedin.identifiers import (
    normalize_person_identifier,
    person_profile_url,
)
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

logger = logging.getLogger(__name__)

# A messaging overlay (a minimised chat bubble LinkedIn keeps open across
# pages) is also a dialog. Its composer never belongs to an invite, and its
# buttons would otherwise join the positional picks below: measured live in
# September 2026, the last one was the chat's "Open send options" toggle.
_NOT_MESSAGING = ':not(:has([contenteditable="true"]))'
_DIALOG_SELECTOR = f'dialog[open]{_NOT_MESSAGING}, [role="dialog"]{_NOT_MESSAGING}'
_DIALOG_PREMIUM_LINK_SELECTOR = (
    'dialog[open] a[href*="/premium/"], [role="dialog"] a[href*="/premium/"]'
)
_DIALOG_TEXTAREA_SELECTOR = '[role="dialog"] textarea, dialog textarea'

# Shared JS function that walks up from any /messaging/compose/ anchor
# inside <main> to find the smallest ancestor that satisfies the
# action-root predicate (>=2 interactive children, >=1 button). This is
# the top-card action row regardless of LinkedIn's class names.
#
# Inlined into both ACTION_SIGNALS_JS and OPEN_MORE_BUTTON_JS so a
# single change to the heuristic propagates to both call sites.
_FIND_ACTION_ROOT_FN_JS = r"""
function isPendingAnchor(a) {
  // The Pending control: a labeled <a> that is not the invite deeplink.
  // Since 2026-11-05 the action row can also hold a labeled "Save" <a>
  // linking to the same profile URL. LinkedIn tags the Pending anchor's
  // componentkey with its invitation state
  // ("ConnectButtonstate:invitation:urn:li:member:<id>_pending") and gives
  // Save a random one, so an anchor that carries a componentkey counts only
  // when that key names an invitation. Anchors without a componentkey (the
  // earlier markup) count as before. The key is an internal identifier, not
  // translated text.
  //
  // Since 2026-11-11 Connect itself can render the same way: a labeled <a>
  // to the profile URL whose key ends in the "_connect" state
  // ("ConnectButtonstate:invitation:urn:li:member:<id>_connect"). That one
  // is isConnectAnchor, never Pending.
  if (!a.hasAttribute('aria-label')) return false;
  if ((a.getAttribute('href') || '').includes('/preload/custom-invite/')) return false;
  if (!a.hasAttribute('componentkey')) return true;
  if (isConnectAnchor(a)) return false;
  return /(^|[^a-z])invitation[^a-z]/i.test(a.getAttribute('componentkey'));
}
function isConnectAnchor(a) {
  // The Connect control in the markup seen 2026-11-11: a labeled <a> whose
  // componentkey names an invitation in the "_connect" state. Like the
  // Pending check this reads an internal identifier, not translated text.
  if (!a.hasAttribute('aria-label')) return false;
  return isConnectKey(a);
}
function isConnectKey(el) {
  return /(^|[^a-z])invitation[^a-z].*_connect$/i.test(
    el.getAttribute('componentkey') || ''
  );
}
function isMenuConnectAnchor(a, username) {
  // The More menu's Connect item in the 2026-11-11 markup: an unlabeled
  // <a role="menuitem"> keyed "..._connect" that links to the profile URL.
  // The menu is portal-rendered outside <main>, so it is matched by the
  // target's own /in/USER/ path and the menu role, which rules out sidebar
  // Connect controls for other members.
  if (!a.closest('[role="menu"]')) return false;
  if (!isConnectKey(a)) return false;
  let path = '';
  try {
    path = new URL(a.getAttribute('href') || '', location.href).pathname;
  } catch (e) {
    return false;
  }
  return (
    decodeURIComponent(path).replace(/\/+$/, '').toLowerCase() ===
    `/in/${username}`.toLowerCase()
  );
}
function findActionRoot(main) {
  const composeAnchors = main.querySelectorAll('a[href*="/messaging/compose/"]');
  for (const a of composeAnchors) {
    let el = a.parentElement;
    while (el && el !== main) {
      const interactive = el.querySelectorAll('button, a').length;
      const buttons = el.querySelectorAll('button').length;
      if (interactive >= 2 && buttons >= 1) {
        return el;
      }
      el = el.parentElement;
    }
  }
  return null;
}
"""

# Shared JS function that fingerprints the incoming-request action row.
# Incoming-request profiles render no Message button in the top card, so
# findActionRoot (compose-anchor walk) cannot locate their action row and
# would mis-anchor on sidebar mutual-connection cards instead. This walk
# anchors on button[aria-expanded] (the More button) and validates the
# smallest multi-button ancestor against the fingerprint verified live
# 2026-06-11 on two German-locale incoming-request profiles:
#
#   [button aria-label (Accept)] [button aria-label (Ignore)]
#   [button aria-expanded, no aria-label (More)]
#
# All checks are attribute presence and structural counts per the
# AGENTS.md LinkedIn Page Rules — no label values are read. Every guard kills
# a known false positive: total-button-count === 3 and labeled === 2
# exclude video-player control bars (play/mute/captions all carry
# aria-label); the unlabeled-expander check excludes player settings
# expanders (the profile More button never carries aria-label); the
# DOM-order guard excludes bars with trailing labeled buttons; the
# compose/invite/labeled-anchor exclusions kill follow_only, pending,
# connected top cards and sidebar cards. The scan continues over ALL
# expander candidates because cover-video profiles render the player's
# expander before the top-card row in DOM order.
#
# The search is scoped to the top card — the first <section> of <main>
# (falling back to main's first child, then main). Profile pages render
# the action row in the top card; feed, "people also viewed", and other
# widgets live in later sections. Without the scope an unrelated widget
# elsewhere in main with the same button shape could be misclassified and
# its first labeled button clicked.
#
# Inlined into ACTION_SIGNALS_JS and CLICK_INCOMING_ACCEPT_JS so a
# single change to the fingerprint propagates to both call sites.
_FIND_INCOMING_ACTION_ROW_FN_JS = r"""
function findIncomingActionRow(main) {
  const scope = main.querySelector('section') || main.firstElementChild || main;
  const matches = [];
  for (const expander of scope.querySelectorAll('button[aria-expanded]')) {
    let el = expander.parentElement;
    while (el && el !== scope && el !== main) {
      if (el.querySelectorAll('button').length >= 2) {
        const buttons = el.querySelectorAll('button');
        const labeled = el.querySelectorAll('button[aria-label]');
        const expanders = el.querySelectorAll('button[aria-expanded]');
        if (
          buttons.length === 3 &&
          labeled.length === 2 &&
          expanders.length === 1 &&
          !expanders[0].hasAttribute('aria-label') &&
          expanders[0].compareDocumentPosition(labeled[1]) &
            Node.DOCUMENT_POSITION_PRECEDING &&
          !el.querySelector('a[href*="/messaging/compose/"]') &&
          !el.querySelector('a[href*="/preload/custom-invite/"]') &&
          !el.querySelector('a[aria-label]')
        ) {
          matches.push(el);
        }
        break;
      }
      el = el.parentElement;
    }
  }
  // Require a unique match: a profile's top card has exactly one action
  // row. Ambiguity (two rows matching the shape) is treated as no match so
  // the irreversible Accept click never fires on a guessed control.
  return matches.length === 1 ? matches[0] : null;
}
"""

# Locale-independent connection-state probe. Returns four booleans;
# per AGENTS.md LinkedIn Page Rules, every signal is based on URL patterns
# or ARIA-attribute *presence* — never on label text values.
#
# - hasInvite: vanityName-scoped invite anchor anywhere in document.
#   Searches document (not main) so a post-More-menu reread sees
#   portal-rendered menu items. The vanityName parameter is unique to
#   the target user, so document-wide search has no false-positive risk.
#   Also true for a top-card Connect <a> keyed "..._connect" (seen
#   2026-11-11), which links to the profile URL instead of the deeplink.
# - hasComposeInActionRoot: any /messaging/compose/ anchor exists inside
#   the action root. Scoped to main (not document) to avoid the More
#   menu's "Send profile in a message" anchor, which is a compose URL
#   but lives outside the action area.
# - hasEditIntro: edit-intro URL exists, only rendered on own profile.
# - hasLabeledActionButton: at least one <button[aria-label]> inside the
#   action root. Primary action buttons (Follow / Connect /
#   Save in Sales Navigator) carry aria-label for screen readers; the
#   profile More button uses aria-expanded instead and is not counted.
# - hasLabeledActionAnchor: at least one <a[aria-label]> inside the
#   action root. LinkedIn renders the Pending state as an anchor (linking
#   back to the profile URL) carrying aria-label like "Pending, click to
#   withdraw…". The Message anchor has only aria-disabled, so a labeled
#   anchor is the locale-independent Pending signal. A labeled "Save"
#   anchor (seen 2026-11-05) is excluded by isPendingAnchor's componentkey
#   check.
# - hasIncomingActionRow: the incoming-request fingerprint matched (see
#   _FIND_INCOMING_ACTION_ROW_FN_JS). Computed independently of
#   findActionRoot, which cannot locate the top-card row on incoming
#   profiles (no compose anchor there) and would mis-anchor on sidebar
#   cards.
#
# The username is CSS-escaped before interpolation into attribute
# selectors to defend against malformed inputs containing characters
# that would otherwise break the selector syntax (quotes, brackets).
ACTION_SIGNALS_JS = (
    r"""
((username) => {
"""
    + _FIND_ACTION_ROOT_FN_JS
    + _FIND_INCOMING_ACTION_ROW_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return null;

  const safe = CSS.escape(username);
  const inviteSel = `a[href*="/preload/custom-invite/?vanityName=${safe}"]`;
  const editSel = `a[href*="/in/${safe}/edit/intro/"]`;

  const hasEditIntro = !!main.querySelector(editSel);

  const actionRoot = findActionRoot(main);

  // The deeplink anchor (earlier markup, and the More menu), or the
  // top-card Connect anchor keyed "_connect" (seen 2026-11-11). The latter
  // is scoped to the action root, so sidebar Connect controls for other
  // members never count.
  const hasInvite =
    !!document.querySelector(inviteSel) ||
    (!!actionRoot && [...actionRoot.querySelectorAll('a')].some(isConnectAnchor)) ||
    [...document.querySelectorAll('[role="menu"] a')].some(
      (a) => isMenuConnectAnchor(a, username)
    );

  let hasComposeInActionRoot = false;
  let hasLabeledActionButton = false;
  let hasLabeledActionAnchor = false;
  if (actionRoot) {
    hasComposeInActionRoot =
      !!actionRoot.querySelector('a[href*="/messaging/compose/"]');
    for (const b of actionRoot.querySelectorAll('button')) {
      if (b.hasAttribute('aria-label')) {
        hasLabeledActionButton = true;
        break;
      }
    }
    for (const a of actionRoot.querySelectorAll('a')) {
      if (isPendingAnchor(a)) {
        hasLabeledActionAnchor = true;
        break;
      }
    }
  }

  return {
    hasInvite,
    hasComposeInActionRoot,
    hasEditIntro,
    hasLabeledActionButton,
    hasLabeledActionAnchor,
    hasIncomingActionRow: !!findIncomingActionRow(main),
  };
})
"""
)

# Open the profile's More button, located inside the action root via the
# aria-expanded attribute. The aria-expanded attribute uniquely identifies
# the menu opener without text labels (the More button has no aria-label,
# while Follow/Connect/Pending buttons do — the inverse pattern). Returns
# true iff the click landed; the caller waits for [role='menu'] visibility
# before re-scanning signals.
OPEN_MORE_BUTTON_JS = (
    r"""
(() => {
"""
    + _FIND_ACTION_ROOT_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return false;
  const actionRoot = findActionRoot(main);
  if (!actionRoot) return false;
  const moreBtn = actionRoot.querySelector('button[aria-expanded]');
  if (!moreBtn) return false;
  moreBtn.click();
  return true;
})
"""
)

# Click Accept on an incoming-request profile. Accept is the FIRST labeled
# button in the fingerprinted row — primary actions render first in
# top-card action rows (Connect/Message lead on other profile states; the
# inverse of dialogs, where the primary button renders last). Clicking the
# second button would silently and irreversibly Ignore the request, so the
# click only fires when the full fingerprint matched.
CLICK_INCOMING_ACCEPT_JS = (
    r"""
(() => {
"""
    + _FIND_INCOMING_ACTION_ROW_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return false;
  const row = findIncomingActionRow(main);
  if (!row) return false;
  row.querySelectorAll('button[aria-label]')[0].click();
  return true;
})
"""
)


# Click the Pending control on a profile whose invitation is still awaiting a
# response. The control is the labeled <a> in the action root (see
# ActionSignals.has_labeled_action_anchor), and LinkedIn opens a withdraw
# confirmation dialog from it. Only the attribute's presence is read, never its
# value. A labeled invite anchor is Connect, never Pending, so it is skipped,
# and more than one remaining labeled anchor is ambiguous, so nothing is
# clicked: the dialog it would open is the only step before an irreversible
# withdraw.
CLICK_PENDING_WITHDRAW_JS = (
    r"""
(() => {
"""
    + _FIND_ACTION_ROOT_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return false;
  const actionRoot = findActionRoot(main);
  if (!actionRoot) return false;
  const pendingControls = [...actionRoot.querySelectorAll('a')].filter(
    isPendingAnchor
  );
  if (pendingControls.length !== 1) return false;
  pendingControls[0].click();
  return true;
})
"""
)


# The withdraw confirmation is scoped to the dialog the Pending click opened.
# Other dialogs can be open and visible on a profile at the same time, and a
# positional pick across all of them can land on one of theirs: measured live
# on 2026-10-31, the page-wide "last dialog button" click succeeded while the
# withdraw dialog stayed open. Before the Pending click every dialog that is
# already visible is marked; afterwards the one visible unmarked dialog is the
# withdraw dialog. The program takes the dialog selector as its argument.
_PREEXISTING_DIALOG_ATTR = "data-mcp-preexisting-dialog"
_WITHDRAW_CONFIRM_ATTR = "data-mcp-withdraw-confirm"
_VISIBLE_FN_JS = r"""
  const visible = (el) =>
    el.getClientRects().length > 0 &&
    (typeof el.checkVisibility !== 'function' || el.checkVisibility());
"""
_NEW_DIALOGS_FN_JS = (
    _VISIBLE_FN_JS
    + r"""
  const newDialogs = (selector) => {
    const open = [...document.querySelectorAll(selector)].filter(
      (d) => visible(d) && !d.hasAttribute('"""
    + _PREEXISTING_DIALOG_ATTR
    + r"""')
    );
    // A <dialog open> that wraps a role="dialog" matches twice; keep the
    // innermost, which is the one holding the buttons.
    return open.filter((d) => !open.some((o) => o !== d && d.contains(o)));
  };
"""
)

MARK_OPEN_DIALOGS_JS = (
    r"""
((selector) => {
"""
    + _VISIBLE_FN_JS
    + r"""
  for (const el of document.querySelectorAll('["""
    + _PREEXISTING_DIALOG_ATTR
    + r"""]')) {
    el.removeAttribute('"""
    + _PREEXISTING_DIALOG_ATTR
    + r"""');
  }
  let marked = 0;
  for (const d of document.querySelectorAll(selector)) {
    if (!visible(d)) continue;
    d.setAttribute('"""
    + _PREEXISTING_DIALOG_ATTR
    + r"""', '');
    marked += 1;
  }
  return marked;
})
"""
)

NEW_DIALOG_OPEN_JS = (
    r"""
((selector) => {
"""
    + _NEW_DIALOGS_FN_JS
    + r"""
  return newDialogs(selector).length;
})
"""
)

# Tag the primary (last visible) button of the single newly opened dialog for
# a trusted click from Python. Nothing is tagged unless exactly one new dialog
# is open and it holds at least two visible buttons (dismiss plus primary), so
# a lone close button is never mistaken for the confirmation.
# The dialog shell can show before its footer renders (measured live on
# 2026-11-01: one new dialog holding only its dismiss button), so the caller
# polls this until it tags or its render timeout runs out.
TAG_WITHDRAW_CONFIRM_JS = (
    r"""
((selector) => {
"""
    + _NEW_DIALOGS_FN_JS
    + r"""
  for (const el of document.querySelectorAll('["""
    + _WITHDRAW_CONFIRM_ATTR
    + r"""]')) {
    el.removeAttribute('"""
    + _WITHDRAW_CONFIRM_ATTR
    + r"""');
  }
  const dialogs = newDialogs(selector);
  if (dialogs.length !== 1) return {dialogs: dialogs.length, buttons: 0, tagged: false};
  const buttons = [...dialogs[0].querySelectorAll('button, [role="button"]')].filter(visible);
  if (buttons.length < 2) {
    // Structure only, never text: enough to tell a footer that has not
    // rendered yet from a different single-button dialog.
    const shape = buttons.map((b) => ({
      tag: b.tagName.toLowerCase(),
      aria: b.hasAttribute('aria-label'),
      type: b.getAttribute('type'),
    }));
    return {
      dialogs: 1,
      buttons: buttons.length,
      tagged: false,
      shape,
      all_buttons: dialogs[0].querySelectorAll('button, [role="button"]').length,
      descendants: dialogs[0].querySelectorAll('*').length,
    };
  }
  buttons[buttons.length - 1].setAttribute('"""
    + _WITHDRAW_CONFIRM_ATTR
    + r"""', '');
  return {dialogs: 1, buttons: buttons.length, tagged: true};
})
"""
)


# The sent invitation manager's own Withdraw control, for one member. Measured
# live 2026-11-30: on some profiles the Pending -> Withdraw dialog reports
# "Invitation ... withdrawn." and LinkedIn's server request returns no errors,
# yet the invitation stays pending on both the profile and the sent manager;
# the same member's card Withdraw in the sent manager removes it. Each card is
# the closest role="listitem" of a photo-only /in/<username>/ anchor, and it
# holds one labeled Withdraw control (an anchor, not a button) besides its
# profile links; the single visible button or non-profile anchor in the card
# carrying text is tagged for a trusted click.
# Structure only: nothing is tagged unless exactly one such control exists.
_SENT_CARD_WITHDRAW_ATTR = "data-mcp-sent-card-withdraw"
TAG_SENT_CARD_WITHDRAW_JS = (
    r"""
((username) => {
"""
    + _VISIBLE_FN_JS
    + r"""
  for (const el of document.querySelectorAll('["""
    + _SENT_CARD_WITHDRAW_ATTR
    + r"""]')) {
    el.removeAttribute('"""
    + _SENT_CARD_WITHDRAW_ATTR
    + r"""');
  }
  const main = document.querySelector('main');
  if (!main) return {found: false, tagged: false};
  const wanted = '/in/' + username.toLowerCase();
  const slug = (anchor) => {
    try {
      return decodeURIComponent(anchor.pathname).replace(/\/+$/, '').toLowerCase();
    } catch (e) {
      return anchor.pathname.replace(/\/+$/, '').toLowerCase();
    }
  };
  const cards = new Set();
  for (const anchor of main.querySelectorAll('a[href*="/in/"]')) {
    if (slug(anchor) !== wanted) continue;
    const card = anchor.closest('[role="listitem"]');
    if (card) cards.add(card);
  }
  if (cards.size !== 1) return {found: cards.size > 0, cards: cards.size, tagged: false};
  const card = [...cards][0];
  const controls = [
    ...card.querySelectorAll('button, [role="button"], a:not([href*="/in/"])'),
  ].filter(
    (b) => visible(b) && (b.innerText || '').trim()
  );
  if (controls.length !== 1) return {found: true, controls: controls.length, tagged: false};
  controls[0].setAttribute('"""
    + _SENT_CARD_WITHDRAW_ATTR
    + r"""', '');
  return {found: true, controls: 1, tagged: true};
})
"""
)
# Load-more steps before the sent manager is taken not to list the member:
# ten cards a step covers 500 pending invitations.
_SENT_MANAGER_MAX_STEPS = 50


def _connection_result(
    url: str,
    status: str,
    message: str,
    *,
    note_sent: bool = False,
    profile: str = "",
) -> dict[str, Any]:
    """Build a structured response for a profile connection attempt."""
    result: dict[str, Any] = {
        "url": url,
        "status": status,
        "message": message,
        "note_sent": note_sent,
    }
    if profile:
        result["profile"] = profile
    return result


def _withdraw_result(
    url: str,
    status: str,
    message: str,
    *,
    withdrawn: bool = False,
    profile: str = "",
) -> dict[str, Any]:
    """Build a structured response for an invitation withdrawal attempt."""
    result: dict[str, Any] = {
        "url": url,
        "status": status,
        "message": message,
        "withdrawn": withdrawn,
    }
    if profile:
        result["profile"] = profile
    return result


# One main-profile read of one member, by username. The person workflow owns
# that read and this one only ever needs its ``main_profile`` text, so the
# borrow is a callable rather than the reader: this module never learns what
# the facade is, and the day the read moves again only the wiring does.
ReadMainProfile = Callable[[str], Awaitable[dict[str, Any]]]


class ConnectionActions:
    """Send, accept and probe invitations for one LinkedIn member."""

    def __init__(
        self,
        session: PageSession,
        navigator: PageNavigator,
        read_main_profile: ReadMainProfile,
    ):
        self._session = session
        self._navigator = navigator
        self._read_main_profile = read_main_profile

    async def _dialog_is_open(self, *, timeout: int = 1000) -> bool:
        """Return whether a dialog is currently open (structural check)."""
        locator = self._session.page.locator(_DIALOG_SELECTOR)
        try:
            if await locator.count() == 0:
                return False
            await locator.first.wait_for(state="visible", timeout=timeout)
            return True
        except Exception:
            return False

    async def _click_dialog_primary_button(self, *, timeout: int = 5000) -> bool:
        """Click the last (primary/Send) button in the open dialog.

        LinkedIn consistently places the primary action as the last button.
        Returns False (rather than raising) when the click is intercepted or
        times out, so callers can fall back to a keyboard submit.
        """
        buttons = self._session.page.locator(
            f"{_DIALOG_SELECTOR} button, {_DIALOG_SELECTOR} [role='button']"
        )
        count = await buttons.count()
        if count == 0:
            return False
        try:
            async with linkedin_element(
                buttons.nth(count - 1), timeout=timeout
            ) as button:
                await button.click(timeout=timeout)
            return True
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Primary dialog button click failed", exc_info=True)
            return False

    async def _fill_dialog_textarea(self, value: str, *, timeout: int = 5000) -> bool:
        """Fill the first textarea inside the open dialog (structural)."""
        locator = self._session.page.locator(_DIALOG_TEXTAREA_SELECTOR).first
        try:
            if await self._session.page.locator(_DIALOG_TEXTAREA_SELECTOR).count() == 0:
                return False
            async with linkedin_element(locator, timeout=timeout) as textarea:
                await textarea.fill(value, timeout=timeout)
            return True
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Invite note fill failed", exc_info=True)
            return False

    async def _press_escape(self) -> None:
        """Press Escape in the current document, and only if it is LinkedIn's.

        Never through `page.keyboard`, which delivers to whatever document is
        current: a portal that replaced the page runs its own key handlers on
        it. Pressed on the handle of the element that has focus, or the body
        when nothing does: a handle press focuses its element first, so
        pressing on the body would take focus from a dialog whose own handler
        listens for Escape whenever the body can be focused. A document
        replaced after the check detaches the handle and fails the press
        instead of receiving it.

        Raises:
            OffLinkedInLandingError: When the current document is not LinkedIn's.
        """
        focused = await self._session.page.evaluate_handle(
            "() => document.activeElement || document.body"
        )
        element = focused.as_element()
        if element is None:
            await focused.dispose()
            async with linkedin_element(self._session.page.locator("body")) as body:
                await body.press("Escape")
            return
        async with linkedin_handle(element) as target:
            await target.press("Escape")

    async def _dismiss_dialog(self) -> None:
        """Dismiss any open dialog via Escape key (structural)."""
        await self._press_escape()
        try:
            await self._session.page.wait_for_selector(
                _DIALOG_SELECTOR, state="hidden", timeout=3000
            )
        except PlaywrightTimeoutError:
            pass

    async def _get_premium_upsell_message(self, *, timeout: int = 2500) -> str | None:
        """Return the raw LinkedIn Premium upsell dialog text when visible.

        LinkedIn intercepts invite-with-note flows with an upsell modal when
        the free personalized-note quota is exhausted. The detector itself is
        locale-independent: the modal links to ``/premium/...``. The returned
        message is the dialog text as rendered by LinkedIn, not a synthesized
        explanation.
        """
        locator = self._session.page.locator(_DIALOG_PREMIUM_LINK_SELECTOR).first
        try:
            await locator.wait_for(state="visible", timeout=timeout)
        except PlaywrightTimeoutError:
            return None
        except Exception:
            try:
                if not await locator.is_visible():
                    return None
            except Exception:
                return None

        try:
            message = await self._session.run_on_linkedin(
                """() => {
                    const link = document.querySelector(
                        'dialog[open] a[href*="/premium/"], [role="dialog"] a[href*="/premium/"]'
                    );
                    const dialog = link?.closest('dialog,[role="dialog"]');
                    return dialog?.innerText || dialog?.textContent || link?.innerText || '';
                }"""
            )
            if isinstance(message, str) and message.strip():
                return message.strip()
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Could not read Premium upsell dialog text", exc_info=True)

        # The snapshot above can fail because the page left mid-read, and then
        # neither the link nor the bare fact of a dialog is LinkedIn's. Both
        # are taken only from a page that still is.
        try:
            async with linkedin_element(locator, timeout=timeout) as link:
                link_text = await link.inner_text()
            if link_text.strip():
                return link_text.strip()
        except OffLinkedInLandingError:
            raise
        except Exception:
            pass
        raise_if_off_linkedin(self._session.page.url)
        return "LinkedIn Premium upsell modal detected."

    async def _open_more_menu(self) -> bool:
        """Open the profile's More (three-dot) menu in a locale-independent way.

        Locates the More button structurally as ``actionRoot
        button[aria-expanded]`` — the action-root walk discriminates the
        profile More button from any other More-labelled buttons elsewhere
        on the page (notably the video-player More on profiles with
        background videos), and ``aria-expanded`` distinguishes the menu
        opener from primary action buttons (which carry ``aria-label``
        instead). Returns True iff the click landed and a ``[role='menu']``
        became visible. The caller is expected to follow up with
        ``_read_action_signals`` to scan the now-rendered menu items for
        the vanityName invite anchor; this helper does not classify menu
        contents itself.
        """
        try:
            clicked = await self._session.run_on_linkedin(OPEN_MORE_BUTTON_JS)
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("More button click via JS failed", exc_info=True)
            return False
        if not clicked:
            return False
        try:
            # A visible menu only: profiles with a background video carry
            # hidden video-player menus earlier in the DOM, and waiting on
            # the first [role='menu'] match timed out on them (2026-11-11).
            await self._session.page.wait_for_selector(
                "[role='menu'] >> visible=true", timeout=3000
            )
            return True
        except PlaywrightTimeoutError:
            logger.debug("More menu did not appear after click")
            return False

    async def _click_incoming_accept(self) -> bool:
        """Click Accept on an incoming-request profile, locale-independently.

        Delegates to ``CLICK_INCOMING_ACCEPT_JS``: the click fires only
        when the full incoming-row fingerprint matches, and it targets the
        FIRST labeled button (Accept renders before Ignore — primary
        actions lead in top-card rows). Clicking the second button would
        silently and irreversibly Ignore the request; the strict
        fingerprint plus the caller's verify-after-click are the
        mitigations. Returns True iff the click landed.
        """
        try:
            return bool(await self._session.run_on_linkedin(CLICK_INCOMING_ACCEPT_JS))
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Incoming accept click via JS failed", exc_info=True)
            return False

    async def _click_pending_withdraw(self) -> bool:
        """Click the profile's Pending control, locale-independently.

        Delegates to ``CLICK_PENDING_WITHDRAW_JS``, which clicks only when the
        action root holds exactly one labeled anchor. The click opens LinkedIn's
        confirmation dialog and withdraws nothing by itself. Returns True iff
        the click landed.
        """
        try:
            return bool(await self._session.run_on_linkedin(CLICK_PENDING_WITHDRAW_JS))
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Pending control click via JS failed", exc_info=True)
            return False

    async def _mark_open_dialogs(self) -> None:
        """Mark every dialog already visible, before the Pending click."""
        try:
            await self._session.run_on_linkedin(MARK_OPEN_DIALOGS_JS, _DIALOG_SELECTOR)
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Marking open dialogs failed", exc_info=True)

    async def _new_dialog_count(self) -> int:
        try:
            return int(
                await self._session.run_on_linkedin(
                    NEW_DIALOG_OPEN_JS, _DIALOG_SELECTOR
                )
                or 0
            )
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("New dialog probe failed", exc_info=True)
            return 0

    async def _withdraw_dialog_is_open(self, *, timeout: float = 5.0) -> bool:
        """Poll until a dialog that was not open before the Pending click shows."""
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            if await self._new_dialog_count() > 0:
                return True
            if asyncio.get_running_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.25)

    async def _confirm_withdraw_dialog(
        self, *, timeout: float = 5.0, render_timeout: float = 4.0
    ) -> str:
        """Click the withdraw dialog's primary button and wait for it to close.

        Returns ``"confirmed"`` when the dialog closed after the click,
        ``"no_button"`` when no primary button could be identified or clicked
        (nothing was confirmed), and ``"stayed_open"`` when the click landed
        but the dialog is still open. Waits up to ``render_timeout`` seconds
        for the dialog's footer buttons to render before giving up.
        """
        loop = asyncio.get_running_loop()
        render_deadline = loop.time() + render_timeout
        while True:
            try:
                tag = await self._session.run_on_linkedin(
                    TAG_WITHDRAW_CONFIRM_JS, _DIALOG_SELECTOR
                )
            except OffLinkedInLandingError:
                raise
            except Exception:
                logger.debug(
                    "Tagging the withdraw confirm button failed", exc_info=True
                )
                tag = None
            if isinstance(tag, dict) and tag.get("tagged"):
                break
            if loop.time() >= render_deadline:
                logger.warning("Withdraw dialog primary button not identified: %s", tag)
                await record_page_trace(
                    self._session.page,
                    "withdraw-confirm-not-identified",
                    extra={"tag": tag},
                )
                return "no_button"
            await asyncio.sleep(0.25)
        try:
            async with linkedin_element(
                self._session.page.locator(f"[{_WITHDRAW_CONFIRM_ATTR}]").first,
                timeout=int(timeout * 1000),
            ) as button:
                await button.click(timeout=int(timeout * 1000))
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.warning("Withdraw confirm click failed", exc_info=True)
            return "no_button"
        deadline = asyncio.get_running_loop().time() + timeout
        while await self._new_dialog_count() > 0:
            if asyncio.get_running_loop().time() >= deadline:
                logger.warning(
                    "Withdraw dialog still open after confirm click: %s", tag
                )
                return "stayed_open"
            await asyncio.sleep(0.25)
        return "confirmed"

    async def _tag_sent_card_withdraw(self, username: str) -> dict[str, Any]:
        try:
            tag = await self._session.run_on_linkedin(
                TAG_SENT_CARD_WITHDRAW_JS, username
            )
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Tagging the sent card Withdraw failed", exc_info=True)
            return {}
        return tag if isinstance(tag, dict) else {}

    async def _withdraw_from_sent_manager(self, username: str) -> str:
        """Withdraw through the member's card in the sent invitation manager.

        Returns ``"confirmed"`` when the card's withdraw dialog was confirmed
        and closed, ``"not_listed"`` when the manager has no card for the
        member, ``"no_control"`` when the card's Withdraw control could not be
        identified or clicked, ``"no_dialog"`` when the click opened no dialog,
        and the confirm step's ``"no_button"`` or ``"stayed_open"``. Nothing is
        withdrawn before the dialog's primary button.
        """
        await self._navigator._navigate_to_page(invitation_manager_url("sent"))
        tag: dict[str, Any] = {}
        for _ in range(_SENT_MANAGER_MAX_STEPS):
            tag = await self._tag_sent_card_withdraw(username)
            if tag.get("tagged") or tag.get("found"):
                break
            before = await self._session.run_on_linkedin(
                _LOAD_MORE_JS, {"labels": list(_LOAD_MORE_LABELS)}
            )
            if before is None:
                break
            await self._session.delay(_LOAD_MORE_PAUSE)
            after = await self._session.run_on_linkedin(_MAIN_TEXT_LENGTH_JS)
            if isinstance(after, int) and after <= before:
                await self._session.delay(_LOAD_MORE_PAUSE)
                after = await self._session.run_on_linkedin(_MAIN_TEXT_LENGTH_JS)
            if not isinstance(after, int) or after <= before:
                tag = await self._tag_sent_card_withdraw(username)
                break
        if not tag.get("found"):
            return "not_listed"
        if not tag.get("tagged"):
            logger.warning(
                "Sent card Withdraw not identified for %s: %s", username, tag
            )
            return "no_control"
        await self._mark_open_dialogs()
        try:
            async with linkedin_element(
                self._session.page.locator(f"[{_SENT_CARD_WITHDRAW_ATTR}]").first,
                timeout=5000,
            ) as control:
                await control.click(timeout=5000)
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.warning("Sent card Withdraw click failed", exc_info=True)
            return "no_control"
        if not await self._withdraw_dialog_is_open():
            return "no_dialog"
        return await self._confirm_withdraw_dialog()

    async def _settled_state(self, username: str, state: str) -> tuple[str, str]:
        """Re-read the profile's state, with one settle retry while pending.

        An immediate re-read can still render the old top card.
        """
        verified_text = ""
        verified_state = state
        for attempt in range(2):
            if attempt:
                await asyncio.sleep(3.0)
            verified = await self._read_main_profile(username)
            verified_text = verified.get("sections", {}).get("main_profile", "")
            verified_signals = await self._read_action_signals(username)
            verified_state = connection.detect_connection_state(verified_signals)
            if verified_state != "pending":
                break
        return verified_state, verified_text

    async def _read_action_signals(self, username: str) -> ActionSignals:
        """Read locale-independent structural signals for a profile's
        relationship state.

        Detection uses URL patterns and ARIA attribute presence only — never
        text values — per the AGENTS.md LinkedIn Page Rules. The vanityName invite
        anchor is searched document-wide because LinkedIn renders the More
        menu's contents in a portal-mounted ``[role='menu']`` outside ``<main>``;
        the URL is uniquely scoped to the target user, so document-wide
        search introduces no false positives. The compose anchor used for
        action-root discovery is scoped to ``<main>`` to avoid the
        portal-rendered "Send profile in a message" anchor that appears
        inside the More menu after click.
        """
        data = await self._session.run_on_linkedin(ACTION_SIGNALS_JS, username)
        if not isinstance(data, dict):
            return ActionSignals(
                has_invite_anchor=False,
                has_compose_anchor_in_action_root=False,
                has_edit_intro_anchor=False,
                has_labeled_action_button=False,
                has_labeled_action_anchor=False,
                has_incoming_action_row=False,
            )
        return ActionSignals(
            has_invite_anchor=bool(data.get("hasInvite")),
            has_compose_anchor_in_action_root=bool(data.get("hasComposeInActionRoot")),
            has_edit_intro_anchor=bool(data.get("hasEditIntro")),
            has_labeled_action_button=bool(data.get("hasLabeledActionButton")),
            has_labeled_action_anchor=bool(data.get("hasLabeledActionAnchor")),
            has_incoming_action_row=bool(data.get("hasIncomingActionRow")),
        )

    async def _submit_invite_dialog(
        self, note: str | None
    ) -> tuple[bool, bool, str | None]:
        """Submit the invite dialog opened by the custom-invite deeplink.

        Returns ``(submitted, note_sent, note_limit_message)``.

        ``note_sent`` reports *delivery*, not textarea fill — it stays
        False on any failure path, including the Premium upsell that
        LinkedIn shows when the free personalized-note quota is exhausted.
        ``note_limit_message`` is the raw LinkedIn Premium dialog text when
        the upsell was detected; in that case ``submitted`` is False, the
        dialog is dismissed, and callers should surface that text directly.

        All interaction uses structural selectors and positional indexing
        — no localized text matching. Owns dialog cleanup: the dialog is
        dismissed on every failure path, callers must not dismiss again.
        """
        if not await self._dialog_is_open(timeout=5000):
            return False, False, None

        note_filled = False
        if note:
            textarea_count = await self._session.page.locator(
                _DIALOG_TEXTAREA_SELECTOR
            ).count()
            if textarea_count == 0:
                # Reveal the note textarea via the secondary action.
                # Two layouts are now in the wild and both place "Add a
                # note" at index ``btn_count - 2``:
                #   * Legacy invite dialog (3 buttons): dismiss, secondary
                #     "Add a note", primary "Send" -> nth(1) is secondary.
                #   * "Add a note to your invitation?" gating dialog (2
                #     buttons, rolled out 2026-05): "Add a note",
                #     "Send without a note" -> nth(0) is the only path
                #     that mounts the textarea. See issue #455.
                # If LinkedIn ever serves a 2-button dismiss/primary
                # no-note layout, the click below misroutes to dismiss;
                # the textarea-presence recheck via _fill_dialog_textarea
                # then fails and the caller returns connect_unavailable
                # without sending — the same outcome as today.
                buttons = self._session.page.locator(
                    f"{_DIALOG_SELECTOR} button, {_DIALOG_SELECTOR} [role='button']"
                )
                btn_count = await buttons.count()
                if btn_count >= 2:
                    async with linkedin_element(buttons.nth(btn_count - 2)) as add_note:
                        await add_note.click()
                    textarea_appeared = True
                    try:
                        await self._session.page.wait_for_selector(
                            _DIALOG_TEXTAREA_SELECTOR,
                            state="visible",
                            timeout=3000,
                        )
                    except PlaywrightTimeoutError:
                        logger.debug("Note textarea did not appear")
                        textarea_appeared = False
                    # ponytail: LinkedIn now renders a persistent Premium
                    # nudge banner on this step even when quota is NOT
                    # exhausted (observed: "3 personalized invitations
                    # remaining this month" alongside a live, fillable
                    # textarea). Bailing on banner presence alone false-
                    # positives on every note send. Only treat it as a
                    # real block when the textarea never mounted at all —
                    # the one case where LinkedIn actually replaces the
                    # note UI with the upsell instead of showing both.
                    if not textarea_appeared:
                        note_limit_message = await self._get_premium_upsell_message()
                        if note_limit_message is not None:
                            logger.info(
                                "Premium upsell blocked opening invite note editor"
                            )
                            await self._dismiss_dialog()
                            return False, False, note_limit_message

            note_filled = await self._fill_dialog_textarea(note)
            if not note_filled:
                # Same gate as the reveal step: the Premium nudge banner sits
                # beside a live textarea, so a failed fill is a quota block
                # only once no visible textarea is left. A count that fails
                # proves no absence, so it claims no block either: a false
                # block invites the caller to resend without the note.
                try:
                    textarea_visible = (
                        await self._session.page.locator(
                            f"{_DIALOG_TEXTAREA_SELECTOR} >> visible=true"
                        ).count()
                        > 0
                    )
                except Exception:
                    textarea_visible = True
                if textarea_visible:
                    logger.info(
                        "Invite note fill failed without evidence of a quota block"
                    )
                    await self._dismiss_dialog()
                    return False, False, None
                note_limit_message = await self._get_premium_upsell_message()
                if note_limit_message is not None:
                    logger.info("Premium upsell blocked filling invite note")
                    await self._dismiss_dialog()
                    return False, False, note_limit_message
                await self._dismiss_dialog()
                return False, False, None

        sent = await self._click_dialog_primary_button()
        if not sent:
            # Fallback: focus the primary button positionally so a subsequent
            # Enter targets it instead of a focused textarea (where Enter
            # would just insert a newline).
            buttons = self._session.page.locator(
                f"{_DIALOG_SELECTOR} button, {_DIALOG_SELECTOR} [role='button']"
            )
            btn_count = await buttons.count()
            if btn_count > 0:
                try:
                    # Through the handle, so Enter lands on this button in
                    # this document rather than on whatever holds focus.
                    async with linkedin_element(buttons.nth(btn_count - 1)) as button:
                        await button.press("Enter")
                    sent = not await self._dialog_is_open(timeout=2000)
                except OffLinkedInLandingError:
                    raise
                except Exception:
                    logger.debug("Keyboard submit fallback failed", exc_info=True)
            if not sent:
                # The Send click can also fail because LinkedIn swapped the
                # invite dialog for the Premium upsell at submit time — the
                # original primary button is then detached or pointer-event
                # covered, so the click raises or times out. Check for the
                # upsell here so we surface the raw note-limit message
                # instead of dismissing silently and returning
                # connect_unavailable.
                if note:
                    note_limit_message = await self._get_premium_upsell_message()
                    if note_limit_message is not None:
                        logger.info(
                            "Premium upsell modal intercepted invite submit click"
                        )
                        await self._dismiss_dialog()
                        return False, False, note_limit_message
                await self._dismiss_dialog()
                return False, False, None

        dialog_closed = True
        try:
            await self._session.page.wait_for_selector(
                _DIALOG_SELECTOR, state="hidden", timeout=5000
            )
        except PlaywrightTimeoutError:
            logger.debug("Invite dialog did not close after submit")
            dialog_closed = False

        # LinkedIn may swap the invite dialog for a Premium upsell when the
        # free note quota is exhausted, instead of closing it after Send —
        # the textarea was filled but the invite was not delivered, so
        # surface LinkedIn's raw dialog text. Gated on the dialog still
        # being open: the same benign nudge banner that can sit alongside a
        # live, fillable textarea (see the reveal-step fix above) can also
        # still be in the DOM for a moment right after a successful Send,
        # before it unmounts with the closing dialog. Checking unconditionally
        # here would report a genuinely delivered invite as blocked. A dialog
        # that failed to close is real evidence something went wrong; one
        # that closed on schedule is not, banner or no banner.
        if note and not dialog_closed:
            note_limit_message = await self._get_premium_upsell_message()
            if note_limit_message is not None:
                logger.info("Premium upsell modal intercepted invite submit")
                await self._dismiss_dialog()
                return False, False, note_limit_message

        return True, note_filled, None

    async def _probe_invite_note_limit(self) -> str | None:
        """Open the note editor only to read a Premium note-quota message.

        This is used when the profile did not expose the normal invite anchor.
        Navigating to the custom-invite deeplink and opening the note editor is
        non-destructive, but submitting would weaken the write gate for
        follow-only/unavailable profiles. Therefore this helper never clicks
        the primary Send button: it returns the raw LinkedIn Premium dialog
        text if LinkedIn shows it while opening the note editor, then
        dismisses the dialog.
        """
        if not await self._dialog_is_open(timeout=5000):
            return None
        note_limit_message = await self._get_premium_upsell_message(timeout=500)
        if note_limit_message is not None:
            await self._dismiss_dialog()
            return note_limit_message

        try:
            textarea_count = await self._session.page.locator(
                _DIALOG_TEXTAREA_SELECTOR
            ).count()
        except Exception:
            textarea_count = 0
        if textarea_count > 0:
            await self._dismiss_dialog()
            return None

        buttons = self._session.page.locator(
            f"{_DIALOG_SELECTOR} button, {_DIALOG_SELECTOR} [role='button']"
        )
        try:
            btn_count = await buttons.count()
        except Exception:
            btn_count = 0
        if btn_count >= 3:
            try:
                async with linkedin_element(buttons.nth(btn_count - 2)) as add_note:
                    await add_note.click()
            except OffLinkedInLandingError:
                raise
            except Exception:
                logger.debug("Could not open invite note editor", exc_info=True)
            try:
                await self._session.page.wait_for_selector(
                    _DIALOG_TEXTAREA_SELECTOR,
                    state="visible",
                    timeout=3000,
                )
            except PlaywrightTimeoutError:
                logger.debug("Note textarea did not appear during quota probe")

        note_limit_message = await self._get_premium_upsell_message()
        await self._dismiss_dialog()
        return note_limit_message

    async def connect_with_person(
        self,
        username: str,
        *,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Send a LinkedIn connection request or accept an incoming one.

        Detection is locale-independent: classification uses URL patterns
        (vanityName invite anchor, edit-intro anchor) and ARIA-attribute
        presence on top-card buttons (`aria-label` for primary actions,
        `aria-expanded` for the More-menu opener). The deeplink-submit
        path is gated strictly on `has_invite_anchor=True` *after* the
        optional More-menu retry, so Pending and follow-only profiles
        cannot trigger a write. If a note was requested but no invite
        anchor is visible, the custom-invite deeplink may still be opened
        only as a non-submitting note-quota probe. Sending itself uses the
        ``/preload/custom-invite/?vanityName=`` deeplink, which works
        whether the user-visible Connect button is in the action bar
        or buried under the More menu.
        """
        username = normalize_person_identifier(username)
        url = person_profile_url(username, "/")

        profile = await self._read_main_profile(username)
        page_text = profile.get("sections", {}).get("main_profile", "")
        if not page_text:
            return _connection_result(
                url, "unavailable", "Could not read profile page."
            )

        signals = await self._read_action_signals(username)
        state = connection.detect_connection_state(signals)
        logger.info(
            "Connection signals for %s: state=%s signals=%s", username, state, signals
        )

        if state == "self_profile":
            return _connection_result(
                url,
                "connect_unavailable",
                "Cannot send a connection request to your own profile.",
                profile=page_text,
            )
        if state == "already_connected":
            return _connection_result(
                url,
                "already_connected",
                "You are already connected with this profile.",
                profile=page_text,
            )
        if state == "pending":
            return _connection_result(
                url,
                "pending",
                "A connection request is already pending for this profile.",
                profile=page_text,
            )

        if state == "incoming_request":
            # Accept clicks the first labeled button in the fingerprinted
            # row. There is deliberately no locale-text fallback: clicking
            # a button matched by exact text anywhere in the page risks
            # hitting the wrong control (or the Ignore button in another
            # locale), and accepting/ignoring is irreversible. When the
            # fingerprint does not match we report send_failed rather than
            # guess.
            clicked = await self._click_incoming_accept()
            if not clicked:
                return _connection_result(
                    url,
                    "send_failed",
                    "Could not find or click the Accept button.",
                    profile=page_text,
                )
            # LinkedIn propagates the accepted state asynchronously; an
            # immediate re-read can still render the old top card and
            # would report send_failed for a successful accept (observed
            # live 2026-06-11). Verify with one settle retry.
            verified_text = ""
            verified_state = None
            for attempt in range(2):
                if attempt:
                    await asyncio.sleep(3.0)
                verified = await self._read_main_profile(username)
                verified_text = verified.get("sections", {}).get("main_profile", "")
                verified_signals = await self._read_action_signals(username)
                verified_state = connection.detect_connection_state(verified_signals)
                if verified_state == "already_connected":
                    break
            if verified_state != "already_connected":
                return _connection_result(
                    url,
                    "send_failed",
                    "Accepted, but the profile did not transition to 1st-degree.",
                    profile=verified_text or page_text,
                )
            return _connection_result(
                url,
                "accepted",
                "Connection request accepted.",
                profile=verified_text,
            )

        # Follow-only profiles may have Connect hidden under the More menu
        # (high-follower / creator-mode profiles). Try opening it and
        # re-reading signals; if the vanityName invite anchor surfaces in
        # the menu, we can proceed with the deeplink. (The
        # has_invite_anchor=False guard is implicit: detect_connection_state
        # only returns "follow_only" after the has_invite_anchor branch
        # has already failed, so reaching this branch already implies it.)
        if state == "follow_only":
            opened = await self._open_more_menu()
            if opened:
                signals = await self._read_action_signals(username)
                # Close the menu before any subsequent navigation so it
                # doesn't intercept the upcoming page transition.
                try:
                    await self._press_escape()
                except OffLinkedInLandingError:
                    raise
                except Exception:
                    logger.debug("Escape after More-menu reread failed", exc_info=True)
                logger.info("Post-More signals for %s: signals=%s", username, signals)

        invite_url = (
            "https://www.linkedin.com/preload/custom-invite/"
            f"?vanityName={quote_plus(username)}"
        )

        # Write-gate: submit only when LinkedIn exposed the vanityName invite
        # anchor. When a note is requested without that anchor, open the
        # deeplink only as a non-submitting probe so we can report the Premium
        # note-quota block without accidentally sending from a follow-only or
        # otherwise unavailable profile.
        if not signals.has_invite_anchor:
            if note:
                logger.info(
                    "No visible invite anchor for %s; probing custom-invite deeplink "
                    "because a personalized note was requested",
                    username,
                )
                await self._navigator._navigate_to_page(invite_url)
                note_limit_message = await self._probe_invite_note_limit()
                if note_limit_message is not None:
                    return _connection_result(
                        url,
                        "custom_note_limit_reached",
                        note_limit_message,
                        note_sent=False,
                        profile=page_text,
                    )
            return _connection_result(
                url,
                "connect_unavailable",
                "LinkedIn did not expose a usable Connect action for this profile.",
                profile=page_text,
            )

        await self._navigator._navigate_to_page(invite_url)

        submitted, note_sent, note_limit_message = await self._submit_invite_dialog(
            note
        )
        if note_limit_message is not None:
            return _connection_result(
                url,
                "custom_note_limit_reached",
                note_limit_message,
                note_sent=False,
                profile=page_text,
            )
        if not submitted:
            return _connection_result(
                url,
                "connect_unavailable",
                "LinkedIn did not open a usable invite dialog for this profile.",
                profile=page_text,
            )

        verified = await self._read_main_profile(username)
        verified_signals = await self._read_action_signals(username)
        if verified_signals.has_invite_anchor:
            # The same settle retry as the accept path: an immediate re-read
            # can still render Connect for an invitation LinkedIn already
            # recorded (observed live 2026-09-26: send_failed, then Pending).
            # Only a pending or already accepted invitation is evidence it
            # landed.
            await asyncio.sleep(3.0)
            retry = await self._read_main_profile(username)
            retry_signals = await self._read_action_signals(username)
            if connection.detect_connection_state(retry_signals) in (
                "pending",
                "already_connected",
            ):
                verified, verified_signals = retry, retry_signals
        verified_text = verified.get("sections", {}).get("main_profile", "")
        verified_state = connection.detect_connection_state(verified_signals)

        if verified_signals.has_invite_anchor:
            return _connection_result(
                url,
                "send_failed",
                "Submitted the invite dialog but the profile still exposes Connect.",
                note_sent=note_sent,
                profile=verified_text or page_text,
            )

        return _connection_result(
            url,
            "connected",
            f"Connection request sent. State after send: {verified_state}.",
            note_sent=note_sent,
            profile=verified_text or page_text,
        )

    async def withdraw_invitation(
        self,
        username: str,
        *,
        confirm_withdraw: bool = False,
    ) -> dict[str, Any]:
        """Withdraw the pending invitation sent to one member.

        Reads the profile and classifies it with the same structural signals
        as ``connect_with_person``. Only a ``pending`` profile goes further,
        and only with ``confirm_withdraw``: the dialogs already open are
        marked, the Pending control is clicked, the one newly opened dialog's
        primary button (its last visible one, as in every LinkedIn dialog) is
        clicked, the dialog must close, and the profile is re-read with one
        settle retry. Success is the profile no longer reading as pending.
        Every failure before the dialog's primary button withdraws nothing.
        """
        username = normalize_person_identifier(username)
        url = person_profile_url(username, "/")

        profile = await self._read_main_profile(username)
        page_text = profile.get("sections", {}).get("main_profile", "")
        if not page_text:
            return _withdraw_result(url, "unavailable", "Could not read profile page.")

        signals = await self._read_action_signals(username)
        state = connection.detect_connection_state(signals)
        logger.info(
            "Withdraw signals for %s: state=%s signals=%s", username, state, signals
        )

        if state != "pending":
            return _withdraw_result(
                url,
                "not_pending",
                f"No invitation is pending for this profile (state: {state}).",
                profile=page_text,
            )
        if not confirm_withdraw:
            return _withdraw_result(
                url,
                "pending",
                "An invitation is pending. Call again with confirm_withdraw=True "
                "to withdraw it.",
                profile=page_text,
            )

        await self._mark_open_dialogs()
        profile_route = "clicked"
        if not await self._click_pending_withdraw():
            profile_route = "no_pending_control"
        elif not await self._withdraw_dialog_is_open():
            profile_route = "no_dialog"
        else:
            confirmed = await self._confirm_withdraw_dialog()
            if confirmed != "confirmed":
                await self._dismiss_dialog()
                message = (
                    "Could not confirm the withdraw dialog. Nothing was withdrawn."
                    if confirmed == "no_button"
                    else "Clicked the withdraw dialog's confirm button, but the "
                    "dialog stayed open. Nothing was withdrawn."
                )
                return _withdraw_result(
                    url, "withdraw_failed", message, profile=page_text
                )

        verified_state, verified_text = state, ""
        if profile_route == "clicked":
            verified_state, verified_text = await self._settled_state(username, state)
            if verified_state != "pending":
                return _withdraw_result(
                    url,
                    "withdrawn",
                    f"Invitation withdrawn. State after withdraw: {verified_state}.",
                    withdrawn=True,
                    profile=verified_text or page_text,
                )

        # The profile route did not take (see TAG_SENT_CARD_WITHDRAW_JS): use
        # the member's card in the sent invitation manager.
        logger.info(
            "Profile withdraw for %s ended %s; trying the sent manager",
            username,
            profile_route if profile_route != "clicked" else "still pending",
        )
        manager_route = await self._withdraw_from_sent_manager(username)
        if manager_route != "confirmed":
            await self._dismiss_dialog()
            reasons = {
                "no_pending_control": "Could not find or click the Pending control",
                "no_dialog": "LinkedIn did not open the withdraw dialog",
                "clicked": "Confirmed the withdraw dialog, but the profile still "
                "shows the invitation as pending",
            }
            return _withdraw_result(
                url,
                "withdraw_failed",
                f"{reasons[profile_route]}, and the sent invitation manager "
                f"fallback ended {manager_route}.",
                profile=verified_text or page_text,
            )
        verified_state, verified_text = await self._settled_state(username, state)
        if verified_state == "pending":
            return _withdraw_result(
                url,
                "withdraw_failed",
                "Confirmed the withdraw dialog on the profile and in the sent "
                "invitation manager, but the profile still shows the invitation "
                "as pending.",
                profile=verified_text or page_text,
            )
        return _withdraw_result(
            url,
            "withdrawn",
            "Invitation withdrawn through the sent invitation manager. State "
            f"after withdraw: {verified_state}.",
            withdrawn=True,
            profile=verified_text or page_text,
        )
