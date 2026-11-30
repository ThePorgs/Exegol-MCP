"""The Exegol license session on the registry-pull path.

Root cause. Exegol's SessionHandler is a process-wide singleton, and exegol-mcp builds it once, at startup. Its
refresh token is single-use and rotates: once any other Exegol process (the exegol wrapper, another exegol-mcp server;
an IDE runs several) refreshes the session, the token this process loaded is stale. Every pull that then needs a
refresh fails with "You cannot access the official registry without access to Exegol license servers." A retry
only worked after the wrapper had refreshed, because a failed refresh resets the in-memory token.

A second trap sits in the SDK's fast-load, which builds the singleton: it demotes a license to Community when the stored
session expired seven days ago or more, although the license itself is still valid and renewable.

The rule. Before a licensed image pull, exegol-mcp rebuilds the singleton from the current datastore and runs the SDK's
own reload_session() (no force flag) on it, exactly as a new `exegol` process does at startup. That picks up the
session another process stored, refreshes an expired one with the datastore's token, and undoes the fast-load
demotion. The SDK's own get_registry_auth then runs, serialized, on that instance.

Recorded decision. Until now exegol-mcp never called reload_session (adapter/profiles.py, Open Question 3), to keep
network access and interactive license prompts off the startup and create paths. This module lifts that rule on the
licensed-pull path only: a pull needs the network anyway, and the headless patch refuses every SDK prompt (it raises,
it never waits). The profiles gate and server_info still never reload.

Refusals. The SDK reports a refusal as a critical (a RuntimeError once headless) or as a refused prompt
(HeadlessPromptError). The SDK's own text only selects which fixed message in adapter/port.py applies, and drift tests
pin each text to the SDK source (T-01-35); the text is never copied into an error. A renewal whose outcome is not a
usable session is refused before the SDK's tier gate runs, so a failed renewal is never mislabelled "license required".

This module never reads, logs or returns the refresh token or the session JWT.
"""

import logging
import threading
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypeVar

import anyio
from exegol.utils.MetaSingleton import MetaSingleton
from exegol.utils.SessionHandler import SessionHandler

from exegol_mcp.adapter.errors import HeadlessPromptError, PatchPointError, PullRefusedError
from exegol_mcp.adapter.offload import run_blocking
from exegol_mcp.adapter.port import (
    LICENSE_ACKNOWLEDGE_MESSAGE,
    LICENSE_GRACE_ENDED,
    LICENSE_GRACE_REMAINING,
    LICENSE_OFFLINE_LICENSE_MESSAGE,
    LICENSE_REFRESH_LOCKED_MESSAGE,
    LICENSE_REQUIRED_MESSAGE,
    LICENSE_SESSION_NOT_RENEWED_MESSAGE,
    REGISTRY_UNREACHABLE_MESSAGE,
    LicenseStatus,
)
from exegol_mcp.adapter.selfcheck import _broken

T = TypeVar("T")

_log = logging.getLogger(__name__)

# The SDK's own get_registry_auth, kept at import: each instance exegol-mcp installs shadows it with an instance
# attribute, and the shadow delegates here. Read with getattr so a renamed SDK method is named by the self-check
# (WR-12, D-15) instead of failing at import.
_SDK_GET_REGISTRY_AUTH: Callable[..., Awaitable[dict[str, Any]]] | None
_SDK_GET_REGISTRY_AUTH = getattr(SessionHandler, "get_registry_auth", None)

# Held by the worker thread around every fresh SessionHandler construction and its install. MetaSingleton is not
# thread-safe (its spawning guard is a plain set, and the KeyHandler and LocalDatastore singletons the constructor
# builds are created the same way), and run_blocking abandons a thread on cancellation, so a later caller could
# otherwise start a second construction while the first is still running.
_construct_lock = threading.Lock()

# Serializes every pre-pull renewal and every registry auth step, in this process. The SDK starts its session refresh in
# a TaskManager thread keyed by one name, and TaskManager.add_task checks the wrong dict for it: two concurrent
# reload_session calls start two refresh threads, and the second wait_for pops a missing key, which reload_session
# turns into a Community demotion. anyio's lock binds to an event loop lazily, like real.py's _sdk_cache_lock.
_license_lock = anyio.Lock()


def _install_fresh_session_handler() -> Any:
    """Build a SessionHandler from the current datastore and install it as the singleton. Blocking: worker thread only.

    The construction is the one MetaSingleton.__call__ makes through super(), without its cache and spawning guard.
    SessionHandler.__init__ only fast-loads from the local datastore: no network and no reload. The singleton is
    replaced only after a successful construction, so a raising constructor leaves the previous one installed.
    """
    with _construct_lock:
        fresh = type.__call__(SessionHandler)
        # An instance attribute wins over the class method the SDK reaches through SessionHandler().
        fresh.get_registry_auth = _serialized_registry_auth
        MetaSingleton.mock(SessionHandler, fresh)
        return fresh


async def _rebuild() -> Any:
    """Rebuild and install the singleton from the datastore, off the loop; the caller holds _license_lock.

    Best-effort: a pull that worked before must never fail because the datastore could not be read, so a failing
    rebuild keeps the previously loaded singleton.
    """
    try:
        # run_blocking abandons its thread on cancellation: shield it, so the lock is not released mid-construction.
        with anyio.CancelScope(shield=True):
            return await run_blocking(_install_fresh_session_handler)
    except Exception as error:  # noqa: BLE001  # best-effort: the loaded session is the fallback
        # Only the exception type: its text could name a path and nothing in it helps the operator more.
        _log.warning(
            "Could not rebuild the Exegol license session from the datastore (%s); using the loaded session",
            type(error).__name__,
        )
        return SessionHandler()


# The SDK's own critical texts (RuntimeError once headless) and the message each selects. Ordered: the first match wins.
# The pairs are pinned to Exegol's source by drift tests; they only choose a fixed message, and the SDK text is never
# copied (T-01-35).
_SDK_REFUSALS: tuple[tuple[str, str], ...] = (
    ("Another exegol instance is refreshing the session", LICENSE_REFRESH_LOCKED_MESSAGE),
    ("without access to Exegol license servers", LICENSE_SESSION_NOT_RENEWED_MESSAGE),
    ("Exegol offline has been activated", LICENSE_OFFLINE_LICENSE_MESSAGE),
    ("Pro/Enterprise license required", LICENSE_REQUIRED_MESSAGE),
    ("You need to activate Exegol with a license", LICENSE_REQUIRED_MESSAGE),
    ("Your license does not allow you to download this image", LICENSE_REQUIRED_MESSAGE),
    ("not possible to download a docker image in offline mode", REGISTRY_UNREACHABLE_MESSAGE),
    ("You can't access the registry without Internet access", REGISTRY_UNREACHABLE_MESSAGE),
)

# The license prompts the SDK's reload_session asks for, as the refused-prompt text names them. Any other refused prompt
# (a revocation, an expired license) is LICENSE_ACKNOWLEDGE_MESSAGE. Pinned like _SDK_REFUSALS.
_SDK_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Offline usage period exceeded", LICENSE_SESSION_NOT_RENEWED_MESSAGE),
    ("features will be deactivated in", LICENSE_SESSION_NOT_RENEWED_MESSAGE),
)

# The offline grace period of the SDK, in days (reload_session: "7 - expiration_delta.days", pinned by a drift test).
_GRACE_DAYS = 7


def _grace_days_left(session: Any) -> int | None:
    """The days a license keeps working offline, from the local session; 0 once the grace has ended, else None.

    None when the session has not expired, the license itself has, or the dates cannot be read. This mirrors the
    arithmetic of reload_session. The dates are instance attributes, which assert_patch_points cannot see (it resolves
    names on classes), so they are not D-15 points: the read is tolerant and a drift test pins the names in
    SessionHandler.__init__.
    """
    session_expires = getattr(session, "_SessionHandler__session_expiration_date", None)
    license_expires = getattr(session, "_SessionHandler__expiration_date", None)
    if not isinstance(session_expires, datetime) or not isinstance(license_expires, datetime):
        return None
    now = datetime.now()
    if session_expires >= now or license_expires <= now:
        return None
    return max(0, _GRACE_DAYS - (now - session_expires).days)


def _grace_text(days: int | None) -> str:
    if days is None:
        return ""
    return LICENSE_GRACE_ENDED if days == 0 else LICENSE_GRACE_REMAINING.format(days=days)


def _message(template: str, days: int | None) -> str:
    """A fixed refusal text; only the not-renewed one carries the grace detail."""
    return template.format(grace=_grace_text(days))


def _refusal(text: str, session: Any | None, prompts: bool) -> str | None:
    """The fixed message the SDK text selects, or None when it names no refusal exegol-mcp knows."""
    for sdk_text, template in _SDK_PROMPTS if prompts else _SDK_REFUSALS:
        if sdk_text in text:
            return _message(template, _grace_days_left(session))
    return LICENSE_ACKNOWLEDGE_MESSAGE if prompts else None


@contextmanager
def _license_errors(session: Any | None, *, prompts: bool) -> Iterator[None]:
    """Map the SDK's license refusals in the enclosed block to PullRefusedError with a fixed message.

    prompts is True where the block is the license step itself (the reload, the auth step): every prompt reachable
    there is a license prompt, and it was refused (never shown). Order matters: HeadlessPromptError and PatchPointError
    are RuntimeError subclasses. An unrecognized failure propagates unchanged.
    """
    try:
        yield
    except (PullRefusedError, PatchPointError):
        raise
    except HeadlessPromptError as error:
        if not prompts:
            raise
        raise PullRefusedError(_refusal(str(error), session, prompts=True) or LICENSE_ACKNOWLEDGE_MESSAGE) from error
    except RuntimeError as error:
        mapped = _refusal(str(error), session, prompts=False)
        if mapped is None:
            raise
        raise PullRefusedError(mapped) from error


async def _reload(session: Any) -> bool:
    """Run the SDK's own reload_session() on the instance, with no force flag, on the loop; True when it reloaded.

    Not shielded: the network part is bounded by the SDK client timeouts, and its refresh thread finishes on its own.
    The result is kept: the renewal's outcome is observed, never inferred from the tier gate.
    """
    with _license_errors(session, prompts=True):
        return bool(await session.reload_session())


@dataclass(frozen=True)
class _Claim:
    """What the stored session claims, read locally. Never carries the token or the session JWT."""

    tier: str | None
    license_valid: bool
    session_valid: bool | None
    offline_days_left: int | None
    lock_held: bool


def _stored_claim() -> _Claim:
    """Read what the stored session claims, with no network call and no reload. Blocking: call it through run_blocking.

    A fresh, UNINSTALLED instance is built and its stored session re-parsed through the SDK's own __session_parsing():
    that restores the tier the session claims, without the fast-load's 7-day demotion. The installed singleton is never
    re-parsed (that would undo the SDK's demotion on the live object). The re-parse raises when there is no online
    session; the fast-loaded values then stay.
    """
    with _construct_lock:
        fresh: Any = type.__call__(SessionHandler)
        # No usable online session (none stored, a bad signature): the fast-loaded values stand.
        with suppress(Exception):
            fresh._SessionHandler__session_parsing()
        tier = fresh.get_license_type().name
        license_expires = getattr(fresh, "_SessionHandler__expiration_date", None)
        return _Claim(
            tier=tier,
            license_valid=isinstance(license_expires, datetime) and license_expires > datetime.now(),
            session_valid=None if tier == "Community" else bool(fresh._SessionHandler__is_online_session_valid()),
            offline_days_left=_grace_days_left(fresh),
            lock_held=SessionHandler._SessionHandler__SESSION_LOCK.exists(),  # type: ignore[attr-defined]
        )


def read_license_status() -> LicenseStatus:
    """What the stored Exegol license session states, for server_info. Blocking: call it through run_blocking().

    It reuses _stored_claim, so the renewal's outcome check and server_info read the license the same way: a fresh,
    uninstalled SessionHandler re-parses the stored session, so the tier carries no fast-load demotion and the
    singleton the next pull uses is untouched. Construction may write what every exegol start writes (the machine id,
    the default certificate) and nothing else: no network, no reload, no refresh. Nothing returned is secret.

    Any exception propagates; the caller falls back to an unknown status.
    """
    claim = _stored_claim()
    return LicenseStatus(
        tier=claim.tier, session_valid=claim.session_valid, offline_days_left=claim.offline_days_left
    )


async def _check_renewal(session: Any, renewed: bool) -> None:
    """Refuse the pull as not renewed (or lock-held) when a real license's session did not come back usable.

    It runs inside the license lock right after the reload, before the pull and so before the SDK's tier gate. Only a
    stored claim that really is Community, or no license enrolled, may reach the gate and its "license required".
    """
    try:
        claim = await run_blocking(_stored_claim)
    except Exception as error:  # noqa: BLE001  # best-effort: without the claim the SDK's own gate decides
        _log.warning("Could not read the stored Exegol license session (%s)", type(error).__name__)
        return
    if claim.tier in (None, "Community") or not claim.license_valid:
        return
    if renewed and session.get_license_type().name != "Community":
        return
    # Same order as the SDK's get_registry_auth: a held refresh lock first.
    if claim.lock_held:
        raise PullRefusedError(LICENSE_REFRESH_LOCKED_MESSAGE)
    raise PullRefusedError(_message(LICENSE_SESSION_NOT_RENEWED_MESSAGE, claim.offline_days_left))


async def renew_session_handler() -> None:
    """Rebuild the SessionHandler singleton from the datastore and renew its session, before a licensed pull.

    Raises:
        PullRefusedError: A refused license prompt, or a session that did not come back usable.
    """
    async with _license_lock:
        session = await _rebuild()
        renewed = await _reload(session)
        await _check_renewal(session, renewed)


async def _serialized_registry_auth(registry: str, tag: str) -> dict[str, Any]:
    """The instance shadow of SessionHandler.get_registry_auth: the SDK's own, one at a time, refusals mapped.

    It neither rebuilds nor reloads: the renewal that ran just before the pull installed this instance.
    """
    original = _SDK_GET_REGISTRY_AUTH
    if original is None:
        raise _broken("exegol.utils.SessionHandler.SessionHandler.get_registry_auth", "is missing")
    async with _license_lock:
        session = SessionHandler()
        with _license_errors(session, prompts=True):
            return await original(session, registry, tag)


async def licensed_pull(image: Any, pull: Callable[[], Awaitable[T]]) -> T:
    """Run one SDK pull call (downloadImage, downloadVersionTag) after renewing the license session for it.

    A free image (getDisplayLicense() == "Community") needs no license, so it does no license work at all and a
    license server that cannot be reached never blocks it. A refusal the pull raises, which exegol-mcp can name, is
    mapped to its fixed message; anything else propagates unchanged.
    """
    if image.getDisplayLicense() != "Community":
        # Before the pull, so pullAuthNeeded's tier gate (canBePulled) reads the renewed tier.
        await renew_session_handler()
    with _license_errors(None, prompts=False):
        return await pull()
