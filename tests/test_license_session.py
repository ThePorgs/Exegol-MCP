"""Licensed registry pulls against the REAL exegol SessionHandler, over faked collaborators and no network.

The SDK's SessionHandler (its fast-load, reload_session, refresh thread and get_registry_auth) runs for real. Only what
it talks to is faked, under tmp_path: the LocalDatastore (token and session), the KeyHandler (an ES256 key made per
test), the MUID, the SupabaseUtils license and registry calls, the OptionResolver and ConstantConfig. No test contacts
a license server, touches the real ~/.exegol datastore, license.key or .session.lock, or runs Docker.
"""

import contextlib
import importlib
import inspect
import logging
import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import anyio
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from exegol.exceptions.ExegolExceptions import LicenseRevocation, UnavailableService
from exegol.utils.LocalDatastore import LocalDatastore
from exegol.utils.MetaSingleton import MetaSingleton
from exegol.utils.SessionHandler import SessionHandler
from mcp import Client

from exegol_mcp.adapter import license_session, profiles, real, sdk_headless
from exegol_mcp.adapter.errors import HeadlessPromptError, PatchPointError, PullRefusedError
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
from exegol_mcp.adapter.real import RealExegolAdapter
from exegol_mcp.app import build_server
from tests.test_model_facing_text import PLANNING_ID
from tests.test_real_adapter import _FakeDocker, _image
from tests.test_sdk_selfcheck import sdk_globals  # noqa: F401

_SUBJECT = "urn:exegol:license_srv:test"
_MACHINE_ID = "machine-under-test"
# What the tool boundary puts in front of an error message (FastMCP's tool error text).
_TOOL_ERROR = "Error executing tool download_image: "
_TIER_GATE_REFUSAL = "Your license does not allow you to download this image. Purchase at exegol.com/pricing"


class _World:
    """The faked outside of the SessionHandler for one test: the datastore content and every scripted call."""

    def __init__(self, tmp_path: Any) -> None:
        self.tmp_path = tmp_path
        self.private_key = ec.generate_private_key(ec.SECP256R1())
        self.public_pem = self.private_key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        self.token: str | None = None
        self.session: str | None = None
        self.get_license_threads: list[int] = []
        self.deactivations = 0
        self.rotate_calls: list[str] = []
        self.refresh_calls: list[str | None] = []
        self.registry_sessions: list[str] = []
        self.offline_option = False
        self.secrets: set[str] = set()
        self.on_rotate: Any = self._unscripted("rotate_token")
        self.on_refresh: Any = self._unscripted("refresh_session")
        self.on_registry: Any = self._default_registry

    @staticmethod
    def _unscripted(name: str) -> Any:
        async def refuse(*args: Any) -> str:
            raise AssertionError(f"SupabaseUtils.{name} was called but the test did not script it")

        return refuse

    @staticmethod
    async def _default_registry(session: str) -> str:
        return "registry-token"

    def store(self, token: str | None, session: str | None) -> None:
        self.token, self.session = token, session
        self.secrets |= {value for value in (token, session) if value}

    def session_jwt(
        self,
        *,
        expired_ago: timedelta | None = None,
        license: str = "Professional",
        license_valid_for: timedelta = timedelta(days=365),
        machine_id: str = _MACHINE_ID,
    ) -> str:
        """A session JWT the fake KeyHandler's key signed: valid for 30 minutes, or expired expired_ago ago."""
        now = datetime.now()
        if expired_ago is None:
            issued, expires = now - timedelta(minutes=30), now + timedelta(minutes=30)
        else:
            expires = now - expired_ago
            issued = expires - timedelta(hours=1)
        claims = {
            "aud": "urn:exegol:wrapper",
            "iss": _SUBJECT,
            "machine_id": machine_id,
            "iat": int(issued.timestamp()),
            "exp": int(expires.timestamp()),
            "expiration_date": int((now + license_valid_for).timestamp()),
            "license": license,
            "features": [],
            "license_id": "license-1",
            "license_owner": "owner",
            "username": "user",
            "user_id": "user-1",
        }
        value = jwt.encode(claims, self.private_key, algorithm="ES256")
        self.secrets.add(value)
        return value

    def offline_key(self) -> str:
        """A valid offline license key, written to tmp_path/license.key, with no online session."""
        now = datetime.now()
        claims = {
            "aud": "urn:exegol:offline-wrapper",
            "iss": _SUBJECT,
            "iat": int((now - timedelta(days=1)).timestamp()),
            "nbf": int((now - timedelta(days=1)).timestamp()),
            "exp": int((now + timedelta(days=30)).timestamp()),
            "expiration_date": int((now + timedelta(days=30)).timestamp()),
            "activation_id": "*",
            "license": "Professional",
            "features": [],
            "license_id": "license-1",
            "license_owner": "owner",
            "username": "user",
        }
        value = jwt.encode(claims, self.private_key, algorithm="ES256")
        (self.tmp_path / "license.key").write_text(value)
        self.secrets.add(value)
        return value

    def script_refresh(self, next_token: str, next_session: str) -> None:
        """Make the license servers rotate the token to next_token and hand out next_session."""
        self.secrets |= {next_token, next_session}

        async def rotate(data: dict[str, Any]) -> str:
            return next_token

        async def refresh(form: dict[str, Any]) -> str:
            return next_session

        self.on_rotate, self.on_refresh = rotate, refresh


def _fake_datastore(world: _World) -> type:
    class FakeLocalDatastore:
        Key = LocalDatastore.Key

        def get_license(self) -> tuple[str | None, str | None]:
            world.get_license_threads.append(threading.get_ident())
            return world.session, world.token

        def set(self, key: Any, value: Any) -> None:
            if key == LocalDatastore.Key.TOKEN:
                world.token = value
            elif key == LocalDatastore.Key.SESSION:
                world.session = value
            world.secrets.add(value)

        def get_activation_id(self) -> None:
            return None

        def deactivate_license(self) -> None:
            world.deactivations += 1
            world.token = world.session = None

    return FakeLocalDatastore


def _fake_key_handler(world: _World) -> type:
    class FakeKeyHandler:
        def getKey(self) -> bytes:
            return world.public_pem

        def getSubject(self) -> str:
            return _SUBJECT

        async def refresh_certificate(self, force_refresh: bool = False) -> bool:
            return False

    return FakeKeyHandler


def _fake_supabase(world: _World) -> type:
    class FakeSupabaseUtils:
        @staticmethod
        async def rotate_token(data: dict[str, Any], show_connection_error: bool = True) -> str:
            world.rotate_calls.append(data["token"])
            return await world.on_rotate(data)  # type: ignore[no-any-return]

        @staticmethod
        async def refresh_session(form: dict[str, Any]) -> str:
            world.refresh_calls.append(form.get("token"))
            return await world.on_refresh(form)  # type: ignore[no-any-return]

        @staticmethod
        async def registry_access(form: dict[str, Any], session: str) -> str:
            world.registry_sessions.append(session)
            return await world.on_registry(session)  # type: ignore[no-any-return]

    return FakeSupabaseUtils


@pytest.fixture
def world(sdk_globals: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> _World:  # noqa: F811
    """The headless SDK over the real SessionHandler, whose collaborators are faked under tmp_path."""
    import exegol.model.ExegolContainer as container_module

    monkeypatch.setattr(sdk_headless, "_parameters", sdk_headless._parameters)
    monkeypatch.setattr(container_module, "ContainerLogStream", container_module.ContainerLogStream)
    sdk_headless.patch_exegol_sdk()

    fake = _World(tmp_path)
    module = importlib.import_module("exegol.utils.SessionHandler")
    monkeypatch.setattr(module, "LocalDatastore", _fake_datastore(fake))
    monkeypatch.setattr(module, "KeyHandler", _fake_key_handler(fake))
    monkeypatch.setattr(module, "MUID", SimpleNamespace(get_current_muid=lambda: _MACHINE_ID))
    monkeypatch.setattr(module, "SupabaseUtils", _fake_supabase(fake))
    monkeypatch.setattr(
        module, "ConstantConfig", SimpleNamespace(exegol_config_path=tmp_path, exegol_config_forced=False)
    )
    monkeypatch.setattr(SessionHandler, "_SessionHandler__SESSION_LOCK", tmp_path / ".session.lock")
    monkeypatch.setattr(SessionHandler, "_SessionHandler__OFFLINE_KEY_PATH", tmp_path / "license.key")

    # reload_session imports OptionResolver function-locally. A real one would build UserConfig, which reads the real
    # ~/.exegol, so it is replaced for this test; any other key than OFFLINE_MODE is a loud failure.
    option_module = importlib.import_module("exegol.config.OptionResolver")

    class _Resolver:
        def get(self, key: Any) -> bool:
            if key == option_module.OptionKey.OFFLINE_MODE:
                return fake.offline_option
            raise AssertionError(f"unexpected option read: {key}")

    monkeypatch.setattr(option_module, "OptionResolver", _Resolver)

    MetaSingleton._MetaSingleton__instances.pop(SessionHandler, None)  # type: ignore[attr-defined]
    assert str(SessionHandler._SessionHandler__SESSION_LOCK).startswith(str(tmp_path))  # type: ignore[attr-defined]
    assert str(SessionHandler._SessionHandler__OFFLINE_KEY_PATH).startswith(str(tmp_path))  # type: ignore[attr-defined]
    return fake


class _GatedDocker(_FakeDocker):
    """A DockerUtils fake whose downloadImage mirrors the two SDK steps a licensed pull runs, in order.

    1. ExegolImage.pullAuthNeeded -> canBePulled: when SessionHandler().pro_feature_access() is False, it raises the
       "Your license does not allow you to download this image" critical (a RuntimeError once headless).
    2. DockerUtils.downloadImage -> `await SessionHandler().get_registry_auth(...)`.
    """

    def __init__(self) -> None:
        super().__init__(containers=[], images=[_image("full", installed=False)])
        self.auth_results: list[dict[str, Any]] = []

    async def downloadImage(self, image: Any, install_mode: bool = False) -> bool:
        self.download_calls.append((image.getName(), install_mode))
        session = SessionHandler()
        if not session.pro_feature_access():
            raise RuntimeError(_TIER_GATE_REFUSAL)
        self.auth_results.append(await session.get_registry_auth("registry", image.getName()))
        return True


@pytest.fixture
def gated_docker(monkeypatch: pytest.MonkeyPatch) -> _GatedDocker:
    fake = _GatedDocker()
    monkeypatch.setattr(real, "DockerUtils", lambda: fake)
    return fake


async def _pull_over_the_tool() -> tuple[Any, str]:
    async with Client(build_server(None, RealExegolAdapter())) as client:
        result = await client.call_tool("download_image", {"image_name": "full"})
    return result, " ".join(getattr(block, "text", "") for block in result.content)


# --- the tracer: a licensed pull uses the datastore's current session ------------------------------------------


async def test_a_licensed_pull_uses_the_session_another_process_stored(world: _World, gated_docker: _GatedDocker) -> None:
    # The singleton was built at startup while the datastore held (T1, S1); S1 has since expired, and another Exegol
    # process rotated the single-use token and stored (T2, S2).
    world.store("T1", world.session_jwt(expired_ago=timedelta(hours=1)))
    SessionHandler()
    session_2 = world.session_jwt()
    world.store("T2", session_2)

    result, _ = await _pull_over_the_tool()

    assert not result.is_error
    assert result.structured_content == {"result": True}
    assert world.registry_sessions == [session_2]
    assert world.rotate_calls == []


async def test_control_without_the_rebuild_the_stale_token_fails_on_the_license_servers(
    world: _World, gated_docker: _GatedDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_renewal() -> None:
        return None

    monkeypatch.setattr(license_session, "renew_session_handler", no_renewal)
    world.store("T1", world.session_jwt(expired_ago=timedelta(hours=1)))
    SessionHandler()
    world.store("T2", world.session_jwt())

    result, text = await _pull_over_the_tool()

    assert result.is_error
    assert "license servers" in text
    assert world.registry_sessions == []


async def test_an_expired_session_with_a_current_token_is_refreshed_with_the_datastore_token(
    world: _World, gated_docker: _GatedDocker
) -> None:
    world.store("T2", world.session_jwt(expired_ago=timedelta(hours=1)))
    SessionHandler()
    session_3 = world.session_jwt()
    world.script_refresh("T3", session_3)

    result, _ = await _pull_over_the_tool()

    assert not result.is_error
    assert world.rotate_calls == ["T2"]
    assert world.registry_sessions == [session_3]
    assert (world.token, world.session) == ("T3", session_3)


# --- helpers for the renewal and refusal tests -------------------------------------------------------------------


def _not_renewed(grace: str) -> str:
    return LICENSE_SESSION_NOT_RENEWED_MESSAGE.format(grace=grace)


def _grace_remaining(days: int) -> str:
    return LICENSE_GRACE_REMAINING.format(days=days)


def _free_image() -> SimpleNamespace:
    """An image whose pull needs no license: Exegol's getDisplayLicense() is "Community" for exactly those."""
    image = _image("free", installed=False)
    image.getDisplayLicense = lambda: "Community"
    return image


def _licensed_image() -> SimpleNamespace:
    return _image("full", installed=False)


def _failing_pull(message: str) -> Any:
    async def pull() -> bool:
        raise RuntimeError(message)

    return pull


async def _refused_renewal() -> PullRefusedError:
    with pytest.raises(PullRefusedError) as raised:
        await license_session.renew_session_handler()
    return raised.value


def _assert_no_secret(world: _World, text: str) -> None:
    assert world.secrets, "the test stored no secret, so the check would pass vacuously"
    assert not [secret for secret in world.secrets if secret in text]


# --- a session expired 7 days or more ago: renewed before the tier gate, or refused as not renewed ----------------


async def test_a_session_expired_8_days_ago_is_renewed_and_the_pull_proceeds(
    world: _World, gated_docker: _GatedDocker
) -> None:
    world.store("T2", world.session_jwt(expired_ago=timedelta(days=8)))
    session_3 = world.session_jwt()
    world.script_refresh("T3", session_3)

    result, _ = await _pull_over_the_tool()

    assert not result.is_error
    assert world.rotate_calls == ["T2"]
    assert world.registry_sessions == [session_3]


async def test_control_without_the_reload_an_8_day_session_is_refused_as_license_required(
    world: _World, gated_docker: _GatedDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def reload_nothing(session: Any) -> bool:
        return True

    async def check_nothing(session: Any, renewed: bool) -> None:
        return None

    monkeypatch.setattr(license_session, "_reload", reload_nothing)
    monkeypatch.setattr(license_session, "_check_renewal", check_nothing)
    world.store("T2", world.session_jwt(expired_ago=timedelta(days=8)))

    result, text = await _pull_over_the_tool()

    assert result.is_error
    assert LICENSE_REQUIRED_MESSAGE in text
    assert gated_docker.auth_results == []


async def test_a_failed_8_day_renewal_is_refused_as_not_renewed_before_the_tier_gate(
    world: _World, gated_docker: _GatedDocker
) -> None:
    async def unavailable(data: dict[str, Any]) -> str:
        raise UnavailableService

    world.store("T2", world.session_jwt(expired_ago=timedelta(days=8)))
    world.on_rotate = unavailable

    result, text = await _pull_over_the_tool()

    assert result.is_error
    assert _not_renewed(LICENSE_GRACE_ENDED) in text
    assert LICENSE_REQUIRED_MESSAGE not in text
    assert gated_docker.download_calls == []


async def test_a_reload_that_returns_false_silently_is_refused_as_not_renewed(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def silent_false(self: Any, *args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(SessionHandler, "reload_session", silent_false)
    world.store("T2", world.session_jwt(expired_ago=timedelta(days=8)))

    error = await _refused_renewal()

    assert str(error) == _not_renewed(LICENSE_GRACE_ENDED)
    assert str(error) != LICENSE_REQUIRED_MESSAGE


async def test_grace_of_3_days_names_the_remaining_days_and_the_remedy_before_the_tier_gate(
    world: _World, gated_docker: _GatedDocker
) -> None:
    async def unavailable(data: dict[str, Any]) -> str:
        raise UnavailableService

    world.store("T2", world.session_jwt(expired_ago=timedelta(days=3)))
    world.on_rotate = unavailable

    result, text = await _pull_over_the_tool()

    message = _not_renewed(_grace_remaining(4))
    assert result.is_error
    assert text == _TOOL_ERROR + message
    assert "network connection" in message
    assert "`exegol info`" in message
    assert "You cannot access the official registry" not in text
    _assert_no_secret(world, text)
    assert world.rotate_calls == ["T2"]
    assert gated_docker.download_calls == []


async def test_grace_of_6_days_maps_the_refused_acknowledgement_to_one_remaining_day(world: _World) -> None:
    async def unavailable(data: dict[str, Any]) -> str:
        raise UnavailableService

    world.store("T2", world.session_jwt(expired_ago=timedelta(days=6)))
    world.on_rotate = unavailable

    error = await _refused_renewal()

    assert str(error) == _not_renewed(_grace_remaining(1))


# --- the other named refusals ---------------------------------------------------------------------------------------


async def test_a_held_refresh_lock_is_refused_through_the_outcome_check_and_through_the_sdk_critical(
    world: _World, gated_docker: _GatedDocker
) -> None:
    world.store("T2", world.session_jwt(expired_ago=timedelta(hours=1)))
    (world.tmp_path / ".session.lock").write_text(str(datetime.now().timestamp()))

    result, text = await _pull_over_the_tool()

    assert result.is_error
    assert text == _TOOL_ERROR + LICENSE_REFRESH_LOCKED_MESSAGE
    assert gated_docker.download_calls == []
    assert world.rotate_calls == []
    # The auth step on the instance the failed renewal left installed reaches the SDK's own lock critical.
    with pytest.raises(PullRefusedError) as direct:
        await license_session._serialized_registry_auth("registry", "full")
    assert str(direct.value) == LICENSE_REFRESH_LOCKED_MESSAGE


async def test_no_enrolled_license_reaches_the_tier_gate_and_is_refused_as_license_required(
    world: _World, gated_docker: _GatedDocker
) -> None:
    result, text = await _pull_over_the_tool()

    assert result.is_error
    assert text == _TOOL_ERROR + LICENSE_REQUIRED_MESSAGE
    assert gated_docker.download_calls == [("full", True)]


async def test_an_empty_datastore_at_the_auth_step_is_license_required(world: _World) -> None:
    SessionHandler()

    with pytest.raises(PullRefusedError) as raised:
        await license_session._serialized_registry_auth("registry", "full")

    assert str(raised.value) == LICENSE_REQUIRED_MESSAGE


@pytest.mark.parametrize(
    "sdk_text",
    [
        _TIER_GATE_REFUSAL,
        "You need to activate Exegol with a license to download a pre-built Exegol image. Purchase at exegol.com/pricing",
    ],
)
async def test_the_pull_tier_criticals_are_license_required(sdk_text: str) -> None:
    with pytest.raises(PullRefusedError) as raised:
        await license_session.licensed_pull(_free_image(), _failing_pull(sdk_text))

    assert str(raised.value) == LICENSE_REQUIRED_MESSAGE
    assert sdk_text not in str(raised.value)


async def test_an_offline_license_cannot_use_the_official_registry(world: _World, gated_docker: _GatedDocker) -> None:
    world.offline_key()

    result, text = await _pull_over_the_tool()

    assert result.is_error
    assert text == _TOOL_ERROR + LICENSE_OFFLINE_LICENSE_MESSAGE
    _assert_no_secret(world, text)


class _ForbiddenStdin:
    def read(self, *args: Any) -> str:
        raise AssertionError("stdin was read")

    readline = readlines = isatty = fileno = read


async def test_a_revocation_prompt_is_refused_and_mapped_without_reading_stdin(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def revoked(data: dict[str, Any]) -> str:
        raise LicenseRevocation

    monkeypatch.setattr(sys, "stdin", _ForbiddenStdin())
    world.store("T2", world.session_jwt(expired_ago=timedelta(hours=1)))
    world.on_rotate = revoked

    error = await _refused_renewal()

    assert str(error) == LICENSE_ACKNOWLEDGE_MESSAGE
    assert world.deactivations == 1
    assert isinstance(error.__cause__, HeadlessPromptError)


class _SeeingDocker(_FakeDocker):
    """Records the registry offline flag the image lookup sees."""

    def __init__(self) -> None:
        super().__init__(containers=[], images=[_free_image()])
        self.flag_seen: list[Any] = []

    async def getOfficialImageFromList(self, tag: str) -> Any:
        self.flag_seen.append(sdk_headless._parameters.offline_mode)  # type: ignore[union-attr]
        return await super().getOfficialImageFromList(tag)


async def test_download_image_clears_the_registry_offline_flag_before_its_lookup(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _SeeingDocker()
    monkeypatch.setattr(real, "DockerUtils", lambda: fake)
    sdk_headless._parameters.offline_mode = True  # type: ignore[union-attr]

    assert await RealExegolAdapter().download_image("free", "latest", None) is True

    assert fake.flag_seen == [False]
    assert sdk_headless._parameters.offline_mode is False  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "sdk_text",
    [
        "It's not possible to download a docker image in offline mode ...",
        "You can't access the registry without Internet access.",
    ],
)
async def test_a_registry_that_cannot_be_reached_is_one_fixed_message(sdk_text: str) -> None:
    with pytest.raises(PullRefusedError) as raised:
        await license_session.licensed_pull(_free_image(), _failing_pull(sdk_text))

    assert str(raised.value) == REGISTRY_UNREACHABLE_MESSAGE


async def test_a_registry_token_refused_without_internet_is_the_unreachable_message(world: _World) -> None:
    async def no_internet(session: str) -> str:
        raise RuntimeError("You can't access the registry without Internet access.")

    world.store("T2", world.session_jwt())
    world.on_registry = no_internet
    await license_session.renew_session_handler()

    with pytest.raises(PullRefusedError) as raised:
        await SessionHandler().get_registry_auth("registry", "full")  # type: ignore[call-arg]

    assert str(raised.value) == REGISTRY_UNREACHABLE_MESSAGE


async def test_an_unrelated_failure_and_a_patch_point_error_keep_their_behaviour() -> None:
    unknown = RuntimeError("The image has not been found on the docker registry: x")
    broken = PatchPointError("broken")

    async def raise_unknown() -> bool:
        raise unknown

    async def raise_broken() -> bool:
        raise broken

    async def refused_prompt() -> bool:
        raise HeadlessPromptError("prompt")

    with pytest.raises(RuntimeError) as first:
        await license_session.licensed_pull(_free_image(), raise_unknown)
    with pytest.raises(PatchPointError) as second:
        await license_session.licensed_pull(_free_image(), raise_broken)
    with pytest.raises(HeadlessPromptError) as third:
        await license_session.licensed_pull(_free_image(), refused_prompt)

    assert first.value is unknown
    assert second.value is broken
    assert not isinstance(third.value, PullRefusedError)


async def test_a_free_image_pull_does_no_license_work(world: _World, monkeypatch: pytest.MonkeyPatch) -> None:
    async def forbidden(self: Any, *args: Any, **kwargs: Any) -> bool:
        raise AssertionError("reload_session ran for a free image")

    monkeypatch.setattr(SessionHandler, "reload_session", forbidden)
    fake = _SeeingDocker()
    monkeypatch.setattr(real, "DockerUtils", lambda: fake)

    assert await RealExegolAdapter().download_image("free", "latest", None) is True

    assert world.get_license_threads == []
    assert SessionHandler not in MetaSingleton._MetaSingleton__instances  # type: ignore[attr-defined]
    assert world.rotate_calls == world.refresh_calls == world.registry_sessions == []


async def test_a_licensed_pull_that_cannot_rebuild_still_pulls_on_the_loaded_session(
    world: _World, gated_docker: _GatedDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = world.session_jwt()
    world.store("T2", session)
    SessionHandler()
    monkeypatch.setattr(
        license_session, "_install_fresh_session_handler", _raise(sqlite3.OperationalError("unable to open /secret/db"))
    )

    result, _ = await _pull_over_the_tool()

    # The stale instance has no shadow, but its session is still valid, so the SDK's own auth step succeeds.
    assert not result.is_error
    assert world.registry_sessions == [session]


def _raise(error: Exception) -> Any:
    def fail() -> Any:
        raise error

    return fail


# --- serialization, construction lock, off-loop, profiles gate, rebuild failure --------------------------------------


async def test_concurrent_auth_steps_run_one_at_a_time_and_overlap_without_the_lock(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {"active": 0, "max": 0}

    async def slow_auth(self: Any, registry: str, tag: str) -> dict[str, Any]:
        state["active"] += 1
        state["max"] = max(state["max"], state["active"])
        await anyio.sleep(0.02)
        state["active"] -= 1
        return {}

    async def three_at_once() -> None:
        async with anyio.create_task_group() as group:
            for _ in range(3):
                group.start_soon(license_session._serialized_registry_auth, "registry", "full")

    monkeypatch.setattr(license_session, "_SDK_GET_REGISTRY_AUTH", slow_auth)
    await three_at_once()
    assert state["max"] == 1

    state["max"] = 0
    monkeypatch.setattr(license_session, "_license_lock", contextlib.nullcontext())
    await three_at_once()
    assert state["max"] > 1


def test_concurrent_constructions_never_overlap_and_overlap_without_the_construct_lock(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    counter = threading.Lock()
    state = {"active": 0, "max": 0}

    class SlowSession:
        def __init__(self) -> None:
            with counter:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.05)
            with counter:
                state["active"] -= 1

    def three_threads() -> None:
        threads = [threading.Thread(target=license_session._install_fresh_session_handler) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    monkeypatch.setattr(license_session, "SessionHandler", SlowSession)
    three_threads()
    assert state["max"] == 1

    state["max"] = 0
    monkeypatch.setattr(license_session, "_construct_lock", contextlib.nullcontext())
    three_threads()
    assert state["max"] > 1


async def test_with_the_token_set_the_datastore_is_only_read_off_the_loop(world: _World) -> None:
    world.store("T2", world.session_jwt())
    world.get_license_threads.clear()

    await license_session.renew_session_handler()

    assert world.get_license_threads, "the construction read the datastore, so the check would pass vacuously"
    assert threading.get_ident() not in world.get_license_threads


async def test_the_profiles_gate_reads_the_rebuilt_singleton(world: _World) -> None:
    SessionHandler()
    assert profiles._has_pro_access() is False

    world.store("T2", world.session_jwt())
    await license_session.renew_session_handler()

    assert profiles._has_pro_access() is True


async def test_a_failing_rebuild_keeps_the_loaded_singleton_and_logs_only_the_exception_type(
    world: _World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    world.store("T2", world.session_jwt())
    loaded = SessionHandler()
    monkeypatch.setattr(
        license_session, "_install_fresh_session_handler", _raise(sqlite3.OperationalError("secret path /x/y"))
    )

    with caplog.at_level(logging.DEBUG, logger=license_session.__name__):
        rebuilt = await license_session._rebuild()

    assert rebuilt is loaded
    assert SessionHandler() is loaded
    records = [record for record in caplog.records if record.name == license_session.__name__]
    assert len(records) == 1
    assert "OperationalError" in records[0].getMessage()
    assert "secret path" not in records[0].getMessage()
    assert records[0].exc_info is None


# --- drift: every SDK text and attribute the mapping relies on is pinned to the SDK source ---------------------------


def _sdk_sources() -> str:
    from exegol.model.ExegolImage import ExegolImage
    from exegol.utils import WebRegistryUtils
    from exegol.utils.DockerUtils import DockerUtils
    from exegol.utils.SupabaseUtils import SupabaseUtils

    parts = [
        inspect.getsource(license_session._SDK_GET_REGISTRY_AUTH),  # type: ignore[arg-type]
        inspect.getsource(ExegolImage.pullAuthNeeded),
        inspect.getsource(SupabaseUtils.registry_access),
        inspect.getsource(DockerUtils.downloadImage),
        inspect.getsource(DockerUtils.downloadVersionTag),
        inspect.getsource(SessionHandler.reload_session),
    ]
    assert WebRegistryUtils is not None
    return "\n".join(parts)


def test_every_pinned_refusal_and_prompt_text_appears_in_the_sdk_source() -> None:
    source = _sdk_sources()

    pinned = [text for text, _ in license_session._SDK_REFUSALS] + [text for text, _ in license_session._SDK_PROMPTS]
    assert pinned
    assert [text for text in pinned if text not in source] == []


def test_the_sdk_arithmetic_attributes_and_flags_the_mapping_relies_on_are_pinned() -> None:
    from exegol.utils import WebRegistryUtils

    reload_source = inspect.getsource(SessionHandler.reload_session)
    init_source = inspect.getsource(SessionHandler.__init__)
    fast_load_source = inspect.getsource(SessionHandler._SessionHandler__fast_load)  # type: ignore[attr-defined]
    auth_source = inspect.getsource(license_session._SDK_GET_REGISTRY_AUTH)  # type: ignore[arg-type]

    assert "7 - expiration_delta.days" in reload_source
    assert "Your license has been revoked" in reload_source
    assert "self.__session_expiration_date" in init_source
    assert "self.__expiration_date" in init_source
    assert "expiration_delta.days >= 7" in fast_load_source
    assert "__SESSION_LOCK.exists()" in auth_source
    assert "ParametersManager().offline_mode = True" in inspect.getsource(WebRegistryUtils)


def test_no_new_model_facing_message_carries_a_planning_reference() -> None:
    messages = [
        LICENSE_ACKNOWLEDGE_MESSAGE,
        LICENSE_GRACE_ENDED,
        LICENSE_GRACE_REMAINING.format(days=3),
        LICENSE_OFFLINE_LICENSE_MESSAGE,
        LICENSE_REFRESH_LOCKED_MESSAGE,
        LICENSE_REQUIRED_MESSAGE,
        _not_renewed(LICENSE_GRACE_ENDED),
        REGISTRY_UNREACHABLE_MESSAGE,
    ]

    assert [m for m in messages if PLANNING_ID.search(m)] == []
    assert all(m.strip() for m in messages)


# --- read_license_status: what server_info reports, read locally ----------------------------------------------------


def test_the_status_of_a_valid_session(world: _World) -> None:
    world.store("T", world.session_jwt())

    assert license_session.read_license_status() == LicenseStatus("Professional", True, None)


def test_the_status_of_a_session_expired_3_days_ago_counts_4_grace_days(world: _World) -> None:
    world.store("T", world.session_jwt(expired_ago=timedelta(days=3)))

    assert license_session.read_license_status() == LicenseStatus("Professional", False, 4)


def test_the_status_of_a_session_expired_8_days_ago_keeps_the_tier_the_session_claims(world: _World) -> None:
    world.store("T", world.session_jwt(expired_ago=timedelta(days=8)))

    # The SDK's fast-load would demote this to Community; the status re-parses the stored session instead.
    assert license_session.read_license_status() == LicenseStatus("Professional", False, 0)


def test_the_status_of_an_empty_datastore_is_community(world: _World) -> None:
    assert license_session.read_license_status() == LicenseStatus("Community", None, None)


def test_the_status_of_an_offline_key_only(world: _World) -> None:
    world.offline_key()

    assert license_session.read_license_status() == LicenseStatus("Professional", False, None)


def test_reading_the_status_never_reloads_refreshes_or_replaces_the_singleton(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def forbidden(self: Any, *args: Any, **kwargs: Any) -> bool:
        raise AssertionError("reload_session ran while reading the status")

    world.store("T", world.session_jwt(expired_ago=timedelta(days=8)))
    installed = SessionHandler()
    tier_before = installed.get_license_type()
    monkeypatch.setattr(SessionHandler, "reload_session", forbidden)

    status = license_session.read_license_status()

    assert SessionHandler() is installed
    assert installed.get_license_type() == tier_before
    assert world.rotate_calls == world.refresh_calls == world.registry_sessions == []
    assert not [secret for secret in world.secrets if secret in repr(status)]
