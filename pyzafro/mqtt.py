"""MQTT-over-WebSocket transport.

One connection per account, all devices multiplexed. This module owns the reconnect
loop; callers start `listen()` as a long-running task and never touch the socket.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import ssl
from typing import TYPE_CHECKING, Any, Final, Protocol

import aiomqtt
from aiomqtt.exceptions import MqttConnectError

from .const import (
    BROKER_REFUSALS,
    CLIENT_ID_TEMPLATE,
    EVICTED_MIN_DELAY,
    EVICTED_RESET_AFTER,
    OFFLINE_GRACE,
    PROBE_INTERVAL,
    RECONNECT_MAX_DELAY,
    RECONNECT_MIN_DELAY,
    RECONNECT_RESET_AFTER,
    SESSION_TAKEN_OVER,
    TOPIC_LWT,
    TOPIC_REPLY,
    TOPIC_REQUEST,
    WS_HOST,
    WS_PATH,
    WS_PORT,
)
from .exceptions import (
    ZafroAuthError,
    ZafroBrokerRefusedError,
    ZafroConnectionError,
    ZafroError,
)

if TYPE_CHECKING:
    from .auth import Authenticator
    from .rest import ZafroRest

_LOGGER = logging.getLogger(__name__)

#: Masked in logged frames. The cmd:5 reply carries the user's wifi network name,
#: which is no part of any bug about this integration and which someone pasting a
#: debug log into an issue cannot be expected to spot. `diagnostics()` already drops
#: it; a log that did not would undo that.
_SENSITIVE_KEYS: Final = frozenset({"ssid"})


def _loggable(frame: dict[str, Any]) -> dict[str, Any]:
    """Return the frame as it should appear in the log, sensitive values masked."""
    result = frame.get("result")
    if not isinstance(result, dict) or not _SENSITIVE_KEYS & result.keys():
        return frame
    return {
        **frame,
        "result": {
            key: ("***" if key in _SENSITIVE_KEYS else value)
            for key, value in result.items()
        },
    }


def _reason_code(err: BaseException) -> int | None:
    """Return the MQTT reason code behind an aiomqtt error, if it carries one.

    A refused CONNECT carries it directly. A connection that ends mid-iteration raises
    a generic "Disconnected during message iteration", with the broker's DISCONNECT
    reason chained as the cause.
    """
    for candidate in (err, err.__cause__):
        rc = getattr(candidate, "rc", None)
        if rc is None:
            continue
        value = getattr(rc, "value", rc)
        if isinstance(value, int):
            return value
    return None


class _UnresponsiveError(Exception):
    """The broker stopped answering, so the socket is treated as already dead.

    Internal to this module. Raised in place of the `aiomqtt.MqttError` the same
    situation would eventually produce on its own, so the reconnect path is shared.
    """


class FrameSink(Protocol):
    """The slice of ZafroDevice this module needs. Keeps the dependency one-way."""

    vendor: str
    sn: str

    def handle_frame(self, cmd: int, result: dict[str, Any]) -> None:
        """Accept a state, base-info, or control reply frame."""

    def handle_presence(self, *, online: bool, reason: str) -> None:
        """Accept a presence update, `reason` naming what prompted it."""

    def handle_reconnect(self) -> None:
        """Re-baseline after a reconnect, since missed deltas are never replayed."""

    async def async_probe(self) -> None:
        """Confirm the device is still there, if it has gone quiet."""


class ZafroMqtt:
    """Connection manager and message router."""

    def __init__(
        self,
        rest: ZafroRest,
        authenticator: Authenticator,
        client_id: str | None = None,
        *,
        host: str = WS_HOST,
        port: int = WS_PORT,
        path: str = WS_PATH,
        tls_context: ssl.SSLContext | None = None,
    ) -> None:
        """Store connection parameters. Nothing connects until listen() runs.

        `client_id` overrides the id the broker requires, `app_{user_id}`, and exists
        only in case the broker relaxes that rule again. Leave it out.
        """
        self._rest = rest
        self._auth = authenticator
        self._client_id = client_id
        self._host = host
        self._port = port
        self._path = path
        self._tls_context = tls_context
        self._client: aiomqtt.Client | None = None
        self._sinks: dict[str, FrameSink] = {}
        self._connected = asyncio.Event()
        self._offline_handle: asyncio.TimerHandle | None = None
        self._unresponsive = asyncio.Event()
        self._connected_at: float | None = None
        self._evicted_delay = EVICTED_MIN_DELAY
        #: Set when listen() stops for good, with the reason in `_failure`, so a
        #: caller in wait_connected() hears about it at once rather than at timeout.
        self._stopped = asyncio.Event()
        self._failure: ZafroError | None = None

    @property
    def connected(self) -> bool:
        """Whether the broker connection is currently up."""
        return self._connected.is_set()

    async def _async_tls_context(self) -> ssl.SSLContext:
        """Return the TLS context, building a default one off the event loop.

        `ssl.create_default_context()` reads the system trust store from disk, which
        blocks. Calling it from a running loop stalls everything else on that loop;
        Home Assistant detects it and asks the user to file a bug. Built once, in a
        thread, and reused for every reconnect after that.

        A caller that already has a context — anything running inside an application
        with a shared, pre-warmed one — should pass it to the constructor instead.
        """
        if self._tls_context is None:
            self._tls_context = await asyncio.to_thread(ssl.create_default_context)
        return self._tls_context

    def _topics(self, sink: FrameSink) -> tuple[str, str]:
        return (
            TOPIC_REPLY.format(vendor=sink.vendor, sn=sink.sn),
            TOPIC_LWT.format(vendor=sink.vendor, sn=sink.sn),
        )

    async def async_register(self, sink: FrameSink) -> None:
        """Route this device's topics to `sink`, subscribing if already connected.

        Devices found by a later enumeration arrive while the connection is up, so the
        subscription cannot wait for the next connect. A failure here is not fatal:
        every topic in `_sinks` is subscribed again on reconnect.
        """
        topics = self._topics(sink)
        for topic in topics:
            self._sinks[topic] = sink

        client = self._client
        if client is None or not self._connected.is_set():
            return
        try:
            for topic in topics:
                await client.subscribe(topic)
        except aiomqtt.MqttError as err:
            _LOGGER.debug(
                "Deferring subscription for %s to reconnect: %s", sink.sn, err
            )

    async def async_unregister(self, sink: FrameSink) -> None:
        """Stop routing this device's topics. Safe to call when never registered."""
        topics = self._topics(sink)
        for topic in topics:
            self._sinks.pop(topic, None)

        client = self._client
        if client is None or not self._connected.is_set():
            return
        try:
            for topic in topics:
                await client.unsubscribe(topic)
        except aiomqtt.MqttError as err:
            _LOGGER.debug("Could not unsubscribe %s: %s", sink.sn, err)

    async def listen(self) -> None:
        """Connect, subscribe, and dispatch forever, reconnecting as needed.

        Cancellation, ZafroAuthError and ZafroBrokerRefusedError propagate; every
        other failure is retried with backoff. Bad credentials are not transient, and
        retrying them forever would hide a password change from the consumer instead
        of letting it re-prompt. A broker refusal is not transient either, and
        retrying it only hides it behind a timeout.

        A takeover by another client using the same id (the phone app) is retried
        after a longer wait, so the app can be used in the meantime.
        """
        self._stopped.clear()
        self._failure = None
        delay = RECONNECT_MIN_DELAY
        while True:
            self._connected_at = None
            wait: float | None = None
            try:
                await self._run_once()
            except asyncio.CancelledError:
                # The consumer is tearing this down, so its devices are going away
                # with it. Reporting an outage on the way out is not information: it
                # is the last thing written to whatever history the consumer keeps,
                # which then reads as a unit that went unreachable rather than a
                # Home Assistant that was asked to stop.
                self._handle_shutdown()
                self._stop(ZafroConnectionError("The MQTT listener was stopped"))
                raise
            except ZafroAuthError as err:
                # Not retried, so there is nothing to wait out, and the devices really
                # are out of reach until the consumer re-authenticates.
                self._handle_disconnect(may_return=False, reason="credentials rejected")
                self._stop(err)
                raise
            except (aiomqtt.MqttError, _UnresponsiveError) as err:
                wait = self._handle_transport_error(err)
            except Exception:
                _LOGGER.exception("Unexpected MQTT failure")
                self._handle_disconnect(may_return=True)

            if self._held_long_enough():
                delay = RECONNECT_MIN_DELAY

            if wait is None:
                wait = delay * (0.8 + random.random() * 0.4)  # noqa: S311
                delay = min(delay * 2, RECONNECT_MAX_DELAY)
                _LOGGER.debug("Reconnecting to MQTT in %.1fs", wait)
            await asyncio.sleep(wait)

    def _handle_transport_error(
        self, err: aiomqtt.MqttError | _UnresponsiveError
    ) -> float | None:
        """Tear down after a transport failure, and pick the wait before the next try.

        Raises ZafroBrokerRefusedError for a refusal no retry can change. Returns the
        longer wait after a takeover, or None for the ordinary backoff.
        """
        code = _reason_code(err)
        if isinstance(err, MqttConnectError) and code in BROKER_REFUSALS:
            # The broker's own words can say "bad user name or password", which
            # reads as the account password. That was accepted moments ago: the
            # broker credentials come from the cloud API, not from the user.
            refused = ZafroBrokerRefusedError(
                f"The MQTT broker refused the connection ({err}). The account "
                "login succeeded, so this is not the account password"
            )
            self._handle_disconnect(
                may_return=False, reason="broker refused the connection"
            )
            self._stop(refused)
            raise refused from err

        self._handle_disconnect(may_return=True)
        if code != SESSION_TAKEN_OVER:
            _LOGGER.debug("MQTT connection lost: %s", err)
            return None
        wait = self._next_evicted_delay()
        _LOGGER.info(
            "Another client took over this account's MQTT connection, usually the "
            "Zafro app; reconnecting in %.0fs",
            wait,
        )
        return wait

    def _next_evicted_delay(self) -> float:
        """Return how long to wait after a takeover, and lengthen the next one.

        A takeover after a connection that held for a while starts again from the
        minimum; one straight after reconnecting means the app is still open, and
        the wait doubles.
        """
        held = self._held_for()
        if held is not None and held >= EVICTED_RESET_AFTER:
            self._evicted_delay = EVICTED_MIN_DELAY
        wait = self._evicted_delay * (0.8 + random.random() * 0.4)  # noqa: S311
        self._evicted_delay = min(self._evicted_delay * 2, RECONNECT_MAX_DELAY)
        return wait

    def _stop(self, failure: ZafroError) -> None:
        """Record why listen() is ending for good, waking wait_connected()."""
        self._failure = failure
        self._stopped.set()

    async def _run_once(self) -> None:
        """One connection lifetime: connect, subscribe, dispatch until it drops."""
        credentials = await self._rest.async_get_mqtt_credentials()
        client_id = self._client_id or CLIENT_ID_TEMPLATE.format(
            user_id=self._auth.user_id
        )
        client = aiomqtt.Client(
            hostname=self._host,
            port=self._port,
            username=credentials.username,
            password=credentials.password,
            identifier=client_id,
            # MQTT 5 so that a takeover arrives as "session taken over". Under 3.1.1
            # the broker's DISCONNECT is a protocol error to paho, logged at ERROR and
            # reported as "unspecified error", the same as any other failure.
            protocol=aiomqtt.ProtocolVersion.V5,
            transport="websockets",
            websocket_path=self._path,
            tls_context=await self._async_tls_context(),
            logger=_LOGGER.getChild("aiomqtt"),
        )
        async with client:
            self._client = client
            for topic in self._sinks:
                await client.subscribe(topic)
            self._cancel_offline()
            self._connected_at = asyncio.get_running_loop().time()
            self._connected.set()
            _LOGGER.debug(
                "MQTT connected as %s, subscribed to %d topics",
                client_id,
                len(self._sinks),
            )
            # Deltas missed while disconnected are never replayed, so every device
            # re-baselines itself here.
            for sink in set(self._sinks.values()):
                sink.handle_reconnect()

            await self._dispatch_until_lost(client)

    def _held_long_enough(self) -> bool:
        """Whether the connection that just ended counts as having worked.

        The backoff exists for an endpoint that is refusing to talk, not for one that
        talks for hours and then drops a socket. A connection that held is evidence
        the next attempt will succeed, so the next attempt should not be made to wait.
        """
        held = self._held_for()
        return held is not None and held >= RECONNECT_RESET_AFTER

    def _held_for(self) -> float | None:
        """Seconds the connection that just ended was up, or None if it never was."""
        if self._connected_at is None:
            return None
        return asyncio.get_running_loop().time() - self._connected_at

    async def _dispatch_until_lost(self, client: aiomqtt.Client) -> None:
        """Route inbound frames until the socket drops or is declared dead.

        The iteration itself cannot notice a half-open socket — that is the whole
        problem — so it is raced against `_unresponsive`, which a device sets when a
        request it expected an answer to went unanswered.

        The probe loop runs alongside for the same lifetime. It never finishes on its
        own; racing it here is how it gets cancelled when the connection ends, and how
        a bug in it surfaces as a dropped connection rather than as silence.
        """
        self._unresponsive.clear()
        pump = asyncio.create_task(self._pump(client))
        declared = asyncio.create_task(self._unresponsive.wait())
        probe = asyncio.create_task(self._probe_quiet_devices())
        try:
            done, _ = await asyncio.wait(
                (pump, declared, probe), return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for task in (pump, declared, probe):
                task.cancel()
        if pump in done:
            # Re-raises whatever ended the iteration, usually an MqttError.
            pump.result()
            return
        if probe in done:
            probe.result()  # Re-raises; it has no successful ending.
            raise _UnresponsiveError("Probe loop ended on its own")
        raise _UnresponsiveError("Broker stopped answering")

    async def _pump(self, client: aiomqtt.Client) -> None:
        async for message in client.messages:
            self._dispatch(str(message.topic), message.payload)

    async def _probe_quiet_devices(self) -> None:
        """Ask every device that has gone quiet to prove it is still there.

        Nothing else re-reads state. The coordinator above this library is pure push,
        an idle device publishes no deltas, and the `lwt/` beacon is not the heartbeat
        it was documented as (see PROBE_INTERVAL). So a device's availability was only
        ever as current as the last thing it volunteered, and a device that went away
        unannounced stayed "available" while a device wrongly marked unavailable had
        no way back short of the consumer reloading the integration.

        Devices already reported unavailable are probed too. That is the case this
        exists for: a probe is the only thing that can discover a device has returned.

        The tick is half the interval so a device is found late by at most that much,
        and each device decides for itself whether it is quiet enough to be worth a
        frame — recent traffic is already the answer a probe would go looking for.
        """
        while True:
            await asyncio.sleep(PROBE_INTERVAL / 2)
            sinks = set(self._sinks.values())
            if not sinks:
                continue
            # One slow or failing device must not hold up or silence the others, and
            # no probe may end this loop: a device that cannot be reached is the
            # normal case here, not an error.
            for outcome in await asyncio.gather(
                *(sink.async_probe() for sink in sinks), return_exceptions=True
            ):
                if isinstance(outcome, Exception):
                    _LOGGER.debug("Probe failed: %r", outcome)

    def note_unresponsive(self, sn: str) -> None:
        """Report that a device answered nothing, so the connection looks dead.

        A websocket the broker has hung up on stays readable for up to a keepalive
        interval, and a command published into it is simply lost. A request that timed
        out is the earliest evidence available, so it is used to tear the connection
        down rather than waiting for the ping to notice.

        Callers report only the *first* unanswered request from a device they still
        believe is present. Silence that outlives the reconnect this causes is the
        device's own and is reported as availability instead — see
        `ZafroDevice._record_miss`, which is where that judgement lives.
        """
        if not self._connected.is_set() or self._unresponsive.is_set():
            return
        _LOGGER.debug("%s went unanswered; reconnecting rather than waiting", sn)
        self._unresponsive.set()

    def _dispatch(self, topic: str, payload: Any) -> None:
        sink = self._sinks.get(topic)
        if sink is None:
            # Subscribed to a topic nothing claims, or a device forgotten while a
            # frame was in flight. Silence here would hide a routing bug completely.
            _LOGGER.debug("<- %s (no device routed to this topic)", topic)
            return
        try:
            frame = json.loads(
                payload.decode() if isinstance(payload, bytes) else payload
            )
        except (ValueError, UnicodeDecodeError):
            _LOGGER.warning("Unparseable payload on %s: %r", topic, payload)
            return
        if not isinstance(frame, dict):
            _LOGGER.warning("Ignoring non-object frame on %s: %r", topic, frame)
            return

        # Mirrors the "-> " line in publish(). Without it the only record of what a
        # device said was aiomqtt's own "Received PUBLISH ... (566 bytes)", which
        # gives the topic and the byte count and not one field of the content — so
        # any question about what a device actually reported could only be answered
        # by reading this source, never from a log a user could send.
        _LOGGER.debug("<- %s %s", topic, _loggable(frame))

        if topic.startswith("lwt/"):
            sink.handle_presence(
                online=bool(frame.get("status")), reason="last-will topic"
            )
            return

        cmd = frame.get("cmd")
        if isinstance(cmd, int):
            result = frame.get("result")
            sink.handle_frame(cmd, result if isinstance(result, dict) else {})

    def _handle_disconnect(self, *, may_return: bool, reason: str = "") -> None:
        """Tear down the dead connection, deciding when devices become unavailable.

        A retryable drop usually resolves in a second or two, so the availability
        change waits `OFFLINE_GRACE` and is cancelled outright if the reconnect beats
        it. Without that, every routine websocket drop flaps the consumer's whole
        device set — visible, alarming, and over before anyone can read it.

        A drop nothing will retry (`may_return=False`) reports at once, with `reason`.
        That includes a failure before CONNACK while a timer from an earlier drop is
        still pending: there is no reconnect left for the timer to wait for.
        """
        self._client = None
        was_connected = self._connected.is_set()
        self._connected.clear()
        if not may_return:
            if was_connected or self._offline_handle is not None:
                self._cancel_offline()
                self._mark_all_offline(reason)
            return
        if not was_connected:
            # Never got as far as CONNACK, so nothing was reported reachable and
            # any timer from the drop that started this retry loop still stands.
            return
        self._offline_handle = asyncio.get_running_loop().call_later(
            OFFLINE_GRACE,
            self._mark_all_offline,
            f"no broker connection for {OFFLINE_GRACE:.0f}s",
        )

    def _handle_shutdown(self) -> None:
        """Drop the connection without reporting on it.

        Availability stops being ours to describe the moment the listener is
        cancelled. A pending drop is called off too, so a timer armed just before
        shutdown cannot fire into a consumer that has already let go.
        """
        self._client = None
        self._cancel_offline()
        self._connected.clear()

    def _cancel_offline(self) -> None:
        """Call off a pending availability drop, because the connection came back."""
        if self._offline_handle is not None:
            self._offline_handle.cancel()
            self._offline_handle = None

    def _mark_all_offline(self, reason: str) -> None:
        self._offline_handle = None
        for sink in set(self._sinks.values()):
            sink.handle_presence(online=False, reason=reason)

    def close(self) -> None:
        """Drop scheduled work. The listener task is the caller's to cancel."""
        self._cancel_offline()

    async def publish(self, vendor: str, sn: str, payload: dict[str, Any]) -> None:
        """Publish a command envelope to a device's request topic."""
        client = self._client
        if client is None or not self._connected.is_set():
            raise ZafroConnectionError("Not connected to the MQTT broker")

        user_id = self._auth.user_id
        envelope = {"user": f"app_{user_id}_server", **payload}
        topic = TOPIC_REQUEST.format(vendor=vendor, sn=sn)
        _LOGGER.debug("-> %s %s", topic, envelope)
        try:
            await client.publish(topic, json.dumps(envelope))
        except aiomqtt.MqttError as err:
            raise ZafroConnectionError(f"Publish to {topic} failed: {err}") from err

    async def wait_connected(self, timeout: float) -> None:
        """Block until the broker connection is up, or raise.

        Raises the listener's own error as soon as it stops for good, rather than
        waiting out `timeout` on a connection that is no longer being attempted.
        """
        connected = asyncio.ensure_future(self._connected.wait())
        stopped = asyncio.ensure_future(self._stopped.wait())
        try:
            await asyncio.wait(
                (connected, stopped),
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            connected.cancel()
            stopped.cancel()
        if self._connected.is_set():
            return
        if self._failure is not None:
            raise self._failure
        raise ZafroConnectionError("Timed out connecting to the broker")
