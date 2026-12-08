"""Synchronous client for the WorldTerminal hosted policy API."""

import os
import threading
import uuid
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from ._codec import pack, unpack
from .protocol import FEATURES, HEARTBEAT
from .profiles import profile as load_profile
from .schema import camera_specs, validate
from .types import ActionBatch, requested_pictures

#: the server asks, with each action result, for the pictures it needs in the next observation
PICTURES_ON_REQUEST = "pictures_on_request"


class APIError(RuntimeError):
    """The server rejected a request."""


class ConnectionLostError(RuntimeError):
    """Request outcome is uncertain. No action request is automatically replayed."""


ConnectionLost = ConnectionLostError


class Client:
    """One session, one ordered control loop, one robot profile. Use one Client per robot.

    ``profile_id`` names the robot profile (``worldterminal_sdk.PROFILE_FILES``); the endpoint must
    advertise it, and its hello names the cameras it takes (``cameras``: their sizes and whether
    depth comes along). Every observation is a :class:`~worldterminal_sdk.schema.Observation`
    checked against both before it is sent, and every action row is checked before it is returned.

    Endpoint/auth default to WORLDTERMINAL_API_URL / WORLDTERMINAL_API_TOKEN.
    Connects on construction; close or use a context manager to release resources.

    With ``pictures_on_request`` (the default) the server says, with each action result, which
    cameras the next observation needs, and only those pictures are sent: usually none after an
    action, every camera when the policy looks. A server that does not offer it gets every picture.
    Such a server may also answer with no actions and ``observe`` set: send the next observation.

    The client also asks for ``heartbeat`` and ``stop`` (see :mod:`worldterminal_sdk.protocol`). When the server
    offers the heartbeat, a thread sends one beat every ``heartbeat_s`` seconds (the interval the hello names) until
    the client is closed; a server that stops hearing them stops sending motion. When it offers ``stop``, a run
    stopped by the operator or by missed beats ends with an :class:`ActionBatch` whose ``stopped`` names the reason.
    """

    def __init__(self, profile_id, url=None, *, api_key=None, timeout=120.0, connect_timeout=30.0,
                 pictures_on_request=True):
        self.profile = load_profile(profile_id)
        url = url or os.environ.get("WORLDTERMINAL_API_URL", "")
        parsed = urlsplit(url)
        if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
            raise ValueError("set WORLDTERMINAL_API_URL or pass a ws:// or wss:// URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError(
                "pass credentials with api_key; URL credentials/query/fragment are not supported"
            )
        if timeout <= 0 or connect_timeout <= 0:
            raise ValueError("timeouts must be positive")
        token = api_key if api_key is not None else os.environ.get("WORLDTERMINAL_API_TOKEN")
        self.timeout = timeout
        self.session_id = uuid.uuid4().hex
        self.trial_id = None
        self._step = 0
        self._pictures = None  # the next observation's pictures, as the last result asked
        self._lock = threading.RLock()
        self._connection = connect(
            url,
            additional_headers={"Authorization": f"Bearer {token}"} if token else None,
            open_timeout=connect_timeout,
            close_timeout=5,
            max_size=64 * 1024 * 1024,
            compression=None,
            proxy=None,
        )
        self._socket = self._connection.__enter__()
        try:
            asked = sorted(FEATURES - ({PICTURES_ON_REQUEST} if not pictures_on_request else set()))
            self.server_info = self._request("hello", {"features": asked} if asked else {}, "hello_ack")
            offered = self.server_info.get("features")
            self.features = frozenset(asked) & frozenset(offered if isinstance(offered, list) else ())
            if self.server_info.get("worldterminal_protocol") != 1:
                raise APIError("This SDK requires WorldTerminal protocol 1 on the server")
            self.heartbeat_s = None
            if HEARTBEAT in self.features:
                beat = self.server_info.get("heartbeat_s")
                if isinstance(beat, bool) or not isinstance(beat, (int, float)) or beat <= 0:
                    raise APIError("Server hello: heartbeat_s must be a positive number of seconds")
                self.heartbeat_s = float(beat)
            if self.profile.id not in self.server_info.get("embodiments", []):
                raise APIError(f"Server does not advertise {self.profile.id}")
            try:
                #: name -> CameraSpec: the picture size and depth the service takes from each camera
                self.cameras = camera_specs(self.server_info.get("cameras"), self.profile)
            except ValueError as error:
                raise APIError(f"Server hello: {error}") from None
        except BaseException:
            if self._socket is not None:
                self._socket.close()
            self._socket = None
            raise
        self._closing = threading.Event()
        if self.heartbeat_s is not None:
            threading.Thread(target=self._beat, name="worldterminal-heartbeat", daemon=True).start()

    def _beat(self):
        """One-way beats on their own schedule: a long wait for an action must not hold them back."""
        while not self._closing.wait(self.heartbeat_s):
            try:
                self._socket.send(pack(self._frame(HEARTBEAT, {})))
            except (ConnectionClosed, AttributeError):
                return  # the connection is gone; the next request reports it

    def _frame(self, kind, payload):
        return {
            "message_type": kind,
            "message_id": uuid.uuid4().hex,
            "evaluation_id": self.session_id,
            "trial_id": self.trial_id,
            "step": self._step,
            "payload": payload,
        }

    def _request(self, kind, payload, expected):
        with self._lock:
            if self._socket is None:
                raise ConnectionLost("client is closed; create a new session")
            frame = self._frame(kind, payload)
            data = pack(frame)  # serialization errors do not change the connection
            try:
                self._socket.send(data)
                reply = unpack(self._socket.recv(timeout=self.timeout))
                if (
                    reply.get("message_id") != frame["message_id"]
                    or reply.get("evaluation_id") != self.session_id
                ):
                    raise ValueError("API response does not match the request")
                if reply.get("message_type") == "error":
                    raise APIError(
                        str(reply.get("payload", {}).get("message", "API request failed"))
                    )
                if reply.get("message_type") != expected:
                    raise ValueError("unexpected API response type")
                return reply.get("payload", {})
            except APIError:
                raise
            except Exception as error:
                self._socket.close()
                self._socket = None
                raise ConnectionLost("API connection failed; request was not replayed") from error

    def reset(self):
        """Start a fresh episode in this session."""
        with self._lock:
            self.trial_id = uuid.uuid4().hex
            self._step = 0
            self._pictures = None
            return self._request("reset", {"trial_id": self.trial_id}, "reset_result").get("result")

    def _call(self, method, observation=None):
        if self.trial_id is None:
            raise RuntimeError("call reset() before starting an episode")
        payload = {"func_name": method}
        if observation is not None:
            payload["obs"] = observation
        return self._request("call", payload, "call_result").get("result")

    def update_observation(self, observation):
        """Check and send a fresh observation without polling for an action."""
        validate(observation, self.profile, self.cameras)
        data = observation.to_wire()
        with self._lock:
            request, self._pictures = self._pictures, None
            data["cameras"] = requested_pictures(data["cameras"], request)
            return self._call("update_obs", data)

    def poll(self):
        """Wait for the next action batch without resending an observation."""
        with self._lock:
            result = self._call("get_action")
            self._step += 1
            batch = ActionBatch.from_wire(result, self.profile)
            if not batch.waiting:
                self._pictures = result.get("observe") if PICTURES_ON_REQUEST in self.features else None
            return batch

    def step(self, observation):
        """Send one observation and return actions, waiting, observe, or done.

        If waiting, call poll() without resending the same observation; if observe, step() again
        with a fresh observation.
        """
        with self._lock:
            self.update_observation(observation)
            return self.poll()

    def end(self, result=None):
        """Report the caller's outcome; done alone must not be reported as success."""
        with self._lock:
            if self.trial_id is None:
                raise RuntimeError("no active episode")
            payload = dict(result or {})
            payload["trial_id"] = self.trial_id
            response = self._request("trial_end", payload, "trial_end_ack").get("result")
            self.trial_id = None
            return response

    def close(self):
        """Release the hosted session and local connection."""
        self._closing.set()
        with self._lock:
            if self._socket is not None:
                try:
                    self._socket.send(pack(self._frame("close", {})))
                except ConnectionClosed:
                    pass  # Closing an already disconnected client must be idempotent.
                finally:
                    self._socket.close()
                    self._socket = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
