"""A local endpoint and schema observations for the SDK tests."""

import threading
from contextlib import contextmanager

import numpy as np
import pytest
from websockets.sync.server import serve
from worldterminal_sdk import Arm, Camera, Episode, Identity, Observation, Robot, profile
from worldterminal_sdk._codec import pack, unpack

SHAPE = (6, 8)


def hello_cameras(profile_id, shape=SHAPE, depth=False):
    return {name: {"shape": list(shape), "depth": depth} for name in profile(profile_id).cameras}


def observation(profile_id="arx_x5/joint-v1", *, step=0, limit=50, shape=SHAPE, depth=False, task=None, seed=None):
    """A valid observation of ``profile_id``: every camera, every arm, a mount per arm."""
    spec = profile(profile_id)
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 1.0]
    cameras = {
        name: Camera(np.zeros((*shape, 3), np.uint8), np.array([[5.0, 0, 4], [0, 5.0, 3], [0, 0, 1]]), pose,
                     np.full(shape, 0.9, np.float32) if depth else None)
        for name in spec.cameras
    }
    arms = {name: Arm(np.zeros(size), 1.0) for name, size in spec.arms.items()}
    identity = Identity("test-arm", {name: np.eye(4) for name in spec.arms})
    return Observation("move to the marker", cameras, Robot(arms, identity), Episode(step, limit, task, seed))


def row(profile_id="arx_x5/joint-v1", value=0.5, gripper=1.0):
    return {name: {"joints": [value] * size, "gripper": gripper} for name, size in profile(profile_id).arms.items()}


@contextmanager
def serve_endpoint(results, *, profile_id="arx_x5/joint-v1", features=("pictures_on_request",), hello=None,
                   drop=False, wrong_id=False, close_after_reset=False):
    """A controllable endpoint: hello advertises ``profile_id`` and its cameras; get_action answers ``results``."""
    seen, answers = [], iter(results)
    hello = hello if hello is not None else {
        "worldterminal_protocol": 1, "embodiments": [profile_id], "cameras": hello_cameras(profile_id),
        "features": list(features)}

    def handler(ws):
        for wire in ws:
            frame = unpack(wire)
            seen.append(frame)
            kind, payload = frame["message_type"], frame["payload"]
            if kind == "close":
                return
            if kind == "heartbeat":
                continue  # one-way: no reply
            if drop and kind == "call":
                ws.close()
                return
            response = dict(hello) if kind == "hello" else {}
            if kind == "call" and payload["func_name"] == "get_action":
                response["result"] = next(answers)
            reply = {"hello": "hello_ack", "reset": "reset_result", "call": "call_result",
                     "trial_end": "trial_end_ack"}[kind]
            message = {**frame, "message_type": reply, "payload": response}
            if wrong_id:
                message["message_id"] = "other-request"
            ws.send(pack(message))
            if close_after_reset and kind == "reset":
                ws.close()
                return

    server = serve(handler, "127.0.0.1", 0, max_size=None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}", seen
    finally:
        server.shutdown()
        thread.join(5)


def sent_observations(seen):
    return [f["payload"]["obs"] for f in seen
            if f["message_type"] == "call" and f["payload"]["func_name"] == "update_obs"]


@pytest.fixture
def endpoint():
    return serve_endpoint
