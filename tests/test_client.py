"""Independent SDK protocol and failure handling tests."""

import msgpack
import numpy as np
import pytest
from conftest import hello_cameras, observation, row, sent_observations, serve_endpoint
from worldterminal_sdk import ActionBatch, APIError, Client, ConnectionLost, profile
from worldterminal_sdk._codec import pack, unpack

ARX = profile("arx_x5/joint-v1")
READY = {"status": "ready", "actions": [row()]}


def test_observation_roundtrip_is_lossless_across_two_episodes():
    with serve_endpoint([READY, READY]) as (url, seen), Client("arx_x5/joint-v1", url) as client:
        for _ in range(2):
            client.reset()
            obs = observation()
            batch = client.step(obs)
            assert batch.actions[0]["left"].joints.tolist() == [0.5] * 6
            sent = sent_observations(seen)[-1]
            np.testing.assert_array_equal(sent["cameras"]["head"]["rgb"], obs.cameras["head"].rgb)
            np.testing.assert_array_equal(sent["robot"]["identity"]["mounts"]["left"], np.eye(4))
            assert sent["episode"] == {"step": 0, "step_limit": 50}
            client.end({"success": True})
        ids = [f["trial_id"] for f in seen if f["message_type"] == "reset"]
        assert len(set(ids)) == 2


def test_an_invalid_observation_is_never_sent():
    with serve_endpoint([]) as (url, seen), Client("arx_x5/joint-v1", url) as client:
        client.reset()
        with pytest.raises(ValueError, match="cameras.head.rgb: the service takes 6x8"):
            client.step(observation(shape=(4, 4)))
    assert sent_observations(seen) == []


def test_invalid_rows_never_reach_the_caller():
    bad = {"status": "ready", "actions": [{"left": row()["left"]}]}
    with serve_endpoint([bad]) as (url, _), Client("arx_x5/joint-v1", url) as client:
        client.reset()
        with pytest.raises(ValueError, match="actions\\[0\\]: expected left, right"):
            client.step(observation())


@pytest.mark.parametrize("hello, match", [
    ({"worldterminal_protocol": 2, "embodiments": ["arx_x5/joint-v1"]}, "protocol 1"),
    ({"worldterminal_protocol": 1, "embodiments": ["other/joint-v1"]}, "does not advertise"),
    ({"worldterminal_protocol": 1, "embodiments": ["arx_x5/joint-v1"]}, "cameras"),
    ({"worldterminal_protocol": 1, "embodiments": ["arx_x5/joint-v1"],
      "cameras": {"head": {"shape": [6, 8], "depth": False}}}, "cameras"),
])
def test_the_hello_must_name_the_profile_and_its_cameras(hello, match):
    with serve_endpoint([], hello=hello) as (url, _), pytest.raises(APIError, match=match):
        Client("arx_x5/joint-v1", url)


def test_the_client_knows_the_service_cameras():
    hello = {"worldterminal_protocol": 1, "embodiments": ["arx_x5/joint-v1"],
             "cameras": hello_cameras("arx_x5/joint-v1", (480, 640), depth=True)}
    with serve_endpoint([], hello=hello) as (url, _), Client("arx_x5/joint-v1", url) as client:
        assert (client.cameras["head"].height, client.cameras["head"].width, client.cameras["head"].depth) == (480, 640, True)


def test_unknown_profiles_are_refused_before_connecting():
    with pytest.raises(ValueError, match="unknown profile"):
        Client("franka/eef-v1", "ws://127.0.0.1:9")


def test_dropped_action_request_is_not_replayed():
    with serve_endpoint([], drop=True) as (url, seen), Client("arx_x5/joint-v1", url) as client:
        client.reset()
        with pytest.raises(ConnectionLost):
            client.poll()
        assert len([f for f in seen if f["message_type"] == "call"]) == 1
        with pytest.raises(ConnectionLost):
            client.poll()


def test_mismatched_response_rejected():
    with serve_endpoint([], wrong_id=True) as (url, _), pytest.raises(ConnectionLost):
        Client("arx_x5/joint-v1", url)


def test_object_array_and_pickle_wire_rejected():
    with pytest.raises(TypeError):
        pack({"data": np.array([object()], dtype=object)})
    with pytest.raises(ValueError):
        unpack(msgpack.packb({b"nd": True, b"type": "|O", b"data": b"not-pickle", b"shape": [1]}))


def test_wait_is_not_done_and_empty_actions_do_not_claim_success():
    assert ActionBatch.from_wire({"status": "waiting", "actions": []}, ARX).waiting
    assert not ActionBatch.from_wire({"status": "waiting", "actions": []}, ARX).done
    assert ActionBatch.from_wire({"status": "done", "actions": []}, ARX).done


def test_closed_connection_does_not_mask_caller_error():
    from websockets.exceptions import ConnectionClosed

    with (
        serve_endpoint([], close_after_reset=True) as (url, _),
        pytest.raises(ValueError, match="caller error"),
        Client("arx_x5/joint-v1", url) as client,
    ):
        client.reset()
        with pytest.raises(ConnectionClosed):
            client._socket.recv(timeout=1)
        raise ValueError("caller error")


@pytest.mark.parametrize("bad", [[], {}, {"status": "ready", "actions": []},
    {"status": "done", "actions": [row()]}, {"status": "waiting", "actions": [row()]},
    {"status": "other", "actions": []}, {"status": "ready", "actions": [1]}])
def test_invalid_action_response(bad):
    with pytest.raises(ValueError):
        ActionBatch.from_wire(bad, ARX)


def _sent_cameras(seen):
    return [sorted(obs["cameras"]) for obs in sent_observations(seen)]


def test_pictures_go_only_as_the_last_result_asked():
    results = [
        {"status": "ready", "actions": [row()], "observe": {"cameras": []}},
        {"status": "waiting", "actions": []},
        {"status": "observe", "actions": [], "observe": {"cameras": ["left_wrist"], "depth": True}},
        {"status": "observe", "actions": [], "observe": None},
        {"status": "ready", "actions": [row()], "observe": {"cameras": ["head"]}},
        {"status": "done", "actions": []},
    ]
    with serve_endpoint(results) as (url, seen), Client("arx_x5/joint-v1", url) as client:
        assert seen[0]["payload"] == {"features": ["heartbeat", "pictures_on_request", "stop"]}
        assert client.features == {"pictures_on_request"}
        client.reset()
        assert len(client.step(observation(depth=True)).actions) == 1  # the first observation: everything
        batch = client.step(observation(depth=True))  # state only
        assert batch.waiting and not batch.done
        batch = client.poll()
        assert batch.observe and not batch.done and not batch.actions
        assert client.step(observation(depth=True)).observe  # left_wrist with depth
        assert len(client.step(observation(depth=True)).actions) == 1  # every camera
        assert client.step(observation(depth=True)).done  # head, colour only
        sent = [obs["cameras"] for obs in sent_observations(seen)]
    everything = ["head", "left_wrist", "right_wrist"]
    assert _sent_cameras(seen) == [everything, [], ["left_wrist"], everything, ["head"]]
    assert "depth_m" in sent[2]["left_wrist"] and "depth_m" not in sent[4]["head"]
    assert all("robot" in obs and "episode" in obs for obs in sent_observations(seen))


def test_a_server_without_the_feature_gets_every_picture():
    results = [{"status": "ready", "actions": [row()], "observe": {"cameras": []}}, {"status": "done", "actions": []}]
    with serve_endpoint(results, features=()) as (url, seen), Client("arx_x5/joint-v1", url) as client:
        assert client.features == frozenset()
        client.reset()
        client.step(observation())
        client.step(observation())
    assert _sent_cameras(seen) == [["head", "left_wrist", "right_wrist"]] * 2


def test_opting_out_of_pictures_on_request_sends_every_picture():
    results = [{"status": "ready", "actions": [row()], "observe": {"cameras": []}}, {"status": "done", "actions": []}]
    with serve_endpoint(results) as (url, seen), Client("arx_x5/joint-v1", url, pictures_on_request=False) as client:
        assert seen[0]["payload"] == {"features": ["heartbeat", "stop"]} and client.features == frozenset()
        client.reset()
        client.step(observation())
        client.step(observation())
    assert _sent_cameras(seen) == [["head", "left_wrist", "right_wrist"]] * 2


def test_reset_forgets_a_pending_request():
    results = [{"status": "ready", "actions": [row()], "observe": {"cameras": []}}, {"status": "done", "actions": []}]
    with serve_endpoint(results) as (url, seen), Client("arx_x5/joint-v1", url) as client:
        client.reset()
        client.step(observation())
        client.reset()
        client.step(observation())
    assert _sent_cameras(seen) == [["head", "left_wrist", "right_wrist"]] * 2


@pytest.mark.parametrize("bad", [
    {"status": "observe", "actions": [row()]},
    {"status": "waiting", "actions": [], "observe": None},
    {"status": "done", "actions": [], "observe": {"cameras": []}},
    {"status": "ready", "actions": [row()], "observe": {"cameras": "head"}},
    {"status": "observe", "actions": [], "observe": {"cameras": [], "depth": 1}},
    {"status": "observe", "actions": [], "observe": {"cameras": [], "zoom": 2}},
])
def test_invalid_picture_requests(bad):
    with pytest.raises(ValueError):
        ActionBatch.from_wire(bad, ARX)
