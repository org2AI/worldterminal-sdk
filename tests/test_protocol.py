"""The heartbeat, the stopped result and the operator messages."""

import time

import pytest
from conftest import observation, serve_endpoint
from worldterminal_sdk import ActionBatch, APIError, Client, profile
from worldterminal_sdk.protocol import (
    STOP_REASONS,
    ack,
    check_answer,
    check_ask,
    check_frame,
    check_end_record,
    check_model_call,
    check_timing_record,
    REASON_WORDS,
    check_step_record,
    check_submit,
)

ARX = profile("arx_x5/joint-v1")
OFFER = ("pictures_on_request", "heartbeat", "stop")


def hello(**extra):
    from conftest import hello_cameras

    return {"worldterminal_protocol": 1, "embodiments": ["arx_x5/joint-v1"], "cameras": hello_cameras("arx_x5/joint-v1"),
            "features": list(OFFER), **extra}


def beats(seen):
    return [f for f in seen if f["message_type"] == "heartbeat"]


def test_the_client_beats_at_the_interval_the_hello_names_until_it_closes():
    with serve_endpoint([], hello=hello(heartbeat_s=0.05)) as (url, seen):
        with Client("arx_x5/joint-v1", url) as client:
            assert client.heartbeat_s == 0.05 and "heartbeat" in client.features
            deadline = time.monotonic() + 5
            while len(beats(seen)) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
        assert len(beats(seen)) >= 3
        assert all(b["payload"] == {} and b["evaluation_id"] == client.session_id for b in beats(seen))
        settled = len(beats(seen))
        time.sleep(0.2)
        assert len(beats(seen)) == settled


def test_a_server_without_the_heartbeat_gets_none():
    with serve_endpoint([]) as (url, seen), Client("arx_x5/joint-v1", url) as client:
        assert client.heartbeat_s is None
        time.sleep(0.1)
    assert beats(seen) == []


@pytest.mark.parametrize("beat", [None, 0, -1, True, "1"])
def test_an_offered_heartbeat_names_a_positive_interval(beat):
    extra = {} if beat is None else {"heartbeat_s": beat}
    with serve_endpoint([], hello=hello(**extra)) as (url, _), pytest.raises(APIError, match="heartbeat_s"):
        Client("arx_x5/joint-v1", url)


def test_a_stopped_result_ends_the_loop_with_its_reason():
    results = [{"status": "stopped", "actions": [], "reason": "operator_stop"}]
    with serve_endpoint(results, hello=hello(heartbeat_s=1.0)) as (url, _), Client("arx_x5/joint-v1", url) as client:
        client.reset()
        batch = client.step(observation())
        assert batch.stopped == "operator_stop" and batch.done and not batch.waiting and not batch.actions


@pytest.mark.parametrize("bad", [
    {"status": "stopped", "actions": []},
    {"status": "stopped", "actions": [], "reason": "tired"},
    {"status": "done", "actions": [], "reason": "operator_stop"},
    {"status": "stopped", "actions": [{}], "reason": "operator_stop"},
])
def test_a_stopped_result_is_checked(bad):
    with pytest.raises(ValueError):
        ActionBatch.from_wire(bad, ARX)


def step(**fields):
    record = {"step": 1, "status": "done", "statement": "pick a", "verb": "pick", "time_model": 1.5, "time_exec": 2.0,
              "model_response": {"model": "sonnet", "action_name": "pick", "action_args": {"statement": "pick a"}},
              "execution": {"ok": True, "output": "held", "error": None}}
    return {**record, **fields}


def test_a_step_record_has_the_ruaboard_step_shape():
    assert check_step_record(step())["time_model"] == 1.5
    running = step(status="running", execution={"ok": None, "output": None, "error": None})
    assert check_step_record(running)["status"] == "running"
    assert check_step_record(step(status="failed", reason="slipped"))["reason"] == "slipped"
    assert check_step_record(step(status="stopped", reason=STOP_REASONS[0]))["status"] == "stopped"
    assert check_step_record(step(time_perception=0.25))["time_perception"] == 0.25


@pytest.mark.parametrize("bad", [
    step(step=0), step(status="paused"), step(statement=" "), step(time_exec=-1), step(time_model=True),
    step(status="failed"), step(reason="held"), step(model_response={"action_name": "put"}),
    step(execution={"ok": "yes"}),
])
def test_a_wrong_step_record_names_its_field(bad):
    with pytest.raises(ValueError):
        check_step_record(bad)


def test_the_operator_payloads_are_checked():
    assert check_submit({"kind": "task", "text": "put the cup on the plate"})["kind"] == "task"
    assert check_answer({"ask_id": "a1", "text": "the red one"})["text"] == "the red one"
    assert check_ask({"ask_id": "a1", "question": "which cup?"})["question"] == "which cup?"
    assert check_frame({"camera": "head", "mime": "image/jpeg", "data": b"\xff\xd8"})["camera"] == "head"
    for check, bad in [
        (check_submit, {"kind": "shout", "text": "x"}), (check_submit, {"kind": "task", "text": ""}),
        (check_answer, {"ask_id": "a1"}), (check_ask, {"question": "q"}),
        (check_frame, {"camera": "head", "mime": "image/png", "data": b"x"}),
        (check_frame, {"camera": "head", "mime": "image/jpeg", "data": b""}),
    ]:
        with pytest.raises(ValueError):
            check(bad)
    assert ack("attach") == "attach_ack"


def test_a_model_call_record_is_checked():
    call = {"seconds": 2.5, "statements": ["pick a"], "model": "sonnet", "output": "raw",
            "usage": {"input_tokens": 1, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 3, "output_tokens": 4}}
    assert check_model_call(call)["model"] == "sonnet"
    assert check_model_call({**call, "model": None, "error": "budget_spent"})["error"] == "budget_spent"
    for bad in ({**call, "model": None}, {**call, "statements": "pick a"}, {**call, "usage": {"input_tokens": -1}},
                {**call, "seconds": "2"}):
        with pytest.raises(ValueError):
            check_model_call(bad)


def test_there_are_twelve_reason_words():
    assert len(REASON_WORDS) == 12 and len(set(REASON_WORDS)) == 12


def test_a_model_call_may_carry_its_cost():
    call = {"seconds": 1.0, "statements": [], "model": "sonnet", "usage": {"input_tokens": 1}}
    assert check_model_call({**call, "cost_usd": 0.0004})["cost_usd"] == 0.0004
    assert check_model_call({**call, "cost_usd": None})["cost_usd"] is None
    for bad in (-1, "0.1", True):
        with pytest.raises(ValueError):
            check_model_call({**call, "cost_usd": bad})


def test_a_timing_row_is_checked():
    step = {"event": "step_timing", "step": 1, "statement": "pick A", "step_latency_s": 3.0, "model_latency_s": 1.0,
            "exec_latency_s": 2.0, "env_steps": 40}
    assert check_timing_record(step)["step"] == 1
    assert check_timing_record({"event": "episode_timing", "total_s": 9.5, "boot_s": 1.0})["total_s"] == 9.5
    for bad in ({**step, "event": "other"}, {**step, "step": 0}, {**step, "statement": 3}, {**step, "plan_latency_s": -1},
                {k: v for k, v in step.items() if k != "step_latency_s"}, {"event": "episode_timing"}, [1]):
        with pytest.raises(ValueError):
            check_timing_record(bad)


def test_an_end_record_carries_an_optional_integer_code():
    assert check_end_record({"end": "budget_spent", "code": 40})["code"] == 40
    assert "code" not in check_end_record({"end": "finished", "steps_used": 3})
    for bad in ({"end": "x", "code": "40"}, {"end": "x", "code": 4.5}, {"end": "x", "code": -1}, {"end": "x", "code": True},
                {"code": 1}, {"end": ""}, [1]):
        with pytest.raises(ValueError):
            check_end_record(bad)
