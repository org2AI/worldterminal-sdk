"""Protocol 1 messages beyond the control loop: the robot client's heartbeat and stop, and the operator channel.

Every frame keeps the envelope of the control loop: ``message_type``, ``message_id``, ``evaluation_id``, ``trial_id``,
``step`` and ``payload``. Both additions are offered through the hello's ``features`` and need no new protocol number:
a client that does not ask for a feature never sees it.

Robot client and service (features ``heartbeat`` and ``stop``):

- ``heartbeat``: sent by the client alone, with no reply, every ``heartbeat_s`` seconds (the hello names the
  interval). A service that misses the beats stops sending motion.
- the result of ``get_action`` may carry status ``stopped`` with a ``reason`` word: the operator stopped the run, or the
  beats ran out. No row comes with it, and the arms hold their last target.

Operator channel (the first frame of a connection is ``operator_hello``; the same endpoint, the same admission):

- operator to service, each answered by its ``*_ack`` or an ``error``: ``operator_hello``, ``attach``
  (``evaluation_id`` of the run to watch; the ack carries the history so far), ``stop``, ``submit``
  (``{"kind": "statement" | "task", "text": ...}``), ``answer`` (``{"ask_id", "text"}``) and ``frames``
  (``{"cameras": [names]}``; answered by one ``frame`` per camera that has a picture).
  ``sessions`` lists the evaluation ids; the ``attach`` ack carries the history so far (``steps``, ``calls``,
  ``says``, ``asks``, ``end``, ``stopped``) and the model ``chain`` (member names and the one that answered last).
- service to operator, unprompted: ``step`` (one step record, sent when a statement starts and again when its
  receipt is in), ``model`` (one model call), ``end`` (how the episode ended), ``timing`` (one ``step_timing`` or
  ``episode_timing`` row of the episode log), ``say`` and ``ask``.

A step record has the shape of one RUABoard agent step (one record per step, ``time_model`` and ``time_exec`` in
seconds, ``model_response`` and ``execution`` beside them) and adds what a WorldTerminal statement has.
"""

from collections.abc import Mapping

HEARTBEAT = "heartbeat"
STOP = "stop"
FEATURES = frozenset({"pictures_on_request", HEARTBEAT, STOP})

#: the reason words of a ``stopped`` result and of a stopped step
STOP_REASONS = ("operator_stop", "heartbeat_lost")

OPERATOR_HELLO = "operator_hello"
ATTACH = "attach"
SUBMIT = "submit"
ANSWER = "answer"
FRAMES = "frames"
FRAME = "frame"
STEP = "step"
SAY = "say"
ASK = "ask"
MODEL = "model"
END = "end"
TIMING = "timing"
SESSIONS = "sessions"
OPERATOR_REQUESTS = (OPERATOR_HELLO, SESSIONS, ATTACH, STOP, SUBMIT, ANSWER, FRAMES)
OPERATOR_PUSHES = (STEP, MODEL, END, TIMING, SAY, ASK, FRAME)

#: the receipt's reason words (WT_flash ``contracts.REASON_WORDS``): the exit word of a statement
REASON_WORDS = (
    "held", "placed", "target_moved", "target_out_of_view", "wrong_object", "unreachable_this_arm",
    "blocked_by_other_arm", "slipped", "dropped", "no_feasible_candidate", "budget_spent", "model_unavailable",
)

STEP_STATUSES = ("running", "done", "failed", "escalate", "stopped")
SUBMIT_KINDS = ("statement", "task")


def ack(request):
    """The type of the answer to an operator request: ``attach`` is answered by ``attach_ack``."""
    return f"{request}_ack"


def _text(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: expected a nonempty string")
    return value


def _seconds(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{path}: expected seconds, a number of at least 0")
    return float(value)


def check_step_record(record):
    """One step record of the plan log; raises ``ValueError`` naming the first field that is wrong.

    ``step`` counts statements from 1. ``status`` is ``running`` while the statement runs and, once its receipt is in,
    the receipt's result (``done``, ``failed``, ``escalate``) or ``stopped``. ``reason`` is the receipt's reason word,
    or a stop reason of ``STOP_REASONS``; it is absent for ``done`` and ``running``. ``flags``, ``tried`` and
    ``evidence`` are what the block reported with its receipt (text); ``time_perception`` is present only when the
    block measured it.
    """
    if not isinstance(record, Mapping):
        raise ValueError("step record: expected a mapping")
    index = record.get("step")
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise ValueError("step: expected an integer of at least 1")
    status = record.get("status")
    if status not in STEP_STATUSES:
        raise ValueError(f"status: expected one of {', '.join(STEP_STATUSES)}, got {status!r}")
    _text(record.get("statement"), "statement")
    _text(record.get("verb"), "verb")
    for key in ("time_model", "time_exec", "time_perception"):
        if key in record:
            _seconds(record[key], key)
    if status in ("running", "done"):
        if record.get("reason") is not None:
            raise ValueError(f"reason: a {status} step has none")
    else:
        _text(record.get("reason"), "reason")
    response, execution = record.get("model_response"), record.get("execution")
    if not isinstance(response, Mapping) or response.get("action_name") != record["verb"]:
        raise ValueError("model_response: expected a mapping whose action_name is the verb")
    if not isinstance(execution, Mapping) or not isinstance(execution.get("ok"), (bool, type(None))):
        raise ValueError("execution: expected a mapping whose ok is true, false or null while running")
    return record


def check_model_call(payload):
    """One model call: the raw ``output``, the parsed ``statements``, the answering chain ``model`` (``None`` when none
    answered, with an ``error``), ``seconds`` and ``usage`` (input, cache creation, cache read and output tokens)."""
    if not isinstance(payload, Mapping):
        raise ValueError("model call: expected a mapping")
    _seconds(payload.get("seconds"), "model.seconds")
    if not isinstance(payload.get("statements"), list) or not all(isinstance(s, str) for s in payload["statements"]):
        raise ValueError("model.statements: expected a list of statements")
    usage = payload.get("usage")
    if not isinstance(usage, Mapping) or not all(isinstance(v, int) and v >= 0 for v in usage.values()):
        raise ValueError("model.usage: expected token counts")
    if payload.get("model") is None and not payload.get("error"):
        raise ValueError("model.model: a call no chain member answered names its error")
    cost = payload.get("cost_usd")
    if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost < 0):
        raise ValueError("model.cost_usd: expected US dollars, a number of at least 0, or none when unpriced")
    return payload


def check_end_record(payload):
    """How an episode ended: the exit word ``end`` and, when the service sends one, the integer ``code`` that goes with it
    (WT_flash ``Receipt.code``). Old rows have no ``code``; a client shows the word alone and never derives a code."""
    if not isinstance(payload, Mapping) or not isinstance(payload.get("end"), str) or not payload["end"]:
        raise ValueError("end: expected the exit word")
    code = payload.get("code")
    if code is not None and (isinstance(code, bool) or not isinstance(code, int) or code < 0):
        raise ValueError("end.code: expected an integer of at least 0")
    return payload


TIMING_EVENTS = ("step_timing", "episode_timing")
#: the phase seconds a timing row may carry (WT_flash ``timing.FIELDS`` plus the totals)
TIMING_SECONDS = (
    "step_latency_s", "model_latency_s", "exec_latency_s", "perception_latency_s", "moge_latency_s", "plan_latency_s",
    "other_s", "total_s", "boot_s", "planner_build_s",
)


def check_timing_record(payload):
    """One ``step_timing`` row (``step`` from 1, its ``statement``, ``step_latency_s`` and the phase seconds) or one
    ``episode_timing`` row (``total_s`` and the phase seconds); ``event`` names which. Every ``*_s`` field is seconds."""
    if not isinstance(payload, Mapping) or payload.get("event") not in TIMING_EVENTS:
        raise ValueError(f"timing: event must be one of {TIMING_EVENTS}")
    for name in TIMING_SECONDS:
        if name in payload:
            _seconds(payload[name], f"timing.{name}")
    if payload["event"] == "step_timing":
        if isinstance(payload.get("step"), bool) or not isinstance(payload.get("step"), int) or payload["step"] < 1:
            raise ValueError("timing.step: expected a statement number from 1")
        if not isinstance(payload.get("statement"), str):
            raise ValueError("timing.statement: expected the statement text")
        _seconds(payload.get("step_latency_s"), "timing.step_latency_s")
    else:
        _seconds(payload.get("total_s"), "timing.total_s")
    return payload


def check_submit(payload):
    """``{"kind": "statement" | "task", "text": ...}``."""
    if not isinstance(payload, Mapping) or payload.get("kind") not in SUBMIT_KINDS:
        raise ValueError(f"submit.kind: expected one of {', '.join(SUBMIT_KINDS)}")
    _text(payload.get("text"), "submit.text")
    return payload


def check_answer(payload):
    """``{"ask_id": ..., "text": ...}``."""
    if not isinstance(payload, Mapping):
        raise ValueError("answer: expected a mapping")
    _text(payload.get("ask_id"), "answer.ask_id")
    _text(payload.get("text"), "answer.text")
    return payload


def check_ask(payload):
    """``{"ask_id": ..., "question": ...}``: the run waits until it is answered or stopped."""
    if not isinstance(payload, Mapping):
        raise ValueError("ask: expected a mapping")
    _text(payload.get("ask_id"), "ask.ask_id")
    _text(payload.get("question"), "ask.question")
    return payload


def check_frame(payload):
    """``{"camera": name, "step": n, "mime": "image/jpeg", "data": bytes}``."""
    if not isinstance(payload, Mapping):
        raise ValueError("frame: expected a mapping")
    _text(payload.get("camera"), "frame.camera")
    if not isinstance(payload.get("data"), (bytes, bytearray)) or not payload["data"]:
        raise ValueError("frame.data: expected the picture's bytes")
    if payload.get("mime") != "image/jpeg":
        raise ValueError("frame.mime: expected image/jpeg")
    return payload
