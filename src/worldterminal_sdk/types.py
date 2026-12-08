"""The service's answers: action batches and picture requests."""

from dataclasses import dataclass

from .protocol import STOP_REASONS
from .schema import parse_rows


@dataclass(frozen=True)
class ActionBatch:
    """Action rows to execute, a wait response, a request for an observation, or a stopped policy.

    Each row maps every arm of the profile to a :class:`~worldterminal_sdk.schema.Target`.
    """

    actions: tuple
    waiting: bool = False
    observe: bool = False  # no actions: the policy wants the next observation now
    stopped: str | None = None  # the reason word when the operator or the missed beats stopped the run

    @property
    def done(self):
        """The policy stopped; not a claim that the physical task succeeded. A stopped run is done too."""
        return not self.waiting and not self.observe and not self.actions

    @classmethod
    def from_wire(cls, value, profile):
        """Validate the result, rows included, before exposing any action to the caller."""
        if not isinstance(value, dict):
            raise ValueError("action result must contain status and actions")
        status, rows = value.get("status"), value.get("actions")
        if status not in ("ready", "waiting", "done", "observe", "stopped"):
            raise ValueError(f"unknown action status: {status!r}")
        if not isinstance(rows, list):
            raise ValueError("actions must be a list of action rows")
        if bool(rows) != (status == "ready"):
            raise ValueError(f"inconsistent action list for status {status!r}")
        if "observe" in value:
            if status not in ("ready", "observe"):
                raise ValueError(f"status {status!r} cannot ask for pictures")
            check_picture_request(value["observe"])
        reason = value.get("reason")
        if status == "stopped" and reason not in STOP_REASONS:
            raise ValueError(f"a stopped result names its reason, one of {', '.join(STOP_REASONS)}")
        if status != "stopped" and reason is not None:
            raise ValueError(f"status {status!r} has no reason")
        return cls(
            parse_rows(rows, profile),
            waiting=status == "waiting",
            observe=status == "observe",
            stopped=reason if status == "stopped" else None,
        )


def check_picture_request(request):
    """``None`` (every camera) or ``{"cameras": [names], "depth": bool}``."""
    if request is None:
        return
    if not isinstance(request, dict) or not {"cameras"} <= set(request) <= {"cameras", "depth"}:
        raise ValueError(f"observe must hold cameras and optional depth, got {request!r}")
    cameras = request["cameras"]
    if not isinstance(cameras, list) or not all(isinstance(name, str) for name in cameras):
        raise ValueError(f"observe.cameras must be camera names, got {cameras!r}")
    if not isinstance(request.get("depth", False), bool):
        raise ValueError("observe.depth must be true or false")


def requested_pictures(cameras, request):
    """The wire cameras ``request`` asks for, without ``depth_m`` unless it asks for depth."""
    if request is None:
        return cameras
    keep, depth = set(request["cameras"]), request.get("depth", False)
    return {
        name: view if depth else {key: value for key, value in view.items() if key != "depth_m"}
        for name, view in cameras.items()
        if name in keep
    }
