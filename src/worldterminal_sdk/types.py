"""Public observation and action containers; robot drivers stay with the caller."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Observation:
    """State/vision keys and action units follow the selected server's robot contract.

    Color images are RGB uint8 arrays. Camera names, joint order and units must
    match the endpoint; this container does not perform robot calibration.
    """

    state: Mapping[str, Any]
    vision: Mapping[str, Any]
    instruction: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self):
        """Return the wire observation without changing numeric arrays."""
        return {
            "state": dict(self.state),
            "vision": dict(self.vision),
            "instruction": self.instruction,
            "additional_info": dict(self.metadata),
        }


@dataclass(frozen=True)
class ActionBatch:
    """Actions to execute, a wait response, a request for an observation, or a stopped policy."""

    actions: tuple[dict[str, Any], ...]
    waiting: bool = False
    observe: bool = False  # no actions: the policy wants the next observation now

    @property
    def done(self):
        """The policy stopped; not a claim that the physical task succeeded."""
        return not self.waiting and not self.observe and not self.actions

    @classmethod
    def from_wire(cls, value):
        """Validate the result before exposing any action to the caller."""
        if not isinstance(value, dict):
            raise ValueError("action result must contain status and actions")
        status, rows = value.get("status"), value.get("actions")
        if status not in ("ready", "waiting", "done", "observe"):
            raise ValueError(f"unknown action status: {status!r}")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("actions must be a list of action dictionaries")
        if bool(rows) != (status == "ready"):
            raise ValueError(f"inconsistent action list for status {status!r}")
        if "observe" in value:
            if status not in ("ready", "observe"):
                raise ValueError(f"status {status!r} cannot ask for pictures")
            check_picture_request(value["observe"])
        return cls(tuple(rows), waiting=status == "waiting", observe=status == "observe")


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


def requested_pictures(vision, request):
    """The views ``request`` asks for: its cameras, colour only unless it asks for depth."""
    if request is None:
        return vision
    keep = set(request["cameras"])
    depth = request.get("depth", False)
    views = {}
    for name, view in vision.items():
        if name not in keep:
            continue
        if not depth and isinstance(view, Mapping):
            view = {key: value for key, value in view.items() if key != "depth"}
        views[name] = view
    return views
