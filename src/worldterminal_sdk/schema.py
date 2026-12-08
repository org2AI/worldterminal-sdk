"""The observation every client sends and the action row every client applies, defined once.

An adapter translates its simulator or robot into an :class:`Observation` and each action row
back into its own controls; nothing else crosses the API. :func:`validate` checks an observation
against the robot's :class:`~worldterminal_sdk.profiles.Profile` and the cameras the service
asks for, and :func:`parse_rows` checks action rows; the client calls both, so every field is
checked in one place and a missing required field fails before anything is sent or executed.

Units and frames:

- ``Camera.rgb`` is (H, W, 3) uint8 with rows top-down; ``intrinsics`` is the 3x3 pinhole matrix
  of that picture; ``cam_to_world`` is the 4x4 camera-to-world pose in the benchmark's world frame
  with OpenGL camera axes (the camera looks down its own -z, +y up); ``depth_m`` is optional
  (H, W) metres along the optical axis.
- ``Arm.joints`` are radians in the profile's joint order; ``Arm.gripper`` is the measured
  opening, 0 closed to 1 open. ``Target`` (an action row's arm) uses the same units: absolute
  joint targets and the commanded opening.
- ``Identity.mounts`` is, per arm, the 4x4 pose of the arm's root link in the world frame.
- ``Episode.step`` counts the actions applied so far and ``step_limit`` is the benchmark's
  budget; ``task`` and ``seed`` name the episode for the service's log and never select a setup.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

#: right-multiplies an OpenCV-axes camera pose (+z forward, +y down) into OpenGL axes, and back
OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass(frozen=True)
class Camera:
    rgb: Any
    intrinsics: Any
    cam_to_world: Any
    depth_m: Any = None


@dataclass(frozen=True)
class Arm:
    joints: Any
    gripper: float


@dataclass(frozen=True)
class Identity:
    embodiment: str
    mounts: Mapping[str, Any]


@dataclass(frozen=True)
class Robot:
    arms: Mapping[str, Arm]
    identity: Identity


@dataclass(frozen=True)
class Episode:
    step: int
    step_limit: int
    task: str | None = None
    seed: int | None = None


@dataclass(frozen=True)
class Observation:
    instruction: str
    cameras: Mapping[str, Camera]
    robot: Robot
    episode: Episode

    def to_wire(self):
        """The wire mapping: the same names as the fields; ``depth_m``, ``task`` and ``seed`` only when set."""
        cameras = {}
        for name, camera in self.cameras.items():
            view = {"rgb": camera.rgb, "intrinsics": camera.intrinsics, "cam_to_world": camera.cam_to_world}
            if camera.depth_m is not None:
                view["depth_m"] = camera.depth_m
            cameras[name] = view
        episode = {"step": self.episode.step, "step_limit": self.episode.step_limit}
        for key in ("task", "seed"):
            if getattr(self.episode, key) is not None:
                episode[key] = getattr(self.episode, key)
        return {
            "instruction": self.instruction,
            "cameras": cameras,
            "robot": {
                "arms": {name: {"joints": arm.joints, "gripper": arm.gripper} for name, arm in self.robot.arms.items()},
                "identity": {"embodiment": self.robot.identity.embodiment, "mounts": dict(self.robot.identity.mounts)},
            },
            "episode": episode,
        }

    @classmethod
    def from_wire(cls, data):
        """The observation of a wire mapping (one adapter process hands it to another); see :func:`validate`."""
        robot, episode = _field(data, "robot", "observation"), _field(data, "episode", "observation")
        identity = _field(robot, "identity", "robot")
        return cls(
            instruction=_field(data, "instruction", "observation"),
            cameras={
                name: Camera(_field(view, "rgb", f"cameras.{name}"), _field(view, "intrinsics", f"cameras.{name}"),
                             _field(view, "cam_to_world", f"cameras.{name}"), view.get("depth_m"))
                for name, view in _field(data, "cameras", "observation").items()
            },
            robot=Robot(
                arms={
                    name: Arm(_field(arm, "joints", f"robot.arms.{name}"), _field(arm, "gripper", f"robot.arms.{name}"))
                    for name, arm in _field(robot, "arms", "robot").items()
                },
                identity=Identity(_field(identity, "embodiment", "robot.identity"),
                                  _field(identity, "mounts", "robot.identity")),
            ),
            episode=Episode(_field(episode, "step", "episode"), _field(episode, "step_limit", "episode"),
                            episode.get("task"), episode.get("seed")),
        )


@dataclass(frozen=True)
class Target:
    """One arm of an action row: absolute joint targets (radians) and the commanded opening (0..1)."""

    joints: Any
    gripper: float


@dataclass(frozen=True)
class CameraSpec:
    """What the service asks of one camera: the picture size and whether depth comes with it."""

    height: int
    width: int
    depth: bool


def _field(mapping, key, path):
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{path}: expected a mapping")
    if key not in mapping:
        raise ValueError(f"{path}.{key}: missing")
    return mapping[key]


def _vector(value, size, path):
    vector = np.asarray(value, dtype=np.float64) if _numeric(value) else None
    if vector is None or vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{path}: expected {size} finite numbers")
    return vector


def _numeric(value):
    try:
        return np.asarray(value).dtype.kind in "iuf"
    except (TypeError, ValueError):
        return False


def _unit(value, path):
    if isinstance(value, bool) or not _numeric(value) or np.ndim(value) != 0:
        raise ValueError(f"{path}: expected one number")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{path}: expected 0 (closed) to 1 (open), got {number}")
    return number


def _rigid(value, path):
    pose = np.asarray(value, dtype=np.float64) if _numeric(value) else None
    if pose is None or pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{path}: expected a finite 4x4 pose")
    rotation = pose[:3, :3]
    if not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4):
        raise ValueError(f"{path}: expected a rigid pose")
    return pose


def _integer(value, path, low):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f"{path}: expected an integer of at least {low}")
    return int(value)


def _camera(camera, spec, path):
    if not isinstance(camera, Camera):
        raise ValueError(f"{path}: expected a Camera")
    rgb = np.asarray(camera.rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError(f"{path}.rgb: expected uint8 (H, W, 3), got {rgb.shape} {rgb.dtype}")
    if spec is not None and rgb.shape[:2] != (spec.height, spec.width):
        raise ValueError(f"{path}.rgb: the service takes {spec.height}x{spec.width}, got {rgb.shape[0]}x{rgb.shape[1]}")
    intrinsics = np.asarray(camera.intrinsics, dtype=np.float64) if _numeric(camera.intrinsics) else None
    if intrinsics is None or intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError(f"{path}.intrinsics: expected a finite 3x3 matrix")
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0 or not np.allclose(intrinsics[2], [0, 0, 1]):
        raise ValueError(f"{path}.intrinsics: expected positive focal lengths and a last row of 0, 0, 1")
    _rigid(camera.cam_to_world, f"{path}.cam_to_world")
    if camera.depth_m is None:
        if spec is not None and spec.depth:
            raise ValueError(f"{path}.depth_m: missing; the service takes depth from this camera")
        return
    depth = np.asarray(camera.depth_m)
    if depth.dtype.kind != "f" or depth.shape != rgb.shape[:2]:
        raise ValueError(f"{path}.depth_m: expected float metres of shape {rgb.shape[:2]}, got {depth.shape} {depth.dtype}")


def validate(observation, profile, cameras=None):
    """Check ``observation`` against ``profile`` and the service's ``cameras`` (name -> :class:`CameraSpec`).

    Raises ``ValueError`` naming the first field that is missing or wrong.
    """
    if not isinstance(observation, Observation):
        raise ValueError("expected an Observation")
    if not isinstance(observation.instruction, str):
        raise ValueError("instruction: expected a string")
    if not isinstance(observation.cameras, Mapping) or set(observation.cameras) != set(profile.cameras):
        raise ValueError(f"cameras: expected {', '.join(profile.cameras)}")
    for name in profile.cameras:
        _camera(observation.cameras[name], None if cameras is None else cameras[name], f"cameras.{name}")
    robot = observation.robot
    if not isinstance(robot, Robot) or not isinstance(robot.arms, Mapping) or set(robot.arms) != set(profile.arms):
        raise ValueError(f"robot.arms: expected {', '.join(profile.arms)}")
    for name, size in profile.arms.items():
        arm = robot.arms[name]
        if not isinstance(arm, Arm):
            raise ValueError(f"robot.arms.{name}: expected an Arm")
        _vector(arm.joints, size, f"robot.arms.{name}.joints")
        _unit(arm.gripper, f"robot.arms.{name}.gripper")
    identity = robot.identity
    if not isinstance(identity, Identity):
        raise ValueError("robot.identity: expected an Identity")
    if not isinstance(identity.embodiment, str) or not identity.embodiment.strip():
        raise ValueError("robot.identity.embodiment: expected the loaded robot's name")
    if not isinstance(identity.mounts, Mapping) or set(identity.mounts) != set(profile.arms):
        raise ValueError(f"robot.identity.mounts: expected {', '.join(profile.arms)}")
    for name in profile.arms:
        _rigid(identity.mounts[name], f"robot.identity.mounts.{name}")
    episode = observation.episode
    if not isinstance(episode, Episode):
        raise ValueError("episode: expected an Episode")
    limit = _integer(episode.step_limit, "episode.step_limit", 1)
    if _integer(episode.step, "episode.step", 0) > limit:
        raise ValueError("episode.step: beyond episode.step_limit")
    if episode.task is not None and (not isinstance(episode.task, str) or not episode.task.strip()):
        raise ValueError("episode.task: expected a nonempty string or None")
    if episode.seed is not None:
        _integer(episode.seed, "episode.seed", -(2**63))


def parse_rows(rows, profile):
    """Action rows from the wire, each ``{arm: {"joints": [...], "gripper": g}}`` naming every arm."""
    parsed = []
    for index, row in enumerate(rows):
        path = f"actions[{index}]"
        if not isinstance(row, Mapping) or set(row) != set(profile.arms):
            raise ValueError(f"{path}: expected {', '.join(profile.arms)}")
        parsed.append({
            name: Target(_vector(_field(row[name], "joints", f"{path}.{name}"), size, f"{path}.{name}.joints"),
                         _unit(_field(row[name], "gripper", f"{path}.{name}"), f"{path}.{name}.gripper"))
            for name, size in profile.arms.items()
        })
    return tuple(parsed)


def camera_specs(advertised, profile):
    """The service's cameras from its hello: ``{name: {"shape": [h, w], "depth": bool}}`` for every profile camera."""
    if not isinstance(advertised, Mapping) or set(advertised) != set(profile.cameras):
        raise ValueError(f"the service's cameras: expected {', '.join(profile.cameras)}")
    specs = {}
    for name in profile.cameras:
        spec = advertised[name]
        shape = _field(spec, "shape", f"cameras.{name}")
        depth = _field(spec, "depth", f"cameras.{name}")
        if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in shape)):
            raise ValueError(f"cameras.{name}.shape: expected [height, width]")
        if not isinstance(depth, bool):
            raise ValueError(f"cameras.{name}.depth: expected true or false")
        specs[name] = CameraSpec(shape[0], shape[1], depth)
    return specs


def opengl_pose(cam_to_world_opencv):
    """The OpenGL-axes camera-to-world pose of an OpenCV-axes one."""
    pose = np.asarray(cam_to_world_opencv, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"expected a 4x4 camera pose, got {pose.shape}")
    return pose @ OPENCV_TO_OPENGL


def pose_matrix(xyz, quaternion_wxyz):
    """The 4x4 pose of a position and a unit quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(quaternion_wxyz, dtype=np.float64) / np.linalg.norm(quaternion_wxyz)
    pose = np.eye(4)
    pose[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    pose[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return pose
