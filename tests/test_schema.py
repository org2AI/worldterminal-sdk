"""The observation schema: one validation against the profile and the service's cameras, and the wire form."""

from dataclasses import replace

import numpy as np
import pytest
from conftest import SHAPE, observation, row
from worldterminal_sdk import (
    Arm,
    Camera,
    CameraSpec,
    Episode,
    Identity,
    Observation,
    Robot,
    opengl_pose,
    pose_matrix,
    profile,
    validate,
)
from worldterminal_sdk.schema import camera_specs, parse_rows

ARX = profile("arx_x5/joint-v1")
SPECS = {name: CameraSpec(*SHAPE, False) for name in ARX.cameras}


def with_camera(obs, name, **change):
    return replace(obs, cameras={**obs.cameras, name: replace(obs.cameras[name], **change)})


def with_arm(obs, name, **change):
    arms = {**obs.robot.arms, name: replace(obs.robot.arms[name], **change)}
    return replace(obs, robot=replace(obs.robot, arms=arms))


def test_a_complete_observation_validates():
    validate(observation(), ARX, SPECS)
    validate(observation(depth=True, task="stack_blocks", seed=3), ARX,
             {name: CameraSpec(*SHAPE, True) for name in ARX.cameras})


@pytest.mark.parametrize("broken, match", [
    (lambda o: replace(o, cameras={k: v for k, v in o.cameras.items() if k != "head"}), "cameras: expected"),
    (lambda o: with_camera(o, "head", rgb=np.zeros((6, 8, 3), np.float32)), r"cameras.head.rgb"),
    (lambda o: with_camera(o, "head", rgb=np.zeros((4, 8, 3), np.uint8)), "takes 6x8"),
    (lambda o: with_camera(o, "head", intrinsics=None), "cameras.head.intrinsics"),
    (lambda o: with_camera(o, "head", intrinsics=np.eye(4)), "cameras.head.intrinsics"),
    (lambda o: with_camera(o, "head", intrinsics=np.diag([0.0, 1, 1])), "focal"),
    (lambda o: with_camera(o, "left_wrist", cam_to_world=None), "cameras.left_wrist.cam_to_world"),
    (lambda o: with_camera(o, "left_wrist", cam_to_world=np.diag([2.0, 1, 1, 1])), "rigid"),
    (lambda o: with_camera(o, "head", depth_m=np.zeros((6, 8), np.uint16)), "depth_m"),
    (lambda o: with_camera(o, "head", depth_m=np.zeros((6, 7))), "depth_m"),
    (lambda o: with_arm(o, "left", joints=np.zeros(5)), "robot.arms.left.joints"),
    (lambda o: with_arm(o, "left", joints=[0.0] * 5 + [float("nan")]), "robot.arms.left.joints"),
    (lambda o: with_arm(o, "right", gripper=1.5), "robot.arms.right.gripper"),
    (lambda o: with_arm(o, "right", gripper=None), "robot.arms.right.gripper"),
    (lambda o: replace(o, robot=replace(o.robot, arms={"left": o.robot.arms["left"]})), "robot.arms: expected"),
    (lambda o: replace(o, robot=replace(o.robot, identity=Identity("", o.robot.identity.mounts))), "embodiment"),
    (lambda o: replace(o, robot=replace(o.robot, identity=Identity("x", {"left": np.eye(4)}))), "mounts: expected"),
    (lambda o: replace(o, robot=replace(o.robot, identity=Identity("x", {"left": np.eye(4), "right": np.eye(3)}))),
     "mounts.right"),
    (lambda o: replace(o, episode=Episode(0, 0)), "step_limit"),
    (lambda o: replace(o, episode=Episode(51, 50)), "beyond"),
    (lambda o: replace(o, episode=Episode(1.0, 50)), "episode.step"),
    (lambda o: replace(o, episode=Episode(0, 50, task="")), "episode.task"),
    (lambda o: replace(o, episode=Episode(0, 50, seed="1")), "episode.seed"),
    (lambda o: replace(o, instruction=None), "instruction"),
])
def test_a_missing_or_wrong_field_fails_loudly(broken, match):
    with pytest.raises(ValueError, match=match):
        validate(broken(observation()), ARX, SPECS)


def test_depth_is_required_where_the_service_takes_it():
    with pytest.raises(ValueError, match="cameras.head.depth_m: missing"):
        validate(observation(), ARX, {name: CameraSpec(*SHAPE, True) for name in ARX.cameras})


def test_wire_roundtrip_keeps_every_field():
    obs = observation(depth=True, task="stack_blocks", seed=2)
    wire = obs.to_wire()
    assert set(wire) == {"instruction", "cameras", "robot", "episode"}
    assert set(wire["cameras"]["head"]) == {"rgb", "intrinsics", "cam_to_world", "depth_m"}
    assert wire["episode"] == {"step": 0, "step_limit": 50, "task": "stack_blocks", "seed": 2}
    back = Observation.from_wire(wire)
    validate(back, ARX, {name: CameraSpec(*SHAPE, True) for name in ARX.cameras})
    assert back.episode == obs.episode and back.robot.identity.embodiment == "test-arm"
    assert "task" not in observation().to_wire()["episode"] and "depth_m" not in observation().to_wire()["cameras"]["head"]


@pytest.mark.parametrize("path", [("robot",), ("episode",), ("cameras", "head", "intrinsics"),
                                  ("robot", "identity", "mounts"), ("robot", "arms", "left", "gripper"),
                                  ("episode", "step_limit")])
def test_from_wire_names_the_missing_field(path):
    wire = observation().to_wire()
    holder = wire
    for key in path[:-1]:
        holder = holder[key]
    del holder[path[-1]]
    with pytest.raises(ValueError, match=r"\." + path[-1] + ": missing"):
        Observation.from_wire(wire)


def test_rows_name_every_arm_with_joint_targets_and_opening():
    targets = parse_rows([row(value=0.25, gripper=0.0)], ARX)[0]
    assert set(targets) == {"left", "right"} and targets["left"].joints.tolist() == [0.25] * 6
    assert targets["right"].gripper == 0.0
    for bad, match in (({"left": row()["left"]}, "expected left, right"),
                       ({**row(), "left": {"joints": [0.0] * 5, "gripper": 1.0}}, "left.joints"),
                       ({**row(), "left": {"joints": [0.0] * 6, "gripper": -0.1}}, "left.gripper"),
                       ({**row(), "left": {"joints": [0.0] * 6}}, "left.gripper: missing")):
        with pytest.raises(ValueError, match=match):
            parse_rows([bad], ARX)


def test_service_cameras_come_from_the_hello():
    specs = camera_specs({name: {"shape": [480, 640], "depth": name == "head"} for name in ARX.cameras}, ARX)
    assert specs["head"] == CameraSpec(480, 640, True) and specs["left_wrist"].depth is False
    for bad in (None, {"head": {"shape": [1, 1], "depth": False}},
                {name: {"shape": [480], "depth": False} for name in ARX.cameras},
                {name: {"shape": [480, 640], "depth": 1} for name in ARX.cameras}):
        with pytest.raises(ValueError):
            camera_specs(bad, ARX)


def test_pose_helpers():
    cv = np.eye(4)
    cv[:3, 3] = [1.0, 2.0, 3.0]
    gl = opengl_pose(cv)
    np.testing.assert_allclose(gl[:3, 2], [0, 0, -1]) and np.testing.assert_allclose(gl[:3, 3], [1, 2, 3])
    turn = pose_matrix([0.0, -0.65, 0.0], [0.7071068, 0.0, 0.0, 0.7071068])  # 90 degrees about z
    np.testing.assert_allclose(turn[:3, 0], [0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(turn[:3, 3], [0, -0.65, 0])


def test_dataclasses_hold_without_checking():
    camera = Camera(None, None, None)
    assert Arm([], 0.0).gripper == 0.0 and camera.depth_m is None
    assert Robot({}, Identity("x", {})).arms == {}
