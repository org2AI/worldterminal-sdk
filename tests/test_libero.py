"""LIBERO's translation: its simulator into the schema, a target row into a JOINT_POSITION step."""

import math
import sys
import types
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
from conftest import sent_observations, serve_endpoint
from worldterminal_sdk import CameraSpec, Client, Episode, Target, profile, validate

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [0.0, -0.2, 0.1, -2.0, 0.0, 1.8, 0.8]
#: the fake robosuite camera pose, OpenCV axes: looking straight down from 1.5 m
CV_POSE = np.array([[1.0, 0, 0, 0.5], [0, -1.0, 0, 0], [0, 0, -1.0, 1.5], [0, 0, 0, 1.0]])
MOUNT = np.array([[1.0, 0, 0, -0.66], [0, 1.0, 0, 0], [0, 0, 1.0, 0.91], [0, 0, 0, 1.0]])


def load_runner():
    spec = spec_from_file_location("libero_runner", ROOT / "adapters/libero/evaluate.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def fake_robosuite(monkeypatch):
    """robosuite 1.4 as the runner reads it: the controller loader and the camera functions."""
    robosuite = types.ModuleType("robosuite")

    def load_controller_config(custom_fpath=None, default_controller=None):
        if default_controller == "JOINT_POSITION":
            return {"type": "JOINT_POSITION", "input_max": 1, "input_min": -1, "output_max": 0.05,
                    "output_min": -0.05, "kp": 50, "damping_ratio": 1, "impedance_mode": "fixed",
                    "qpos_limits": None, "interpolation": None, "ramp_ratio": 0.2}
        return {"type": default_controller}

    robosuite.load_controller_config = load_controller_config
    camera_utils = types.ModuleType("robosuite.utils.camera_utils")

    def get_camera_intrinsic_matrix(sim, name, height, width):
        focal = 0.5 * height / math.tan(math.radians(45) / 2)
        return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])

    camera_utils.get_camera_intrinsic_matrix = get_camera_intrinsic_matrix
    camera_utils.get_camera_extrinsic_matrix = lambda sim, name: CV_POSE.copy()
    camera_utils.get_real_depth_map = lambda sim, depth: np.asarray(depth) * 2.0  # a stand-in conversion
    utils = types.ModuleType("robosuite.utils")
    utils.camera_utils = camera_utils
    for name, module in {"robosuite": robosuite, "robosuite.utils": utils,
                         "robosuite.utils.camera_utils": camera_utils}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return robosuite


class Sim:
    """MuJoCo's model and data as robosuite binds them: the finger ranges and the arm's root body."""

    def __init__(self):
        names = ["gripper0_finger_joint1", "gripper0_finger_joint2"]
        self.model = types.SimpleNamespace(joint_name2id=names.index,
                                           jnt_range=np.array([[0.0, 0.04], [-0.04, 0.0]]))
        self.data = types.SimpleNamespace(get_body_xpos=lambda body: MOUNT[:3, 3].copy(),
                                          get_body_xmat=lambda body: MOUNT[:3, :3].reshape(-1).copy())


class LiberoEnv:
    """LIBERO's OffScreenRenderEnv: raw observations, steps, success after two steps."""

    def __init__(self, shape=(8, 10), depth=False):
        robot = types.SimpleNamespace(name="Panda", gripper=types.SimpleNamespace(
            joints=["gripper0_finger_joint1", "gripper0_finger_joint2"]),
            robot_model=types.SimpleNamespace(root_body="robot0_base"))
        self.env = types.SimpleNamespace(sim=Sim(), robots=[robot])
        self.actions = []
        self.raw = {"robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.zeros(4),
                    "robot0_joint_pos": np.asarray(JOINTS), "robot0_gripper_qpos": np.array([0.02, -0.02])}
        for name in ("agentview", "robot0_eye_in_hand"):
            image = np.zeros((*shape, 3), np.uint8)
            image[:, :, 0] = np.arange(shape[0])[:, None]  # row index, to see the flip
            self.raw[name + "_image"] = image
            if depth:
                self.raw[name + "_depth"] = np.linspace(0.1, 0.4, shape[0])[:, None, None] * np.ones((*shape, 1))

    def reset(self):
        pass

    def set_init_state(self, initial_state):
        return self.raw

    def step(self, action):
        self.actions.append(action)
        return self.raw, 0, self.check_success(), {}

    def check_success(self):
        return len(self.actions) == 2


LIBERO = profile("libero_franka/joint-v1")


def test_the_scene_becomes_a_valid_observation():
    runner = load_runner()
    obs = runner.LiberoScene(LiberoEnv()).observation(LiberoEnv().raw, "open the drawer", Episode(3, 300, "s/t", 1))
    validate(obs, LIBERO, {"head": CameraSpec(8, 10, False), "wrist": CameraSpec(8, 10, False)})
    head = obs.cameras["head"]
    assert head.rgb[0, 0, 0] == 7 and head.rgb[-1, 0, 0] == 0  # rows top-down
    np.testing.assert_allclose(head.cam_to_world, CV_POSE @ np.diag([1.0, -1.0, -1.0, 1.0]))
    np.testing.assert_allclose(head.cam_to_world[:3, 2], [0, 0, 1])  # looking down: the camera's +z points up
    assert head.intrinsics[0, 2] == 5 and head.depth_m is None
    arm = obs.robot.arms["right"]
    assert arm.joints.tolist() == JOINTS and arm.gripper == pytest.approx(0.5)
    assert obs.robot.identity.embodiment == "Panda"
    np.testing.assert_allclose(obs.robot.identity.mounts["right"], MOUNT)
    assert obs.episode == Episode(3, 300, "s/t", 1)


def test_rendered_depth_goes_in_metres_top_down():
    runner = load_runner()
    env = LiberoEnv(depth=True)
    depth = runner.LiberoScene(env).observation(env.raw, "x", Episode(0, 10)).cameras["wrist"].depth_m
    assert depth.shape == (8, 10) and depth.dtype == np.float32
    assert depth[0, 0] == pytest.approx(0.8) and depth[-1, 0] == pytest.approx(0.2)  # metres, rows flipped


def test_a_target_becomes_a_joint_position_step():
    runner = load_runner()
    raw = LiberoEnv().raw
    action = runner.LiberoScene.action(Target(np.add(JOINTS, 0.05), 1.0), raw)
    np.testing.assert_allclose(action[:7], 0.05)
    assert action.shape == (8,) and action[7] == -1.0  # open
    assert runner.LiberoScene.action(Target(np.asarray(JOINTS), 0.0), raw)[7] == 1.0  # close
    with pytest.raises(ValueError, match="delta range"):
        runner.LiberoScene.action(Target(np.full(7, 10.0), 1.0), raw)


def test_an_episode_over_the_wire():
    runner = load_runner()
    hello = {"worldterminal_protocol": 1, "embodiments": ["libero_franka/joint-v1"],
             "cameras": {"head": {"shape": [8, 10], "depth": False}, "wrist": {"shape": [8, 10], "depth": True}}}
    row = {"right": {"joints": list(np.add(JOINTS, 0.1)), "gripper": 0.0}}
    results = [{"status": "ready", "actions": [row]}, {"status": "ready", "actions": [row]}]
    env = LiberoEnv(depth=True)
    with serve_endpoint(results, hello=hello) as (url, seen), Client("libero_franka/joint-v1", url) as client:
        outcome = runner.run_episode(env, None, "open the drawer", client, 10, 10, task="libero_goal/t", seed=4)
    assert outcome == {"success": True, "steps": 2}
    sent = sent_observations(seen)
    assert [obs["episode"] for obs in sent] == [{"step": 0, "step_limit": 10, "task": "libero_goal/t", "seed": 4},
                                                {"step": 1, "step_limit": 10, "task": "libero_goal/t", "seed": 4}]
    assert set(sent[0]["cameras"]) == {"head", "wrist"} and "depth_m" in sent[0]["cameras"]["wrist"]
    np.testing.assert_allclose(env.actions[0][:7], 0.1) and np.testing.assert_allclose(env.actions[0][7], 1.0)
    assert next(f["payload"] for f in seen if f["message_type"] == "trial_end")["success"] is True


def test_a_service_size_the_scene_does_not_render_stops_before_sending():
    runner = load_runner()
    hello = {"worldterminal_protocol": 1, "embodiments": ["libero_franka/joint-v1"],
             "cameras": {"head": {"shape": [480, 640], "depth": False}, "wrist": {"shape": [480, 640], "depth": False}}}
    with serve_endpoint([], hello=hello) as (url, seen), Client("libero_franka/joint-v1", url) as client:
        with pytest.raises(ValueError, match="takes 480x640"):
            runner.run_episode(LiberoEnv(), None, "x", client, 10, 10)
    assert sent_observations(seen) == []
    assert next(f["payload"] for f in seen if f["message_type"] == "trial_end")["aborted"] is True


def test_make_env_renders_what_the_service_takes_under_joint_control(fake_robosuite, monkeypatch):
    runner = load_runner()
    built = []

    class OffScreenRenderEnv:
        def __init__(self, bddl_file_name, controller="OSC_POSE", **kwargs):
            # LIBERO's ControlEnv: suite.load_controller_config(default_controller=controller)
            built.append((sys.modules["robosuite"].load_controller_config(default_controller=controller), kwargs))

    envs = types.ModuleType("libero.libero.envs")
    envs.OffScreenRenderEnv = OffScreenRenderEnv
    for name, module in {"libero": types.ModuleType("libero"), "libero.libero": types.ModuleType("libero.libero"),
                         "libero.libero.envs": envs}.items():
        monkeypatch.setitem(sys.modules, name, module)
    original = fake_robosuite.load_controller_config
    runner.make_env("task.bddl", {"head": CameraSpec(480, 640, False), "wrist": CameraSpec(240, 320, True)})
    config, kwargs = built[0]
    assert kwargs == {"camera_names": ["agentview", "robot0_eye_in_hand"], "camera_heights": [480, 240],
                      "camera_widths": [640, 320], "camera_depths": [False, True]}
    assert config["type"] == "JOINT_POSITION" and config["kp"] == 200.0 and config["interpolation"] is None
    assert config["input_max"] == config["output_max"] == -config["input_min"] == 2 * math.pi
    assert fake_robosuite.load_controller_config is original  # restored after the build
