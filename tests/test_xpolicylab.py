"""XPolicyLab's translation: RoboDojo's environment into the schema, action rows into XPolicyLab joint actions."""

import sys
import types
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
from conftest import SHAPE, observation, row, sent_observations, serve_endpoint
from worldterminal_sdk import CameraSpec, profile, validate
from worldterminal_sdk.schema import parse_rows

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "adapters/xpolicylab/WorldTerminal"
ARX = profile("arx_x5/joint-v1")
#: RoboDojo's camera pose: camera-to-world with OpenGL axes
C2W = np.array([[1.0, 0, 0, 0.3], [0, 1.0, 0, 0], [0, 0, 1.0, 1.2], [0, 0, 0, 1.0]])
K = np.array([[5.0, 0, 4], [0, 5.0, 3], [0, 0, 1]])


def load(name):
    spec = spec_from_file_location(f"worldterminal_xpl_{name}", ADAPTER / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model_module(monkeypatch):
    """model.py with XPolicyLab's ModelTemplate as the base it subclasses."""
    template = types.ModuleType("XPolicyLab.model_template")
    template.ModelTemplate = type("ModelTemplate", (), {"__init__": lambda self: None})
    monkeypatch.setitem(sys.modules, "XPolicyLab", types.ModuleType("XPolicyLab"))
    monkeypatch.setitem(sys.modules, "XPolicyLab.model_template", template)
    return load("model")


@pytest.fixture
def render_sync(monkeypatch):
    """RoboDojo's client renders the current state before it captures."""
    names = ["env", "env.camera_manager", "env.camera_manager.capture", "env.camera_manager.capture.render_sync"]
    modules = [types.ModuleType(name) for name in names]
    for parent, child, name in zip(modules, modules[1:], names[1:]):
        setattr(parent, name.rsplit(".", 1)[1], child)
    for name, module in zip(names, modules):
        monkeypatch.setitem(sys.modules, name, module)


class RoboDojoEnv:
    """RoboDojo's task environment as deploy.py reads it; success once both arms reach 0.5 rad."""

    def __init__(self, step_lim=10, depth=False, calibrated=True):
        self.step_lim, self.depth, self.calibrated = step_lim, depth, calibrated
        self.take_action_cnt = [0]
        self.success = [False]
        self.actions = []
        self.joints = {"left": np.zeros(6), "right": np.zeros(6)}
        robot = lambda kind, arm, x: types.SimpleNamespace(  # noqa: E731
            type=kind, arm_name=arm, robot_name="ARX-X5", entity_origin_pose=[x, 0.0, 0.75, 1.0, 0, 0, 0])
        self.robot_manager = types.SimpleNamespace(robot_list=[
            robot("target", "left_arm", -0.3), robot("target", "right_arm", 0.3), robot("other", "left_arm", 9.0)])

    def get_obs(self):
        vision = {}
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            view = {"color": np.zeros((*SHAPE, 3), np.uint8)}
            if self.calibrated:
                view.update(intrinsic_matrix=K, extrinsic_matrix=C2W)
            if self.depth:
                view["depth"] = np.full(SHAPE, 0.7)
            vision[name] = view
        state = {}
        for arm, joints in self.joints.items():
            state[f"{arm}_arm_joint_state"] = joints.tolist()
            state[f"{arm}_ee_joint_state"] = [1.0]
        return {"instruction": "stack the blocks", "vision": vision, "state": state}

    def take_action(self, action):
        self.actions.append(action)
        self.take_action_cnt[0] += 1
        for arm in self.joints:
            self.joints[arm] = np.asarray(action[f"{arm}_arm_joint_state"])
        self.success[0] = all(np.allclose(joints, 0.5) for joints in self.joints.values())

    def is_episode_end(self):
        return self.success[0] or self.take_action_cnt[0] >= self.step_lim

    def get_running_env_idx_list(self):
        return [] if self.is_episode_end() else [0]


class ModelClient:
    """XPolicyLab's model client: each call reaches the policy server's Model."""

    def __init__(self, model):
        self.model, self.calls = model, []

    def call(self, func_name, obs=None):
        self.calls.append(func_name)
        if func_name == "update_obs":
            return self.model.update_obs(obs)
        if func_name == "trial_end":
            return self.model.on_trial_end(obs)
        return getattr(self.model, func_name)()


def test_a_row_becomes_xpolicylab_joint_action(model_module):
    (parsed,) = parse_rows([row(value=0.25, gripper=0.0)], ARX)
    action = model_module.xpolicylab_action(parsed)
    assert action == {"left_arm_joint_state": [0.25] * 6, "left_ee_joint_state": [0.0],
                      "right_arm_joint_state": [0.25] * 6, "right_ee_joint_state": [0.0]}


def test_the_model_needs_a_profile(model_module):
    with pytest.raises(ValueError, match="deploy.yml embodiment"):
        model_module.Model({"embodiment": None, "api_url": "ws://127.0.0.1:1"})


def test_robotwin_gets_a_list_after_waiting_and_every_picture(model_module):
    results = [{"status": "waiting", "actions": []}, {"status": "ready", "actions": [row(), row(value=0.1)]},
               {"status": "done", "actions": []}]
    with serve_endpoint(results) as (url, seen):
        model = model_module.Model({"embodiment": "arx_x5/joint-v1", "api_url": url, "bench_name": "RoboTwin"})
        try:
            model.reset()
            model.update_obs(observation().to_wire())
            actions = model.get_action()
            model.update_obs(observation(step=2).to_wire())
            assert model.get_action() == []
            model.on_trial_end({"success": False})
        finally:
            model.close()
    assert [a["left_arm_joint_state"][0] for a in actions] == [0.5, 0.1]
    hello = next(f["payload"] for f in seen if f["message_type"] == "hello")
    assert "pictures_on_request" not in hello.get("features", [])
    assert all(set(obs["cameras"]) == set(ARX.cameras) for obs in sent_observations(seen))


def test_a_wire_observation_off_profile_is_refused(model_module):
    with serve_endpoint([]) as (url, seen):
        model = model_module.Model({"embodiment": "arx_x5/joint-v1", "api_url": url})
        try:
            model.reset()
            wire = observation().to_wire()
            del wire["robot"]["arms"]["right"]
            with pytest.raises(ValueError, match="robot.arms"):
                model.update_obs(wire)
        finally:
            model.close()
    assert sent_observations(seen) == []


def test_robodojo_becomes_a_valid_observation(render_sync):
    deploy = load("deploy")
    obs = deploy.observation(RoboDojoEnv(step_lim=40, depth=True))
    validate(obs, ARX, {name: CameraSpec(*SHAPE, True) for name in ARX.cameras})
    assert set(obs.cameras) == {"head", "left_wrist", "right_wrist"}
    np.testing.assert_allclose(obs.cameras["head"].cam_to_world, C2W)
    assert obs.cameras["left_wrist"].depth_m.dtype == np.float32
    assert obs.robot.arms["left"].gripper == 1.0 and obs.robot.identity.embodiment == "ARX-X5"
    np.testing.assert_allclose(obs.robot.identity.mounts["right"][:3, 3], [0.3, 0.0, 0.75])
    np.testing.assert_allclose(obs.robot.identity.mounts["left"][:3, :3], np.eye(3))
    assert (obs.episode.step, obs.episode.step_limit, obs.episode.task, obs.episode.seed) == (0, 40, None, None)


def test_robodojo_without_calibration_stops_and_names_the_key(render_sync):
    deploy = load("deploy")
    with pytest.raises(ValueError, match="no intrinsic_matrix for cam_head: switch it on"):
        deploy.observation(RoboDojoEnv(calibrated=False))


def test_robodojo_needs_the_render_before_capture_client():
    deploy = load("deploy")
    with pytest.raises(RuntimeError, match="render_sync"):
        deploy.eval_one_episode(RoboDojoEnv(), ModelClient(None))


def test_a_robodojo_episode_over_the_wire(model_module, render_sync):
    deploy = load("deploy")
    results = [{"status": "waiting", "actions": []},
               {"status": "ready", "actions": [row(value=0.2)], "observe": {"cameras": []}},
               {"status": "ready", "actions": [row(value=0.5)], "observe": {"cameras": ["head"], "depth": False}},
               {"status": "done", "actions": []}]
    env = RoboDojoEnv(depth=True)
    hello = {"worldterminal_protocol": 1, "embodiments": ["arx_x5/joint-v1"], "features": ["pictures_on_request"],
             "cameras": {name: {"shape": list(SHAPE), "depth": True} for name in ARX.cameras}}
    with serve_endpoint(results, hello=hello) as (url, seen):
        model = model_module.Model({"embodiment": "arx_x5/joint-v1", "api_url": url, "bench_name": "RoboDojo"})
        try:
            deploy.eval_one_episode(env, ModelClient(model))
        finally:
            model.close()
    assert [a["left_arm_joint_state"][0] for a in env.actions] == [0.2, 0.5]
    sent = sent_observations(seen)
    assert [sorted(obs["cameras"]) for obs in sent] == [sorted(ARX.cameras), []]
    assert [obs["episode"] for obs in sent] == [{"step": 0, "step_limit": 10}, {"step": 1, "step_limit": 10}]
    assert next(f["payload"] for f in seen if f["message_type"] == "trial_end") | {"trial_id": None} == {
        "success": True, "steps": 2, "trial_id": None}


def test_robodojo_reports_a_failed_verdict_when_the_program_stops_early(model_module, render_sync):
    deploy = load("deploy")
    env = RoboDojoEnv()
    with serve_endpoint([{"status": "done", "actions": []}]) as (url, seen):
        model = model_module.Model({"embodiment": "arx_x5/joint-v1", "api_url": url})
        try:
            deploy.eval_one_episode(env, ModelClient(model))
        finally:
            model.close()
    verdict = next(f["payload"] for f in seen if f["message_type"] == "trial_end")
    assert verdict["success"] is False and verdict["steps"] == 0 and env.actions == []


def test_robodojo_refuses_batched_environments(render_sync):
    deploy = load("deploy")
    env = RoboDojoEnv()
    env.num_envs = 4
    with pytest.raises(RuntimeError, match="eval_batch: false"):
        deploy.eval_one_episode_batch(env, ModelClient(None))
