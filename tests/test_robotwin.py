"""RoboTwin's translation: its evaluator's raw observation into the schema."""

import sys
import types
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
from conftest import SHAPE
from worldterminal_sdk import CameraSpec, Observation, profile, validate

ROOT = Path(__file__).resolve().parents[1]
ALOHA = profile("aloha_agilex/joint-v1")
SPECS = {name: CameraSpec(*SHAPE, False) for name in ALOHA.cameras}


def load_runner():
    spec = spec_from_file_location("robotwin_runner", ROOT / "adapters/robotwin/evaluate.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Pose:
    def __init__(self, p, q):
        self.p, self.q = p, q


class Joint:
    """A fake articulation joint: only identity matters."""


class Entity:
    def __init__(self, joints, qpos):
        self.joints, self.qpos = joints, qpos

    def get_active_joints(self):
        return self.joints

    def get_qpos(self):
        return np.asarray(self.qpos)


def measured_arm(robot, arm, joints, jaw, scale=(0.0, 0.04)):
    """A fake RoboTwin arm whose measured state is ``joints`` and ``jaw`` (metres)."""
    arm_joints, finger = [Joint() for _ in joints], Joint()
    setattr(robot, f"{arm}_entity", Entity(arm_joints + [finger], [*joints, jaw]))
    setattr(robot, f"{arm}_gripper", [(finger, 1.0, 0.0)])
    setattr(robot, f"{arm}_gripper_scale", list(scale))
    # RoboTwin's own reader: measured joints, then the COMMANDED jaw as the last entry
    setattr(robot, f"get_{arm}_arm_real_jointState", lambda: [*joints, 99.0])


def task_env(tmp_path, embodiments=("aloha-agilex", "aloha-agilex")):
    robot = types.SimpleNamespace()
    for arm, x, embodiment in zip(("left", "right"), (-0.3, 0.3), embodiments):
        urdf = tmp_path / "assets" / "embodiments" / embodiment / "urdf" / "arm.urdf"
        setattr(robot, f"{arm}_urdf_path", str(urdf))
        setattr(robot, f"{arm}_entity_origion_pose", Pose([x, -0.65, 0.0], [0.70710678, 0.0, 0.0, 0.70710678]))
    measured_arm(robot, "left", [0.2] * 6, 0.01)
    measured_arm(robot, "right", [-0.2] * 6, 0.04)
    return types.SimpleNamespace(robot=robot, take_action_cnt=5, step_lim=400)


def raw_observation(depth=True):
    cameras = {}
    for index, name in enumerate(("head_camera", "left_camera", "right_camera")):
        pose = np.eye(4)
        pose[:3, 3] = [0.0, index, 1.0]
        cameras[name] = {"rgb": np.zeros((*SHAPE, 3), np.uint8), "intrinsic_cv": np.array([[5.0, 0, 4], [0, 5, 3], [0, 0, 1]]),
                         "extrinsic_cv": np.zeros((3, 4)), "cam2world_gl": pose}
        if depth:
            cameras[name]["depth"] = np.full(SHAPE, 750.0)
    joints = {"left_arm": np.full(6, 0.1), "left_gripper": 1.0, "right_arm": np.full(6, -0.1), "right_gripper": 0.25}
    return {"observation": cameras, "joint_action": joints, "language": "lift the bottle"}


def fake_evaluator():
    """The two functions of RoboTwin's scripts/eval_policy_xpolicylab.py the runner replaces or wraps."""
    module = types.ModuleType("fake_eval_policy_xpolicylab")
    module.cases = []
    module.robotwin_obs_to_xpolicylab = lambda *args, **kwargs: pytest.fail("RoboTwin's own vision dict was built")
    module.prepare_policy_case = lambda client, task_name, seed, instruction, action_type: module.cases.append(task_name)
    return module


def test_robotwin_becomes_a_valid_observation(tmp_path):
    runner = load_runner()
    obs = runner.observation(raw_observation(), task_env(tmp_path), "lift the bottle", "adjust_bottle", 3)
    validate(obs, ALOHA, {name: CameraSpec(*SHAPE, True) for name in ALOHA.cameras})
    assert set(obs.cameras) == {"head", "left_wrist", "right_wrist"}
    np.testing.assert_allclose(obs.cameras["right_wrist"].cam_to_world[:3, 3], [0, 2, 1])
    assert obs.cameras["head"].depth_m.dtype == np.float32 and np.allclose(obs.cameras["head"].depth_m, 0.75)
    # the measured state, not raw["joint_action"]'s targets (0.1 / -0.1 joints, 1.0 / 0.25 jaw)
    assert obs.robot.arms["right"].gripper == 1.0 and obs.robot.arms["left"].gripper == 0.25
    assert obs.robot.arms["left"].joints.tolist() == [0.2] * 6 and obs.robot.arms["right"].joints.tolist() == [-0.2] * 6
    identity = obs.robot.identity
    assert identity.embodiment == "aloha-agilex"
    np.testing.assert_allclose(identity.mounts["left"][:3, 3], [-0.3, -0.65, 0.0])
    np.testing.assert_allclose(identity.mounts["left"][:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6)
    assert obs.episode.step == 5 and obs.episode.step_limit == 400
    assert (obs.episode.task, obs.episode.seed) == ("adjust_bottle", 3)


def test_a_stalled_arm_and_a_held_block_read_as_measured(tmp_path):
    """The drive targets say closed and moved; the articulation says the jaw is stopped open on a block."""
    runner = load_runner()
    env = task_env(tmp_path)
    measured_arm(env.robot, "left", [0.5] * 6, 0.02)  # jaw stalled half open on the block
    raw = raw_observation()
    raw["joint_action"]["left_arm"], raw["joint_action"]["left_gripper"] = np.full(6, 1.5), 0.0  # commanded
    arm = runner.observation(raw, env, "x").robot.arms["left"]
    assert arm.joints.tolist() == [0.5] * 6 and arm.gripper == 0.5


def test_mixed_arms_name_both_embodiments(tmp_path):
    runner = load_runner()
    obs = runner.observation(raw_observation(), task_env(tmp_path, ("aloha-agilex", "ARX-X5")), "x")
    assert obs.robot.identity.embodiment == "aloha-agilex+ARX-X5"


def test_a_camera_without_calibration_is_refused(tmp_path):
    runner = load_runner()
    raw = raw_observation()
    del raw["observation"]["left_camera"]["cam2world_gl"]
    with pytest.raises(ValueError, match="left_camera has no cam2world_gl"):
        runner.observation(raw, task_env(tmp_path), "x")


def test_the_evaluator_hands_the_policy_the_wire_observation(tmp_path):
    runner = load_runner()
    module = runner.install(fake_evaluator())
    module.prepare_policy_case(None, "adjust_bottle", 7, "x", "joint")
    wire = module.robotwin_obs_to_xpolicylab(raw_observation(depth=False), task_env=task_env(tmp_path), frequency=30)
    assert module.cases == ["adjust_bottle"]  # RoboTwin's own case hook still runs
    obs = Observation.from_wire(wire)
    validate(obs, ALOHA, SPECS)
    assert obs.instruction == "lift the bottle"
    assert wire["episode"] == {"step": 5, "step_limit": 400, "task": "adjust_bottle", "seed": 7}
    assert str(tmp_path) not in repr(wire)  # no client file paths on the wire
    with pytest.raises(ValueError, match="task environment"):
        module.robotwin_obs_to_xpolicylab(raw_observation())


def test_the_runner_drives_the_evaluator_through_its_globals(tmp_path, monkeypatch):
    """main() loads scripts/eval_policy_xpolicylab.py, and RoboTwin's own loop picks up the translation."""
    runner = load_runner()
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "test_render.py").write_bytes(b"def Sapien_TEST():\n    pass\n")
    (scripts / "eval_policy_xpolicylab.py").write_bytes(
        b"import sys\n"
        b"from pathlib import Path\n"
        b"sys.path.insert(0, str(Path(__file__).parent))\n"
        b"SEEN = []\n"
        b"def parse_bool(v):\n    return str(v).lower() == 'true'\n"
        b"def parse_args():\n"
        b"    return {'eval_batch': sys.argv[sys.argv.index('--eval_batch') + 1]}\n"
        b"def robotwin_obs_to_xpolicylab(observation, *, instruction=None, env_idx=0, frequency=30, task_env=None):\n"
        b"    raise AssertionError('not replaced')\n"
        b"def prepare_policy_case(client, task_name, seed, instruction, action_type):\n    pass\n"
        b"def main(args):\n"
        b"    prepare_policy_case(None, 'adjust_bottle', 2, 'x', 'joint')\n"
        b"    SEEN.append(robotwin_obs_to_xpolicylab(RAW, instruction='lift', task_env=TASK_ENV))\n")
    monkeypatch.setenv("ROBOTWIN_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "eval_policy_xpolicylab", raising=False)
    monkeypatch.delitem(sys.modules, "test_render", raising=False)
    original = runner.load_evaluator

    def load(root):
        module = original(root)
        module.TASK_ENV, module.RAW = task_env(tmp_path), raw_observation()
        return module

    monkeypatch.setattr(runner, "load_evaluator", load)
    runner.main(["--eval_batch", "false"])
    (wire,) = sys.modules["eval_policy_xpolicylab"].SEEN
    assert wire["episode"]["task"] == "adjust_bottle" and wire["instruction"] == "lift"
    with pytest.raises(SystemExit, match="eval_batch false"):
        runner.main(["--eval_batch", "true"])
