"""RoboTwin's XPolicyLab evaluator with RoboTwin's simulator translated into the SDK observation.

Run it from the RoboTwin root in the simulator environment, with the SDK installed there, and the
arguments of ``scripts/eval_policy_xpolicylab.py``. RoboTwin's own loop, action conversion and verdict
are unchanged; the observation it hands the policy is the SDK observation's wire form.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
from worldterminal_sdk import Arm, Camera, Episode, Identity, Observation, Robot, pose_matrix

#: profile camera -> RoboTwin camera
CAMERAS = {"head": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}
ARMS = ("left", "right")
#: RoboTwin's embodiment folders
EMBODIMENTS = ("aloha-agilex", "ARX-X5")


def _camera(cameras, role):
    name = CAMERAS[role]
    raw = cameras[name]
    for key in ("rgb", "intrinsic_cv", "cam2world_gl"):
        if raw.get(key) is None:
            raise ValueError(f"RoboTwin camera {name} has no {key}")
    depth = raw.get("depth")  # RoboTwin renders millimetres
    return Camera(np.asarray(raw["rgb"]), np.asarray(raw["intrinsic_cv"], dtype=np.float64),
                  np.asarray(raw["cam2world_gl"], dtype=np.float64),
                  None if depth is None else np.asarray(depth, dtype=np.float32) / np.float32(1000.0))


def _identity(robot):
    """The loaded embodiment (its folder name) and each arm's mount (``entity_origion_pose``: p, q wxyz)."""
    names, mounts = [], {}
    for arm in ARMS:
        path = Path(getattr(robot, f"{arm}_urdf_path"))
        names.append(next((parent.name for parent in path.parents if parent.name in EMBODIMENTS), path.parent.name))
        pose = getattr(robot, f"{arm}_entity_origion_pose")  # RoboTwin's spelling
        mounts[arm] = pose_matrix(pose.p, pose.q)
    return Identity(names[0] if names[0] == names[1] else "+".join(names), mounts)


def _measured_arm(robot, arm):
    """One arm's measured state: the six joint positions and the jaw opening, read from the simulated
    articulation (what an encoder reports), not from the drive targets RoboTwin's ``joint_action`` carries.

    The arm joints come from ``get_<arm>_arm_real_jointState`` (its last entry is the commanded jaw, dropped).
    The jaw is the first gripper joint's measured position over the embodiment's ``gripper_scale``, the same
    0 to 1 normalisation RoboTwin's ``set_gripper`` commands.
    """
    state = getattr(robot, f"get_{arm}_arm_real_jointState")()
    joints = np.asarray(state[:-1], dtype=np.float64)
    gripper = getattr(robot, f"{arm}_gripper")
    if not gripper or None in gripper:
        return Arm(joints, 0.0)
    entity = getattr(robot, f"{arm}_entity")
    qpos = entity.get_qpos()
    position = float(qpos[entity.get_active_joints().index(gripper[0][0])])
    low, high = getattr(robot, f"{arm}_gripper_scale")
    return Arm(joints, float(np.clip((position - low) / (high - low), 0.0, 1.0)))


def observation(raw, task_env, instruction, task=None, seed=None):
    """RoboTwin's raw observation and task environment as the SDK observation. Joints and jaw are measured."""
    arms = {arm: _measured_arm(task_env.robot, arm) for arm in ARMS}
    cameras = {role: _camera(raw["observation"], role) for role in CAMERAS}
    episode = Episode(int(task_env.take_action_cnt), int(task_env.step_lim), task, seed)
    return Observation(str(instruction), cameras, Robot(arms, _identity(task_env.robot)), episode)


def install(module):
    """Make the evaluator module build the SDK observation, and know each episode's task and seed."""
    prepare = module.prepare_policy_case
    case = {}

    def robotwin_obs_to_xpolicylab(raw, *, instruction=None, task_env=None, **_):
        if task_env is None:
            raise ValueError("the observation needs RoboTwin's task environment")
        text = instruction or raw.get("language") or ""
        return observation(raw, task_env, text, case.get("task"), case.get("seed")).to_wire()

    def prepare_policy_case(model_client, task_name, seed, *args, **kwargs):
        case.update(task=str(task_name), seed=int(seed))
        return prepare(model_client, task_name, seed, *args, **kwargs)

    module.robotwin_obs_to_xpolicylab = robotwin_obs_to_xpolicylab
    module.prepare_policy_case = prepare_policy_case
    return module


def load_evaluator(root):
    path = Path(root) / "scripts" / "eval_policy_xpolicylab.py"
    if not path.is_file():
        raise SystemExit(f"{path} not found: run from the RoboTwin root or set ROBOTWIN_ROOT")
    spec = importlib.util.spec_from_file_location("eval_policy_xpolicylab", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    module = install(load_evaluator(os.environ.get("ROBOTWIN_ROOT", os.getcwd())))
    sys.argv = [module.__file__, *(sys.argv[1:] if argv is None else argv)]
    parsed = module.parse_args()
    if module.parse_bool(parsed.get("eval_batch", False)):
        raise SystemExit("WorldTerminal drives one environment per client: use --eval_batch false")
    from test_render import Sapien_TEST  # RoboTwin's scripts/, on the path once the evaluator is loaded

    Sapien_TEST()
    module.main(parsed)


if __name__ == "__main__":
    main()
