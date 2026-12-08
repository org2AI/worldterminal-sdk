"""Run a LIBERO episode against a WorldTerminal API v1 endpoint with the libero_franka/joint-v1 profile.

LIBERO's simulator becomes the SDK's Observation, and each action row becomes a step of
robosuite's JOINT_POSITION controller. The service's hello sets each camera's size and whether
depth is rendered.
"""

import argparse
import math
from contextlib import contextmanager, suppress
from pathlib import Path
from time import monotonic

import numpy as np
from worldterminal_sdk import Arm, Camera, Client, Episode, Identity, Observation, Robot, opengl_pose

PROFILE = "libero_franka/joint-v1"
#: profile camera -> LIBERO camera
CAMERAS = {"head": "agentview", "wrist": "robot0_eye_in_hand"}
ARM = "right"
#: JOINT_POSITION takes deltas in this range unscaled, wider than any Panda joint span
JOINT_DELTA_LIMIT = 2 * math.pi
#: JOINT_POSITION's gain (critically damped)
JOINT_KP = 200.0


class LiberoScene:
    """LIBERO's simulator read as the SDK's observation, and a target row written as a LIBERO action."""

    def __init__(self, env):
        self.env = env.env  # LIBERO's ControlEnv wraps the robosuite environment
        self.sim = self.env.sim
        self.robot = self.env.robots[0]

    def _calibration(self, name, height, width):
        """``(intrinsics, cam_to_world)`` of LIBERO camera ``name`` at this size, in LIBERO's world frame."""
        from robosuite.utils import camera_utils

        intrinsics = camera_utils.get_camera_intrinsic_matrix(self.sim, name, height, width)
        # robosuite gives the camera pose with OpenCV axes (+z forward, +y down)
        return intrinsics, opengl_pose(camera_utils.get_camera_extrinsic_matrix(self.sim, name))

    def _camera(self, raw, name):
        # robosuite renders rows bottom-up; the schema's pictures are top-down
        rgb = np.ascontiguousarray(raw[name + "_image"][::-1])
        intrinsics, pose = self._calibration(name, *rgb.shape[:2])
        depth = raw.get(name + "_depth")
        if depth is not None:
            from robosuite.utils import camera_utils

            metres = np.asarray(camera_utils.get_real_depth_map(self.sim, depth), dtype=np.float32)
            depth = np.ascontiguousarray(metres.reshape(rgb.shape[:2])[::-1])
        return Camera(rgb, intrinsics, pose, depth)

    def _opening(self, qpos):
        """The fingers' spread over its range from the simulator's joint limits: 0 closed, 1 open."""
        ranges = [self.sim.model.jnt_range[self.sim.model.joint_name2id(name)] for name in self.robot.gripper.joints]
        (low0, high0), (low1, high1) = ranges
        spread = (float(qpos[0]) - low0) + (high1 - float(qpos[1]))
        return float(np.clip(spread / ((high0 - low0) + (high1 - low1)), 0.0, 1.0))

    def _mount(self):
        """The 4x4 world pose of the arm's root body."""
        body = self.robot.robot_model.root_body
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(self.sim.data.get_body_xmat(body), dtype=np.float64).reshape(3, 3)
        pose[:3, 3] = self.sim.data.get_body_xpos(body)
        return pose

    def observation(self, raw, instruction, episode):
        arm = Arm(np.asarray(raw["robot0_joint_pos"], dtype=np.float64), self._opening(raw["robot0_gripper_qpos"]))
        identity = Identity(str(self.robot.name), {ARM: self._mount()})
        cameras = {role: self._camera(raw, name) for role, name in CAMERAS.items()}
        return Observation(instruction, cameras, Robot({ARM: arm}, identity), episode)

    @staticmethod
    def action(target, raw):
        """JOINT_POSITION applies a delta from the joints it reads at the step: the delta from the last
        observed joints puts its goal on the target. LIBERO's gripper command is -1 (open) to 1 (close)."""
        delta = np.asarray(target.joints, dtype=np.float64) - np.asarray(raw["robot0_joint_pos"], dtype=np.float64)
        if np.any(np.abs(delta) > JOINT_DELTA_LIMIT):
            raise ValueError("joint target is beyond the controller's delta range")
        return np.append(delta, 1.0 - 2.0 * float(target.gripper))


def run_episode(env, initial_state, instruction, client, max_steps, timeout, task=None, seed=None):
    env.reset()
    raw = env.set_init_state(initial_state)
    scene = LiberoScene(env)
    deadline = monotonic() + timeout
    steps = 0
    client.reset()
    try:
        while steps < max_steps:
            batch = client.step(scene.observation(raw, instruction, Episode(steps, max_steps, task, seed)))
            while batch.waiting:
                if monotonic() >= deadline:
                    raise TimeoutError("LIBERO policy wait exceeded the episode deadline")
                batch = client.poll()
            if batch.done:
                break
            for row in batch.actions:
                if monotonic() >= deadline:
                    raise TimeoutError("LIBERO episode deadline exceeded")
                raw, _, terminal, _ = env.step(scene.action(row[ARM], raw))
                steps += 1
                if terminal or env.check_success() or steps == max_steps:
                    break
            if terminal or env.check_success():
                break
        outcome = {"success": bool(env.check_success()), "steps": steps}
    except Exception:
        with suppress(Exception):
            client.end({"aborted": True, "success": False, "steps": steps})
        raise
    client.end(outcome)
    return outcome


def joint_controller_config(base):
    """robosuite 1.4's JOINT_POSITION config with unscaled deltas, gain ``JOINT_KP`` and critical damping."""
    return {**base, "input_max": JOINT_DELTA_LIMIT, "input_min": -JOINT_DELTA_LIMIT,
            "output_max": JOINT_DELTA_LIMIT, "output_min": -JOINT_DELTA_LIMIT,
            "kp": JOINT_KP, "damping_ratio": 1, "impedance_mode": "fixed", "interpolation": None}


@contextmanager
def joint_position_control():
    """While LIBERO builds its environment, its JOINT_POSITION controller config is :func:`joint_controller_config`."""
    import robosuite

    original = robosuite.load_controller_config

    def load(*args, **kwargs):
        config = original(*args, **kwargs)
        return joint_controller_config(config) if config.get("type") == "JOINT_POSITION" else config

    robosuite.load_controller_config = load
    try:
        yield
    finally:
        robosuite.load_controller_config = original


def make_env(bddl, cameras):
    """LIBERO's OffScreenRenderEnv under joint control, each camera at the size and with the depth the service takes."""
    from libero.libero.envs import OffScreenRenderEnv

    specs = [cameras[role] for role in CAMERAS]
    with joint_position_control():
        return OffScreenRenderEnv(
            bddl_file_name=str(bddl), controller="JOINT_POSITION", camera_names=list(CAMERAS.values()),
            camera_heights=[spec.height for spec in specs], camera_widths=[spec.width for spec in specs],
            camera_depths=[spec.depth for spec in specs],
        )


def main():
    from libero.libero import benchmark, get_libero_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--initial-state", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.max_steps < 1 or args.timeout <= 0 or min(args.task, args.initial_state) < 0:
        parser.error("use a positive step/time budget and non-negative indices")
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task)
    initial_state = suite.get_task_init_states(args.task)[args.initial_state]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    with Client(PROFILE) as client:
        env = make_env(bddl, client.cameras)
        try:
            env.seed(args.seed)
            print(run_episode(env, initial_state, task.language, client, args.max_steps, args.timeout,
                              task=f"{args.suite}/{task.name}", seed=args.seed))
        finally:
            env.close()


if __name__ == "__main__":
    main()
