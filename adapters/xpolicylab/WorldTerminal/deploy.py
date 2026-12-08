"""RoboDojo evaluation loop for WorldTerminal API v1: RoboDojo's environment as the SDK observation.

Runs in RoboDojo's evaluation client. Each step it translates the environment into the SDK
observation, sends its wire form to this policy (model.py), and applies the joint actions it gets back.
RoboDojo's configuration must emit each camera's ``intrinsic_matrix`` and ``extrinsic_matrix``
(camera-to-world; Isaac cameras look down -z, OpenGL axes), and ``depth`` in metres where the
service takes depth.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from worldterminal_sdk import Arm, Camera, Episode, Identity, Observation, Robot, pose_matrix

#: profile camera -> RoboDojo camera
CAMERAS = {"head": "cam_head", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
ARMS = ("left", "right")


def require_current_pictures() -> None:
    """The pictures must show the state they come with.

    RoboDojo renders the current physics state before it captures since
    ``env/camera_manager/capture/render_sync.py`` (commit 6e3190f); an older client hands out the frame
    rendered one observation earlier (RoboDojo issue 38).
    """
    try:
        from env.camera_manager.capture import render_sync  # noqa: F401 - RoboDojo's own
    except ImportError:
        raise RuntimeError(
            "WorldTerminal needs a RoboDojo client that renders the current state before it captures "
            "(env/camera_manager/capture/render_sync.py)"
        ) from None


def _camera(vision: dict[str, Any], name: str) -> Camera:
    view = vision[name]
    for key in ("color", "intrinsic_matrix", "extrinsic_matrix"):
        if view.get(key) is None:
            raise ValueError(f"RoboDojo sends no {key} for {name}: switch it on in the client's env_cfg")
    depth = view.get("depth")
    return Camera(np.asarray(view["color"]), view["intrinsic_matrix"], view["extrinsic_matrix"],
                  None if depth is None else np.asarray(depth, dtype=np.float32))


def _identity(task_env: Any) -> Identity:
    """The target robots' name and each arm's mount (``entity_origin_pose``: xyz, quaternion wxyz)."""
    robots = {str(robot.arm_name).removesuffix("_arm"): robot
              for robot in task_env.robot_manager.robot_list if robot.type == "target"}
    mounts = {}
    for arm in ARMS:
        pose = np.asarray(robots[arm].entity_origin_pose, dtype=np.float64).reshape(-1)
        mounts[arm] = pose_matrix(pose[:3], pose[3:])
    return Identity(str(robots[ARMS[0]].robot_name), mounts)


def observation(task_env: Any, env_idx: int = 0) -> Observation:
    """RoboDojo's environment now as the SDK observation; the policy is told no task, seed or layout."""
    raw = task_env.get_obs()
    state = raw["state"]
    arms = {arm: Arm(np.asarray(state[f"{arm}_arm_joint_state"], dtype=np.float64),
                     float(np.asarray(state[f"{arm}_ee_joint_state"]).reshape(-1)[0])) for arm in ARMS}
    cameras = {role: _camera(raw["vision"], name) for role, name in CAMERAS.items()}
    episode = Episode(int(task_env.take_action_cnt[env_idx]), int(task_env.step_lim))
    return Observation(str(raw["instruction"]), cameras, Robot(arms, _identity(task_env)), episode)


def _judge_as_it_stands(task_env: Any) -> None:
    """End an episode the program has finished: RoboDojo runs its final checks now."""

    if task_env.is_episode_end():
        return
    for env_idx in task_env.get_running_env_idx_list():
        task_env.success[env_idx] = False
    task_env.is_episode_end()


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    require_current_pictures()
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            model_client.call(func_name="update_obs", obs=observation(TASK_ENV).to_wire())
            reply = model_client.call(func_name="get_action")
            while reply["status"] == "waiting":
                reply = model_client.call(func_name="get_action")
            if reply["status"] == "done":
                break  # the program has finished
            for action in reply["actions"]:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    finally:
        _judge_as_it_stands(TASK_ENV)
        verdict = {"success": bool(TASK_ENV.success[0]), "steps": int(TASK_ENV.take_action_cnt[0])}
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001 - the trial stands whether or not it was heard
            print(f"[WorldTerminal] the verdict did not reach the policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(
            f"RoboDojo started {num_envs} environments; WorldTerminal drives one conversation per "
            "environment.  Keep eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
