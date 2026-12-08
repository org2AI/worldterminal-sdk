# Changelog

## 0.2.1

### Fixed

- The RoboTwin adapter now reports the measured arm joints and gripper opening, not the drive targets.

## 0.2.0

One observation schema for every adapter. This release breaks the 0.1.0 API and needs a service that speaks it.

### Added

- `Observation`: `cameras` (per camera RGB with rows top-down, intrinsics, camera-to-world pose with OpenGL axes, optional depth in metres), `robot` (per arm joints and gripper opening 0 closed to 1 open, plus `identity`: embodiment and each arm's mount pose), `episode` (step, step limit, optional task and seed) and the instruction. `validate()` checks it against the robot profile and the cameras the service takes, naming the first missing or malformed field.
- Robot profiles name their arms and cameras: `arx_x5/joint-v1`, `aloha_agilex/joint-v1` and `libero_franka/joint-v1` (`profile()`, `PROFILE_FILES`).
- The service's hello names the profiles it serves and each camera's picture size and depth (`Client.cameras`).
- Action rows name every arm: `{arm: {"joints": [...], "gripper": opening}}`, parsed into `Target`s.
- `opengl_pose()` and `pose_matrix()` for adapters that convert simulator poses.
- LIBERO runs under robosuite's JOINT_POSITION controller, renders each camera at the size the service takes, and sends robosuite's calibration, depth, the arm's mount, the step budget, the task and the seed.
- RoboTwin: `adapters/robotwin/evaluate.py` runs RoboTwin's XPolicyLab evaluator with its observation translated into the schema.

### Changed

- `Client(profile_id, url=None, ...)` takes the profile first and checks that the endpoint serves it.
- `Client.step()` and `Client.update_observation()` take an `Observation`; `Client.poll()` returns an `ActionBatch` of `Target` rows.
- RoboDojo: deploy.py sends the schema, needs each camera's `intrinsic_matrix` and `extrinsic_matrix` switched on in the client's env_cfg, and reports the verdict as `success` and `steps`. deploy.yml must name the profile in `embodiment`.
- RoboTwin runs through the runner above in place of RoboTwin's `scripts/eval_policy.sh`, with the SDK installed in the simulator environment too.

### Removed

- The 0.1.0 observation (`state`, `vision`, `metadata`), `embodiment.arx_x5()` / `JointProfile` and the camera-name remapping.
- `Client(url, embodiment=...)` and `Client.get_action()`.
- LIBERO's 7-value OSC action rows and its fixed 128x128 pictures.
- RoboDojo's `additional_info.worldterminal` status keys and its debug environment path.

## 0.1.0

First release: the hosted policy client and the RoboDojo, RoboTwin and LIBERO adapters.
