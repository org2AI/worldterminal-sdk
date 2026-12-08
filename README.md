# WorldTerminal SDK

Python SDK for the WorldTerminal hosted policy API, with adapters for RoboDojo, LIBERO, and RoboTwin. An adapter sends an instruction, robot state and camera observations, then applies the returned actions in the benchmark environment.

## Install

Use Python 3.10 or later. Install the wheel from [SDK v0.1.0](https://github.com/org2AI/worldterminal-sdk/releases/tag/v0.1.0):

```sh
python -m pip install https://github.com/org2AI/worldterminal-sdk/releases/download/v0.1.0/worldterminal_sdk-0.1.0-py3-none-any.whl
export WORLDTERMINAL_API_URL='wss://your-policy-host.example'
# Set WORLDTERMINAL_API_TOKEN in the policy process environment if required.
```

Obtain the endpoint, credentials and supported robot/task configuration from the service operator. Installing this repository installs the client. Simulator dependencies belong in the corresponding benchmark environment.

## Run a benchmark

| Benchmark | Entry point | Validation scope |
| --- | --- | --- |
| [RoboDojo](adapters/xpolicylab/WorldTerminal/README.md) | XPolicyLab policy server and simulator client | **90.5 / 86.7%** |
| [RoboTwin 2.0](adapters/robotwin/README.md) | RoboTwin evaluation client and XPolicyLab policy server | Client-side integration for the XPolicyLab-based release. |
| [LIBERO](adapters/libero/README.md) | Single-episode Python runner | Client-side integration for the LIBERO observation and action contract. |

The service must support the chosen benchmark's cameras, state and action semantics.

## Control loop

Use one client per environment and name its robot profile: `Client("arx_x5/joint-v1")`. The endpoint must advertise the profile, and its hello names the cameras it takes, with their picture size and whether depth comes along. Start each episode with `client.reset()`. Send each fresh observation once with `client.step(observation)`. Poll on `waiting`, apply each row on `ready`, and stop on `done`. Report the outcome measured by the environment with `client.end(result)`.

Every observation is one `Observation`, checked against the profile and the service's cameras before it is sent; a missing or malformed field raises `ValueError` and nothing is sent.

| Field | Content |
| --- | --- |
| `instruction` | The task instruction. |
| `cameras[name]` | `Camera(rgb, intrinsics, cam_to_world, depth_m=None)` for every camera of the profile: (H, W, 3) uint8 RGB with rows top-down at the service's size, its 3×3 intrinsics, its 4×4 camera-to-world pose in the benchmark's world frame with OpenGL camera axes, and (H, W) depth in metres where the service takes depth. |
| `robot.arms[name]` | `Arm(joints, gripper)` for every arm of the profile: joint angles in radians in profile order, and the measured opening from 0 (closed) to 1 (open). |
| `robot.identity` | `Identity(embodiment, mounts)`: the loaded robot's name, and per arm the 4×4 pose of its base in the world frame. |
| `episode` | `Episode(step, step_limit, task=None, seed=None)`: actions applied so far, the benchmark's budget, and optionally the task and seed for the service's log; they never select a setup. |

Each action row maps every arm of the profile to a `Target(joints, gripper)`: absolute joint targets in radians and the commanded opening from 0 to 1.

The client sends only the pictures the service asked for, and depth only when it asks for depth. With each response the service says which cameras the next observation needs: usually none after an action, all of them when the policy looks at the scene. A response with status `observe` carries no rows and asks for the next observation right away; the loop below handles it as it stands. Services that do not offer this get every picture, and `Client(..., pictures_on_request=False)` turns it off.

```python
with Client("arx_x5/joint-v1") as client:
    client.reset()
    while not robot.stopped():
        batch = client.step(robot.observe())
        while batch.waiting and not robot.stopped():
            batch = client.poll()
        if batch.done or robot.stopped():
            break
        for row in batch.actions:
            robot.execute(row)
            if robot.stopped():
                break
    client.end(robot.outcome())
```

See [a bounded control loop](examples/control_loop.py) or [an ARX X5 driver](examples/arx_x5.py).

## Development

```sh
python -m pip install -e . pytest
python -m pytest
```

The SDK tests use a local WebSocket endpoint. XPolicyLab model integration tests also use the upstream ModelTemplate when XPolicyLab is installed.

## License

Licensed under the [Apache License 2.0](LICENSE). See [XPolicyLab attribution](third_party/XPolicyLab/README.md) for the adapted evaluation scripts.
