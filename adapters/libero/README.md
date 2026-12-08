# WorldTerminal for LIBERO

Install LIBERO and its MuJoCo dependencies in an environment that can run the upstream OffScreenRenderEnv example (LIBERO pins robosuite 1.4). Install this SDK in the same Python environment. Configure a WorldTerminal endpoint that serves the libero_franka/joint-v1 profile. From the SDK repository root:

```sh
python -m pip install .
# Set WORLDTERMINAL_API_URL and optionally WORLDTERMINAL_API_TOKEN
python adapters/libero/evaluate.py --suite libero_spatial --task 0 --initial-state 0 --seed 0
```

The runner loads the selected BDDL task and its recorded initial state, connects, and builds the environment with each camera at the size the service names, rendering depth where the service takes it. Each step it sends the SDK observation:

- cameras head (agentview) and wrist (robot0_eye_in_hand): RGB with rows top-down, intrinsics and camera-to-world pose in LIBERO's world frame read from the simulator, and depth in metres where rendered;
- arm right: the seven Panda joint angles and the gripper opening measured against the finger joint limits;
- identity: robosuite's robot name and the world pose of the arm's root body;
- episode: the step count, the `--max-steps` budget (default 300), the suite and task name, and the seed.

Each action row gives seven absolute joint targets in radians and a gripper opening. The runner drives LIBERO's JOINT_POSITION controller with unscaled deltas and critical damping, stepping it with the difference between each target and the last observed joints; the opening becomes LIBERO's gripper command. LIBERO evaluates success. The episode also stops after 600 seconds (`--timeout`), checked between API operations.

[Upstream LIBERO installation and task example](https://github.com/Lifelong-Robot-Learning/LIBERO#readme)
