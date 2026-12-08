# WorldTerminal for RoboDojo

This XPolicyLab policy connects RoboDojo to a WorldTerminal endpoint. It drives one environment per session under joint control. RoboDojo's evaluation client (deploy.py, in the simulator environment) translates the environment into the SDK observation; the policy server (model.py, in the policy environment) checks it against the robot profile in deploy.yml and turns each action row into XPolicyLab's joint action. Install the SDK in both environments.

## Install

From the RoboDojo workspace containing this XPolicyLab policy, run the installer once in the policy environment and once in the simulator environment. It downloads the wheel from [WorldTerminal SDK v0.2.1](https://github.com/org2AI/worldterminal-sdk/releases/tag/v0.2.1) and verifies its pinned SHA-256.

```sh
cd "$ROBODOJO_ROOT/XPolicyLab/policy/WorldTerminal"
conda activate policy_env && bash install.sh
conda activate sim_env && bash install.sh
```

If you are starting from the standalone SDK source instead, run `bash scripts/stage_xpolicylab.sh "$ROBODOJO_ROOT/XPolicyLab"` from its root first. This creates the policy directory above.

## Configure

The service needs every camera's calibration. In the RoboDojo client's `env_cfg/<config>.yml`, switch on `intrinsic_matrix` and `extrinsic_matrix` for cam_head, cam_left_wrist and cam_right_wrist, and `depth` where the service takes depth. Without them the client stops at the first observation and names the missing key. The client must also render the current state before it captures (RoboDojo's `env/camera_manager/capture/render_sync.py`).

`embodiment` in deploy.yml names the robot profile; arx_x5/joint-v1 is RoboDojo's ARX X5 pair.

## Evaluate

Set `WORLDTERMINAL_API_URL` and, for authenticated deployments, `WORLDTERMINAL_API_TOKEN` on the policy host. Replace the last two arguments with your policy and simulator Conda environment names.

```sh
bash eval.sh RoboDojo stack_blocks worldterminal arx_x5 joint 0 0 0 policy_env sim_env
```

The example uses seed 0 and GPU 0. Each step the client sends the observation:

- cameras head, left_wrist and right_wrist (cam_head, cam_left_wrist, cam_right_wrist): RGB, intrinsics, camera-to-world pose, and depth in metres where configured;
- arms left and right: joint angles and gripper opening (1 open);
- identity: the target robot's name and each arm's mount pose from RoboDojo's robot manager;
- episode: RoboDojo's action count and step budget. The task, seed and layout are not sent.

The client applies each joint action row in turn, asks again for actions when the service wants a new observation, and ends the episode when the program finishes. RoboDojo judges success and the client reports its verdict (`success`, `steps`) to the service. Keep `eval_batch: false`.

[Upstream RoboDojo setup](https://robodojo-benchmark.com/doc/usage/)
