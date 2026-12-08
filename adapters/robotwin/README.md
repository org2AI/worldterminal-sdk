# WorldTerminal for RoboTwin 2.0

Use the RoboTwin release with its XPolicyLab submodule (reference revision ea8b21121ebb3cd201ff5b3fe361944ac94eda3f). Install RoboTwin, its simulator assets and XPolicyLab following the upstream guide, and use a WorldTerminal endpoint that serves the aloha_agilex/joint-v1 profile (RoboTwin's aloha-agilex, as in demo_clean).

Stage the shared WorldTerminal policy, name the profile in its deploy.yml, and install the SDK in the policy environment. From the SDK repository root:

```sh
bash scripts/stage_xpolicylab.sh "$ROBOTWIN_ROOT/XPolicyLab"
cd "$ROBOTWIN_ROOT/XPolicyLab/policy/WorldTerminal"
sed -i 's|^embodiment: .*|embodiment: aloha_agilex/joint-v1|' deploy.yml
conda activate policy_env && bash install.sh
# Set WORLDTERMINAL_API_URL and optionally WORLDTERMINAL_API_TOKEN here
bash setup_eval_policy_server.sh RoboTwin adjust_bottle worldterminal arx_x5 joint 0 0 policy_env 19000
```

In a second terminal, install the SDK in the simulator environment too and run one episode with this repository's runner, which takes the arguments of RoboTwin's `scripts/eval_policy_xpolicylab.py`:

```sh
conda activate sim_env && bash "$ROBOTWIN_ROOT/XPolicyLab/policy/WorldTerminal/install.sh"
cd "$ROBOTWIN_ROOT"
python "$SDK_ROOT/adapters/robotwin/evaluate.py" --task_name adjust_bottle --task_config demo_clean \
  --env_cfg_type arx_x5 --policy_name WorldTerminal --host localhost --port 19000 \
  --protocol ws --eval_batch false --test_num 1 --seed 0 \
  --additional_info ckpt_name=worldterminal,action_type=joint
```

The runner keeps RoboTwin's loop, action conversion and verdict, and hands the policy the SDK observation:

- cameras head, left_wrist and right_wrist (head_camera, left_camera, right_camera): RGB, intrinsics (`intrinsic_cv`), camera-to-world pose with OpenGL axes (`cam2world_gl`), and depth in metres where the task config renders it;
- arms left and right: joint angles and gripper opening (1 open) from RoboTwin's joint state;
- identity: the embodiment folder of the loaded URDFs and each arm's mount pose;
- episode: RoboTwin's action count and step budget, the task name and the seed.

The policy polls waiting responses internally and returns each ready batch as a joint-action list. If the policy stops early, RoboTwin treats the empty list as a failed rollout. RoboTwin judges success and reports its verdict to the service. The `arx_x5` argument selects RoboTwin's XPolicyLab layout; the simulator embodiment is selected by task_config.

[Official installation and evaluation commands](https://github.com/RoboTwin-Platform/RoboTwin#5-evaluate-policies-via-xpolicylab)
