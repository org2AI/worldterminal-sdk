"""XPolicyLab policy for the WorldTerminal hosted API.

The evaluator's side (deploy.py for RoboDojo, adapters/robotwin/evaluate.py for RoboTwin) sends the
SDK observation in its wire form; this policy hands it to the client, which checks it against the
profile named in deploy.yml, and turns each target row into XPolicyLab's joint action.
"""

from typing import Any

from worldterminal_sdk import Client, Observation
from XPolicyLab.model_template import ModelTemplate


def xpolicylab_action(row):
    """One target row as XPolicyLab's joint action: per arm its joint targets and its gripper opening (1 open)."""
    action = {}
    for arm, target in row.items():
        action[f"{arm}_arm_joint_state"] = [float(value) for value in target.joints]
        action[f"{arm}_ee_joint_state"] = [float(target.gripper)]
    return action


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        cfg = dict(model_cfg or {})
        if not cfg.get("embodiment"):
            raise ValueError("deploy.yml embodiment: name the robot profile, e.g. arx_x5/joint-v1")
        self.robotwin = str(cfg.get("bench_name", "")).casefold() == "robotwin"
        # RoboTwin's loop takes an empty action list as the end: it gets every picture
        self.client = Client(cfg["embodiment"], cfg.get("api_url"),
                             timeout=float(cfg.get("api_request_timeout_s") or 120),
                             connect_timeout=float(cfg.get("api_connect_seconds") or 30),
                             pictures_on_request=not self.robotwin)

    def reset(self):
        return self.client.reset()

    def update_obs(self, obs):
        return self.client.update_observation(Observation.from_wire(obs))

    def get_action(self):
        batch = self.client.poll()
        if self.robotwin:
            while batch.waiting:
                batch = self.client.poll()
            return [xpolicylab_action(row) for row in batch.actions]
        status = "waiting" if batch.waiting else "observe" if batch.observe else "ready" if batch.actions else "done"
        return {"status": status, "actions": [xpolicylab_action(row) for row in batch.actions]}

    def on_trial_end(self, result=None):
        return self.client.end(result)

    def close(self):
        self.client.close()

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("one WorldTerminal client per environment; eval_batch=false")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("one WorldTerminal client per environment; eval_batch=false")
