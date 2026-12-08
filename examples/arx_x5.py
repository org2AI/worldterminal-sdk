"""Run one observation/action loop on a two-arm ARX X5 with a connected driver.

The driver supplies:

- ``picture(camera)``: an (H, W, 3) uint8 RGB picture, rows top-down, at the size the service takes;
- ``calibration(camera)``: its 3x3 intrinsics and 4x4 camera-to-world pose (OpenGL camera axes);
- ``arm(name)``: six joint angles in radians and the measured gripper opening, 0 closed to 1 open;
- ``mount(name)``: the 4x4 pose of the arm's base in the world frame;
- ``apply(row)``, ``stopped()`` and ``outcome()``.

Configure WORLDTERMINAL_API_URL and WORLDTERMINAL_API_TOKEN for the hosted service.
The calling control loop owns sampling cadence, hardware stops and the measured outcome.
"""

from worldterminal_sdk import Arm, Camera, Client, Episode, Identity, Observation, Robot


def observe(driver, profile, instruction, step, step_limit):
    cameras = {name: Camera(driver.picture(name), *driver.calibration(name)) for name in profile.cameras}
    arms = {name: Arm(*driver.arm(name)) for name in profile.arms}
    identity = Identity("ARX-X5", {name: driver.mount(name) for name in profile.arms})
    return Observation(instruction, cameras, Robot(arms, identity), Episode(step, step_limit))


def run(driver, instruction, step_limit=1000):
    with Client("arx_x5/joint-v1") as client:
        client.reset()
        steps = 0
        while not driver.stopped() and steps < step_limit:
            batch = client.step(observe(driver, client.profile, instruction, steps, step_limit))
            while batch.waiting and not driver.stopped():
                batch = client.poll()
            if batch.done or driver.stopped():
                break
            for row in batch.actions:
                if driver.stopped() or steps == step_limit:
                    break
                driver.apply(row)
                steps += 1
        client.end(driver.outcome())
