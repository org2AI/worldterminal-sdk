"""Robot profiles: the arms (joint counts) and camera names an observation and an action row carry."""

import json
from dataclasses import dataclass
from importlib.resources import files

#: profile id -> the packaged JSON file that defines it
PROFILE_FILES = {
    "arx_x5/joint-v1": "arx_x5.json",
    "aloha_agilex/joint-v1": "aloha_agilex.json",
    "libero_franka/joint-v1": "libero_franka.json",
}


@dataclass(frozen=True)
class Profile:
    id: str
    arms: dict
    cameras: tuple


def profile(profile_id):
    """The packaged profile ``profile_id``."""
    if profile_id not in PROFILE_FILES:
        raise ValueError(f"unknown profile {profile_id!r}; known: {', '.join(PROFILE_FILES)}")
    data = json.loads(files(__package__).joinpath(PROFILE_FILES[profile_id]).read_text(encoding="utf-8"))
    if set(data) != {"id", "arms", "cameras"} or data["id"] != profile_id:
        raise ValueError(f"profile {profile_id}: expected id, arms and cameras")
    arms, cameras = data["arms"], data["cameras"]
    if not arms or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in arms.values()):
        raise ValueError(f"profile {profile_id}: arms are names with positive joint counts")
    if not cameras or len(set(cameras)) != len(cameras) or not all(isinstance(c, str) and c for c in cameras):
        raise ValueError(f"profile {profile_id}: cameras are distinct names")
    return Profile(profile_id, dict(arms), tuple(cameras))
