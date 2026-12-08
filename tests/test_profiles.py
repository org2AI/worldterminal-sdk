"""Packaged robot profiles: each loads, validates an observation of its own shape, and holds no private details."""

import re
from importlib.resources import files

import pytest
from conftest import SHAPE, observation, row
from worldterminal_sdk import PROFILE_FILES, CameraSpec, profile, validate
from worldterminal_sdk.schema import parse_rows

EXPECTED = {
    "arx_x5/joint-v1": ({"left": 6, "right": 6}, ("head", "left_wrist", "right_wrist")),
    "aloha_agilex/joint-v1": ({"left": 6, "right": 6}, ("head", "left_wrist", "right_wrist")),
    "libero_franka/joint-v1": ({"right": 7}, ("head", "wrist")),
}


@pytest.mark.parametrize("profile_id", sorted(PROFILE_FILES))
def test_every_profile_loads_and_validates_its_own_observation(profile_id):
    spec = profile(profile_id)
    assert (spec.arms, spec.cameras) == EXPECTED[profile_id]
    validate(observation(profile_id), spec, {name: CameraSpec(*SHAPE, False) for name in spec.cameras})
    assert set(parse_rows([row(profile_id)], spec)[0]) == set(spec.arms)


@pytest.mark.parametrize("profile_id", sorted(PROFILE_FILES))
def test_profile_files_hold_no_hosts_tokens_or_paths(profile_id):
    text = files("worldterminal_sdk").joinpath(PROFILE_FILES[profile_id]).read_text(encoding="utf-8")
    assert "\r" not in text
    assert not re.search(r"://|token|secret|password|[A-Za-z]:[\\/]|/home/|/root/|\d+\.\d+\.\d+\.\d+", text, re.I)


def test_an_observation_of_another_profile_fails():
    with pytest.raises(ValueError, match="cameras: expected head, wrist"):
        validate(observation("arx_x5/joint-v1"), profile("libero_franka/joint-v1"))
    with pytest.raises(ValueError, match="expected right"):
        parse_rows([row("arx_x5/joint-v1")], profile("libero_franka/joint-v1"))


def test_unknown_profiles_are_refused():
    with pytest.raises(ValueError, match="unknown profile"):
        profile("libero_franka/eef-v1")
