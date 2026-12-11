import numpy as np
import pytest

from sentinel.geometry import parse_zone, point_in_polygon, to_pixels, torso_angle


def test_parse_zone_and_point_in_polygon():
    zone = to_pixels(parse_zone("0,0; 1,0; 1,1; 0,1"), 100, 100)
    assert point_in_polygon(50, 50, zone)
    assert not point_in_polygon(150, 50, zone)


def test_parse_zone_rejects_bad_input():
    with pytest.raises(ValueError):
        parse_zone("0,0;1,1")
    with pytest.raises(ValueError):
        parse_zone("0,0;2,0;1,1")


def _keypoints(shoulder, hip):
    k, c = np.zeros((17, 2)), np.zeros(17)
    k[5] = k[6] = shoulder
    k[11] = k[12] = hip
    c[[5, 6, 11, 12]] = 1.0
    return k, c


def test_torso_angle_upright_vs_lying():
    assert torso_angle(*_keypoints((50, 20), (50, 60))) < 10
    assert torso_angle(*_keypoints((20, 50), (60, 52))) > 80
