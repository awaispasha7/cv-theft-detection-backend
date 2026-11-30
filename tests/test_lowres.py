import numpy as np
import pytest

from core.types import BBox, Frame, Track
from core.vision.pose.rtmpose import H, SPLIT, W, RtmPoseEstimator


class _Inp:
    name, shape = "input", [4, 3, H, W]


class _CornerModel:
    """Every keypoint at the crop's top-left pixel, so the result shows where the crop lay in the frame."""

    def get_inputs(self):
        return [_Inp()]

    def run(self, _, feeds):
        n = len(feeds["input"])
        sx, sy = np.zeros((n, 17, int(W * SPLIT)), np.float32), np.zeros((n, 17, int(H * SPLIT)), np.float32)
        sx[..., 0] = sy[..., 0] = 1.0
        return [sx, sy]


def _crop_corner(frame_h: int, **settings) -> tuple[float, float]:
    est = RtmPoseEstimator("", **settings)
    est.session = _CornerModel()
    frame = Frame("c", 0, 0, np.zeros((frame_h, frame_h * 4 // 3, 3), np.uint8))
    pose = est.estimate(frame, [Track("c", 1, 0, BBox(100, 100, 140, 180), 0.9, 0)])[1]
    return tuple(float(v) for v in pose.keypoints[0])


def test_pose_crop_has_more_context_below_720_lines():
    # box 40x80 centred at (120, 140): padded height 80 x 1.25 = 100 at 720 lines, 80 x 1.75 = 140 below
    assert np.allclose(_crop_corner(720), (120 - 100 * W / H / 2, 140 - 100 / 2))
    assert np.allclose(_crop_corner(1080), _crop_corner(720))
    assert np.allclose(_crop_corner(240), (120 - 140 * W / H / 2, 140 - 140 / 2))
    assert np.allclose(_crop_corner(719), _crop_corner(240))


def test_low_res_h_zero_switches_the_wider_crop_off():
    assert np.allclose(_crop_corner(240, low_res_h=0), _crop_corner(720))


def test_bad_low_res_padding_fails_at_start_not_in_the_loop():
    with pytest.raises(ValueError):
        RtmPoseEstimator("", low_res_padding=0)
