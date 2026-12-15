import cv2
import numpy as np

from grasp_background import SurveyedCarton, exposure_joints


def test_only_measured_uncovered_texture_clears_the_candidate():
    rng = np.random.default_rng(237)
    small = rng.integers(0, 255, (90, 160, 3), dtype='u1')
    rgb = cv2.resize(small, (640, 360), interpolation=cv2.INTER_LINEAR)
    k = np.array([[450., 0., 320.], [0., 450., 180.], [0., 0., 1.]])
    base = np.eye(4)
    base[:3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
    board = np.ones(rgb.shape[:2], bool)
    survey = SurveyedCarton(rgb, np.full(board.shape, .45), k, base, board, .45)
    angle = np.linspace(0, np.pi*2, 21, endpoint=False)
    shape = np.c_[160 + np.cos(angle)*11, 100 + np.sin(angle)*8]
    def matches(image):
        return survey.covers(image, shape, k, base, np.zeros(5))
    assert matches(rgb)
    blocked = rgb.copy()
    cv2.line(blocked, (318, 200), (328, 207), (42, 97, 171), 6)
    assert not matches(blocked)
    board[200, 320] = False
    assert not matches(rgb)


def test_exposures_must_be_bracketed_by_recent_encoders():
    history = [(0, [0.]), (20_000_000, [1.]), (80_000_000, [3.])]
    np.testing.assert_allclose(exposure_joints(history, 5_000_000), [.25])
    assert exposure_joints(history, 78_000_000) is None
    assert exposure_joints(history, -1) is None
