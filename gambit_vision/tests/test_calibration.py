import numpy as np
import pytest

pytest.importorskip("cv2")

from gambit_vision import calibration, sim  # noqa: E402


def test_calibration_recovers_known_intrinsics(tmp_path):
    cam = sim.Camera()
    views = sim.render_charuco_views(12, cam, np.random.default_rng(0))
    cal, used = calibration.calibrate_images(views)
    assert used >= 10
    assert cal.mean_error_px < 0.5                       # acceptance: reprojection < 0.5 px
    err = calibration.compare_intrinsics(cal.K, cam.K)
    assert max(err.values()) < 2.0                       # percent
    calibration.save_intrinsics(cal, tmp_path / "k.yaml")
    K, dist = calibration.load_intrinsics(tmp_path / "k.yaml")
    assert np.allclose(K, cal.K)


def test_calibrate_needs_three_views():
    with pytest.raises(ValueError):
        calibration.calibrate([], (640, 480))
