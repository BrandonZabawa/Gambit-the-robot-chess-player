import chess
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from gambit_vision import homography, sim  # noqa: E402
from gambit_vision.homography import BoardGeometry  # noqa: E402


def test_marker_centers_sit_outside_corners():
    g = BoardGeometry()
    c = homography.marker_centers_board(g)
    assert np.allclose(c[0], [-0.015, -0.015])           # a1
    assert np.allclose(c[2], [0.215, 0.215])             # h8


def test_square_centers_order():
    g = BoardGeometry()
    sq = homography.square_centers_board(g)
    assert np.allclose(sq[chess.A1], [0.0125, 0.0125])
    assert np.allclose(sq[chess.H1], [0.1875, 0.0125])
    assert np.allclose(sq[chess.E4], [0.1125, 0.0875])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_homography_recovers_square_centers(seed):
    g = homography.load_board_geometry()
    cam, style = sim.random_session(np.random.default_rng(seed))
    r = sim.Renderer(cam, style, g, seed=seed)
    img = r.render(chess.Board())
    H = homography.board_homography_from_image(img, g)
    err = homography.square_center_errors(homography.square_centers_image(H, g), r.true_square_centers())
    assert err["max_px"] < 2.0                           # acceptance: every center within 5 px
    corners = homography.board_corners_in_image(img, g)
    assert np.abs(corners - r.true_corners()).max() < 2.0


def test_missing_marker_raises():
    g = homography.load_board_geometry()
    r = sim.Renderer(geom=g)
    img = r.render(chess.Board())
    markers = homography.detect_markers(img, g)
    x0, y0 = markers[0].min(axis=0).astype(int) - 5
    x1, y1 = markers[0].max(axis=0).astype(int) + 5
    img[y0:y1, x0:x1] = 0                                # hide the a1 marker
    with pytest.raises(ValueError, match="not found"):
        homography.board_homography_from_image(img, g)


def test_grid_overlay_keeps_shape():
    g = homography.load_board_geometry()
    img = sim.Renderer(geom=g).render(chess.Board())
    H = homography.board_homography_from_image(img, g)
    out = homography.draw_grid_overlay(img, H, g)
    assert out.shape == img.shape and not np.array_equal(out, img)
