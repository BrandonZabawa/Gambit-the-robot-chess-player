import chess
import chess.pgn
import numpy as np
import pytest

pytest.importorskip("cv2")

from gambit_vision import homography, sim  # noqa: E402
from gambit_vision.capture import capture_session, frame_to_probs, replay  # noqa: E402
from gambit_vision.dataset import load_manifest  # noqa: E402
from gambit_vision.labels import NUM_CLASSES, board_to_labels  # noqa: E402


def short_game():
    game = chess.pgn.Game()
    node = game
    b = chess.Board()
    for san in ["e4", "e5", "Nf3"]:
        m = b.parse_san(san)
        node = node.add_variation(m)
        b.push(m)
    return game


def test_replay_yields_every_ply():
    plies = [(p, b.fullmove_number) for p, b in replay(short_game())]
    assert [p for p, _ in plies] == [0, 1, 2, 3]


def test_capture_session_writes_contract_manifest(tmp_path):
    g = homography.load_board_geometry()
    r = sim.Renderer(geom=g, seed=1)
    res = capture_session("sim_test", [("g0", short_game())], lambda b, ply: r.render(b),
                          lambda img: homography.board_corners_in_image(img, g), tmp_path)
    assert res == {"session_id": "sim_test", "frames": 4, "skipped": 0, "crops": 256}
    df = load_manifest(tmp_path, ["sim_test"])
    assert len(df) == 256
    last = df[df["move_idx"] == 3].sort_values("square")
    board = chess.Board(last["fen"].iloc[0])
    expected = dict(zip(chess.SQUARE_NAMES, board_to_labels(board)))
    assert all(expected[s] == lab for s, lab in zip(last["square"], last["label"]))
    assert (tmp_path / "sim_test" / "raw" / "g0_000.png").exists()
    assert (tmp_path / "sim_test" / "frames" / "g0_003.png").exists()


def test_frame_to_probs_shape():
    g = homography.load_board_geometry()
    img = sim.Renderer(geom=g).render(chess.Board())

    class Uniform:
        def predict_proba(self, crops):
            assert len(crops) == 64 and crops[0].shape == (200, 100, 3)
            return np.full((len(crops), NUM_CLASSES), 1 / NUM_CLASSES)

    p = frame_to_probs(img, Uniform(), lambda im: homography.board_corners_in_image(im, g))
    assert p.shape == (64, NUM_CLASSES)
