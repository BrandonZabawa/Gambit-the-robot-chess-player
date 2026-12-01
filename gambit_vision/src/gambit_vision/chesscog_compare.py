"""M4: compare against the pretrained chesscog system on my own board.

chesscog (github.com/georg-wolflein/chesscog, Wolflein & Arandjelovic 2021) is a
comparison baseline only; nothing in the Gambit pipeline depends on it.

Workflow:
    1. run_chesscog_to_csv() on the RAW (unwarped) camera frames of the test sessions
       -> CSV with columns session_id, frame_id, fen_chesscog
    2. evaluate.evaluate_model writes results/<run_name>/boards.csv
       (session_id, frame_id, fen_true, fen_pred, fen_pred_repaired, ...)
    3. compare() joins both into results/<run_name>/chesscog_vs_ours.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import chess
import numpy as np


CHESSCOG_INSTALL_HELP = """chesscog is not installed (it is only needed for the comparison baseline).
Install it, ideally in a separate virtualenv because it pins its own torch/torchvision:
    pip install chesscog
    python -m chesscog.occupancy_classifier.download_model
    python -m chesscog.piece_classifier.download_model
Then re-run. See https://github.com/georg-wolflein/chesscog for details."""


def _load_recognizer():
    """Import chesscog lazily and build its ChessRecognizer (loads models from models://)."""
    raise NotImplementedError("TODO: implement _load_recognizer")


def _predict_with_corners(recognizer, img: np.ndarray, corners: np.ndarray, turn: chess.Color) -> chess.Board:
    """Run chesscog with OUR board corners instead of its own corner detector.

    chesscog has no public API for this. This mirrors ChessRecognizer.predict() but skips
    find_corners(); it relies on private internals (`_corner_detection_cfg`,
    `_classify_occupancy`, `_classify_pieces`, `_squares`) as of chesscog 1.x, so verify
    against chesscog/recognition/recognition.py if it breaks.
    corners: (4, 2) pixel coordinates in the RAW image, ordered top-left, top-right,
    bottom-right, bottom-left (chesscog's sort_corner_points order).
    """
    raise NotImplementedError("TODO: implement _predict_with_corners")


def run_chesscog(
    image_paths: Sequence[str | Path],
    corner_hint: np.ndarray | None = None,
    turn: chess.Color = chess.WHITE,
    recognizer=None,
) -> list[str]:
    """Run the pretrained chesscog system on full-board images; one board_fen per image.

    IMPORTANT: chesscog finds the board itself in a perspective photo (its corner detector
    looks for the grid lines of the whole board plus surroundings). It needs RAW, unwarped
    camera frames, not our warped top-down frames/*.png -> save raw frames in M4 capture.

    Invocation (chesscog/recognition/recognition.py):
        recognizer = ChessRecognizer()                  # loads models from models://
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)   # expects RGB
        board, corners = recognizer.predict(img, turn)  # chess.Board, (4, 2)
    CLI equivalent: `python -m chesscog.recognition.recognition <image> --white`.

    corner_hint: optional (4, 2) board corners in raw-image pixels (e.g. from our ArUco
        calibration; camera is fixed so one set works for all frames). Bypasses chesscog's
        corner detection via its private internals (see _predict_with_corners). Unverified.
    turn: chesscog uses it for board orientation: WHITE means white's side is at the
        bottom of the image. Make sure it matches our camera placement.
    recognizer: inject an already-built recognizer (tests, or to reuse loaded models).
    Failures (no board found, any exception) give "" for that image instead of a crash.
    Raises ImportError with install instructions if chesscog is missing.
    """
    raise NotImplementedError("TODO: implement run_chesscog")


def run_chesscog_to_csv(
    frames_glob: str,
    out_csv: str | Path,
    turn: chess.Color | str = chess.WHITE,
    corner_hint: np.ndarray | None = None,
):
    """Run chesscog on every image matching frames_glob and write the CSV compare() reads.

    Expects paths like data/crops/<session_id>/<any dir>/<frame_id>.png (e.g. a raw/ or
    frames/ folder): session_id = grandparent directory name, frame_id = file stem.
    turn may be chess.WHITE/BLACK or "white"/"black". Output columns: session_id,
    frame_id, fen_chesscog. Returns the DataFrame.
    """
    raise NotImplementedError("TODO: implement run_chesscog_to_csv")


def compare(ours_csv: str | Path, chesscog_csv: str | Path, out_csv: str | Path,
            ours_column: str | None = None):
    """Join our per-board predictions with chesscog's and write chesscog_vs_ours.csv.

    ours_csv columns: session_id, frame_id, fen_true and our prediction column. That is
    `ours_column` if given (e.g. "fen_pred_repaired"), else fen_ours, else fen_pred (so
    evaluate's boards.csv works directly). It is renamed to fen_ours in the output.
    chesscog_csv columns: session_id, frame_id, fen_chesscog
    Output adds: correct_ours, correct_chesscog, squares_wrong_ours, squares_wrong_chesscog.
    Returns the merged DataFrame.
    """
    raise NotImplementedError("TODO: implement compare")


def squares_wrong(true_fen: str, pred_fen: str) -> int:
    """Number of the 64 squares that differ; 64 if the prediction is missing or invalid."""
    raise NotImplementedError("TODO: implement squares_wrong")


def _placement(fen: str) -> str:
    raise NotImplementedError("TODO: implement _placement")
