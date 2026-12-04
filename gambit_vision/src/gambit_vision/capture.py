"""M4: capture and automatic labeling of square crops.

Replay a recorded game move by move; at every ply the position is known, so each of the
64 square crops gets its label for free. The image source is pluggable:

    frame_source(board, ply) -> BGR image     # Gazebo camera, real camera, or sim.render_frame
    corner_source(image) -> (4, 2) corners    # homography.board_corners_in_image (markers),
                                              # or exact corners from a known camera pose

Output layout (docs/vision/contracts.md):

    <crops_root>/<session_id>/
        squares/<frame_id>_<square>.png   64 crops per frame
        frames/<frame_id>.png             warped top-down board
        raw/<frame_id>.png                raw camera image (what chesscog needs)
        manifest.csv                      one row per crop (dataset.MANIFEST_COLUMNS)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterable, Iterator

import chess
import chess.pgn
import numpy as np

from gambit_vision.dataset import MANIFEST_COLUMNS, CropGeometry, crops_from_image
from gambit_vision.labels import SQUARE_NAMES, board_to_labels

FrameSource = Callable[[chess.Board, int], np.ndarray]
CornerSource = Callable[[np.ndarray], np.ndarray]


def replay(game: chess.pgn.Game | str | Path) -> Iterator[tuple[int, chess.Board]]:
    """Yield (ply, board) for the start position and after every move (copies)."""
    if not isinstance(game, chess.pgn.Game):
        with open(game) as f:
            game = chess.pgn.read_game(f)
    board = game.board()
    yield 0, board.copy()
    for ply, move in enumerate(game.mainline_moves(), start=1):
        board.push(move)
        yield ply, board.copy()


class ManifestWriter:
    """Writes one capture session: crops, warped + raw frames and manifest.csv."""

    def __init__(self, crops_root: str | Path, session_id: str, save_raw: bool = True,
                 save_warped: bool = True):
        import cv2  # noqa: F401  (fail early if OpenCV is missing)

        self.session_id = session_id
        self.dir = Path(crops_root) / session_id
        (self.dir / "squares").mkdir(parents=True, exist_ok=True)
        if save_warped:
            (self.dir / "frames").mkdir(exist_ok=True)
        if save_raw:
            (self.dir / "raw").mkdir(exist_ok=True)
        self.save_raw, self.save_warped = save_raw, save_warped
        self._f = open(self.dir / "manifest.csv", "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=list(MANIFEST_COLUMNS))
        self._w.writeheader()
        self.n_frames = 0

    def add(self, frame_id: str, game_id: str, move_idx: int, board: chess.Board,
            crops: list[np.ndarray], warped: np.ndarray | None = None,
            raw: np.ndarray | None = None) -> None:
        """Save one frame: 64 BGR crops in square order plus optional warped/raw images."""
        import cv2

        if len(crops) != 64:
            raise ValueError(f"expected 64 crops, got {len(crops)}")
        fen = board.fen()
        for sq, (label, crop) in enumerate(zip(board_to_labels(board), crops)):
            rel = f"squares/{frame_id}_{SQUARE_NAMES[sq]}.png"
            cv2.imwrite(str(self.dir / rel), crop)
            self._w.writerow({"session_id": self.session_id, "game_id": game_id, "move_idx": move_idx,
                              "frame_id": frame_id, "square": SQUARE_NAMES[sq], "label": label,
                              "path": rel, "fen": fen})
        if self.save_warped and warped is not None:
            cv2.imwrite(str(self.dir / "frames" / f"{frame_id}.png"), warped)
        if self.save_raw and raw is not None:
            cv2.imwrite(str(self.dir / "raw" / f"{frame_id}.png"), raw)
        self.n_frames += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def capture_session(session_id: str, games: Iterable[tuple[str, chess.pgn.Game]],
                    frame_source: FrameSource, corner_source: CornerSource,
                    crops_root: str | Path, geom: CropGeometry | None = None,
                    every_n_plies: int = 1, save_raw: bool = True) -> dict:
    """Replay each (game_id, game), grab a frame per ply, crop, label and write the session.

    Frames whose corners can't be found (e.g. a marker hidden) are skipped and counted.
    Returns a summary dict (frames written, frames skipped, crops).
    """
    geom = geom or CropGeometry()
    written = skipped = 0
    with ManifestWriter(crops_root, session_id, save_raw=save_raw) as mw:
        for game_id, game in games:
            for ply, board in replay(game):
                if ply % every_n_plies:
                    continue
                image = frame_source(board, ply)
                try:
                    corners = corner_source(image)
                except ValueError:
                    skipped += 1
                    continue
                warped, crops = crops_from_image(image, corners, geom)
                mw.add(f"{game_id}_{ply:03d}", game_id, ply, board, crops, warped, image)
                written += 1
    return {"session_id": session_id, "frames": written, "skipped": skipped, "crops": 64 * written}


def frame_to_probs(image: np.ndarray, classifier, corner_source: CornerSource,
                   geom: CropGeometry | None = None) -> np.ndarray:
    """Live inference: BGR frame -> corners -> 64 crops (RGB, as in training) -> (64, 13).

    This is the board_proba function M5's move tracker needs.
    """
    import cv2

    _, crops = crops_from_image(image, corner_source(image), geom or CropGeometry())
    rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
    return classifier.predict_proba(rgb)
