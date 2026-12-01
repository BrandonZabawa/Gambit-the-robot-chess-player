"""M4: load square crops written by capture.py (see docs/contracts.md).

Also holds the shared board geometry (warp_board, crop_squares) used by capture.py and by
the external-dataset loaders (ChessReD, chesscog synthetic).

Layout: <crops_root>/<session_id>/manifest.csv plus squares/*.png.
Splits are always by session_id, never by frame.
torch is imported lazily so this module works without the `train` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import chess
import numpy as np
import pandas as pd

from gambit_vision.labels import (
    CLASS_TO_INDEX,
    CLASSES,
    board_to_labels,
    label_to_color3,
    label_to_occupancy,
    labels_to_board,
)

MANIFEST_COLUMNS = ("session_id", "game_id", "move_idx", "frame_id", "square", "label", "path", "fen")


# --------------------------------------------------------------------------- manifests
def list_sessions(crops_root: str | Path) -> list[str]:
    """Session ids under crops_root (directories that contain a manifest.csv)."""
    raise NotImplementedError("TODO: implement list_sessions")


def load_manifest(crops_root: str | Path, sessions: Iterable[str] | None = None) -> pd.DataFrame:
    """Concatenate manifest.csv of the given sessions (all sessions if None).

    Adds columns: `abs_path` (crop path resolved against the session dir), `y` (13-class
    index), `y_occ` (0/1), `y_color3` (0 empty / 1 white / 2 black).
    """
    raise NotImplementedError("TODO: implement load_manifest")


def split_by_session(cfg) -> dict[str, pd.DataFrame]:
    """Return {"train", "val", "test"} DataFrames from cfg.data.*_sessions.

    Empty session lists give empty DataFrames. Raises if a session is in two splits.
    """
    raise NotImplementedError("TODO: implement split_by_session")


def read_crop(path: str | Path) -> np.ndarray:
    """Read a crop as an RGB uint8 array (H, W, 3)."""
    raise NotImplementedError("TODO: implement read_crop")


# --------------------------------------------------------------------------- torch
def build_transforms(cfg, train: bool):
    """torchvision transform for crops, from cfg.cnn.input_size and cfg.cnn.augment.

    Eval: resize -> tensor -> ImageNet normalize. Train adds augmentation.
    """
    raise NotImplementedError("TODO: implement build_transforms")


def _torch_dataset_base():
    try:
        from torch.utils.data import Dataset
    except ImportError:  # module must import without torch
        return object
    return Dataset


class SquareCropDataset(_torch_dataset_base()):
    """torch Dataset over a manifest DataFrame. Item: (image tensor, class index).

    `target` picks the label column: "y" (13 classes), "y_occ" or "y_color3".
    """

    def __init__(self, df: pd.DataFrame, transform=None, target: str = "y"):
        raise NotImplementedError("TODO: implement __init__")

    def __len__(self) -> int:
        raise NotImplementedError("TODO: implement __len__")

    def __getitem__(self, i: int):
        raise NotImplementedError("TODO: implement __getitem__")


def class_weights(df: pd.DataFrame) -> np.ndarray:
    """Inverse-frequency weights (13,) for the loss; empty squares dominate real data.

    Classes absent from df get weight 0.
    """
    raise NotImplementedError("TODO: implement class_weights")


# --------------------------------------------------------------------------- board geometry
# Shared by M4 capture.py (own camera) and the external-dataset loaders below, so every
# crop the models see has the same geometry (docs/contracts.md, configs/camera.yaml).
#
# Top-down image layout (white at the bottom, like a diagram):
#
#     (0,0) +-----------------------------+
#           |  margin                     |
#           |   a8 ............... h8     |
#           |   .                   .     |   each square is square_px wide;
#           |   .                   .     |   the 8x8 board starts at (margin, margin)
#           |   a1 ............... h1     |
#           |                     margin  |
#           +-----------------------------+  size = 8 * square_px + 2 * margin
#
# Board corners are always given in the order a1, h1, h8, a8 (the outer corners of the
# playing area, same order as the marker ids in camera.yaml).

DEFAULT_CAMERA_YAML = Path(__file__).resolve().parents[2] / "configs" / "camera.yaml"


@dataclass(frozen=True)
class CropGeometry:
    """Warp + crop parameters (configs/camera.yaml `warp:` and `crop:`)."""

    square_px: int = 100      # side of one square in the warped image
    margin_px: int = 100      # border around the board in the warped image
    widen: float = 0.5        # crop extends widen * square_px left AND right of the square
    extend_up: float = 1.0    # crop extends extend_up * square_px above the square
    size_wh: tuple[int, int] = (100, 200)  # final crop size (w, h)

    @property
    def board_px(self) -> int:
        """Side length of the warped image."""
        raise NotImplementedError("TODO: implement board_px")


def load_crop_geometry(camera_yaml: str | Path | None = None) -> CropGeometry:
    """Read CropGeometry from configs/camera.yaml (defaults if the file/keys are missing)."""
    raise NotImplementedError("TODO: implement load_crop_geometry")


def board_corner_targets(geom: CropGeometry) -> np.ndarray:
    """Where a1, h1, h8, a8 land in the warped image, (4, 2) float32 (x, y)."""
    raise NotImplementedError("TODO: implement board_corner_targets")


def board_homography(corners_a1_h1_h8_a8, geom: CropGeometry) -> np.ndarray:
    """3x3 homography from the camera image to the warped top-down image."""
    raise NotImplementedError("TODO: implement board_homography")


def warp_board(image: np.ndarray, corners_a1_h1_h8_a8, geom: CropGeometry | None = None) -> np.ndarray:
    """Warp a camera image to the top-down board view (board_px x board_px).

    corners_a1_h1_h8_a8: pixel coordinates of the outer corners of the a1, h1, h8, a8
    squares, in that order. Pixels outside the camera image become black.
    """
    raise NotImplementedError("TODO: implement warp_board")


def square_crop_box(square: int, geom: CropGeometry) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the crop of `square` (python-chess index) in the warped image.

    The square itself spans [sx, sx + s] x [sy, sy + s]; the crop adds widen*s on each side
    and extend_up*s above it (pieces are tall). May exceed the image (crop_squares pads).
    """
    raise NotImplementedError("TODO: implement square_crop_box")


def crop_squares(warped: np.ndarray, geom: CropGeometry | None = None) -> list[np.ndarray]:
    """Cut the 64 square crops (square-index order a1..h8) out of a warped board image.

    Each crop is resized to geom.size_wh. Regions outside the warped image are zero-padded,
    so geometries with a margin smaller than the crop overhang still work.
    """
    raise NotImplementedError("TODO: implement crop_squares")


def sort_corner_points(points) -> np.ndarray:
    """Order 4 image points as top-left, top-right, bottom-right, bottom-left (in the image).

    Same rule as chesscog: two smallest y are the top pair, each pair sorted by x.
    """
    raise NotImplementedError("TODO: implement sort_corner_points")


def _ccw_from_bottom_left(tl_tr_br_bl: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL -> BL, BR, TR, TL: the a1, h1, h8, a8 order when white is at the bottom."""
    raise NotImplementedError("TODO: implement _ccw_from_bottom_left")


def corner_orientations(points) -> list[np.ndarray]:
    """The 4 possible a1, h1, h8, a8 assignments of 4 unordered board corners.

    A photo is never mirrored, so only the 4 rotations of the board are possible.
    Index k means the board is rotated by k * 90 degrees; k = 0 is white at the bottom.
    """
    raise NotImplementedError("TODO: implement corner_orientations")


def crops_from_image(image: np.ndarray, corners_a1_h1_h8_a8, geom: CropGeometry | None = None):
    """Convenience: warp + crop. Returns (warped, list of 64 crops)."""
    raise NotImplementedError("TODO: implement crops_from_image")


# --------------------------------------------------------------------------- external data
# Both loaders cut the external images into crops ONCE and cache them on disk in the same
# layout as our own capture sessions (<cache>/<session>/squares + manifest.csv). After that
# they are ordinary sessions and go through load_manifest / SquareCropDataset unchanged.

def _write_session(cache_root: Path, session: str, frames: list[dict], geom: CropGeometry) -> None:
    """Write crops + manifest.csv for one session.

    frames: dicts with keys image (RGB), corners (a1,h1,h8,a8), labels (64 str), frame_id,
    game_id, move_idx, fen.
    """
    raise NotImplementedError("TODO: implement _write_session")


def _cached_sessions(cache_root: Path) -> list[str] | None:
    """Session list if a complete cache exists (marked by a DONE file), else None."""
    raise NotImplementedError("TODO: implement _cached_sessions")


# ChessReD category names look like "white-pawn" / "black-king" / "empty".
_PIECE_LETTER = {"pawn": "p", "knight": "n", "bishop": "b", "rook": "r", "queen": "q", "king": "k"}


def chessred_category_to_label(name: str) -> str:
    """'white-pawn' -> 'P', 'black-knight' -> 'n', 'empty' -> 'empty'."""
    raise NotImplementedError("TODO: implement chessred_category_to_label")


def _chessred_corners(entry) -> np.ndarray:
    """4 corner points from a ChessReD corner annotation (dict of named corners or a list)."""
    # verify against annotations.json: we expect {"top_left": [x, y], "top_right": ...,
    # "bottom_right": ..., "bottom_left": ...}. The names are not trusted for orientation
    # (see _pick_orientation); only the 4 points are used.
    raise NotImplementedError("TODO: implement _chessred_corners")


def _pick_orientation(points, pieces: list[tuple[str, list[float]]], geom: CropGeometry) -> np.ndarray:
    """Choose which of the 4 board rotations matches the piece annotations best.

    pieces: (square name, COCO bbox [x, y, w, h]) per piece. The bottom centre of a piece's
    box is near where it stands, so under the right homography it falls in its annotated
    square. We count hits for each rotation and keep the best one. Without boxes we fall
    back to rotation 0 (white at the bottom of the image).
    """
    raise NotImplementedError("TODO: implement _pick_orientation")


def load_chessred(root: str | Path, split: str = "train", cache_dir: str | Path | None = None,
                  geom: CropGeometry | None = None, max_images: int | None = None) -> pd.DataFrame:
    """ChessReD (Masouris & van Gemert 2023): real photos of full boards -> crop manifest.

    Expected source layout (verify against annotations.json, field names from memory):

        <root>/annotations.json
        <root>/images/<game_id>/G000_IMG000.jpg ...

        annotations.json = {
          "images": [{"id", "file_name", "path" (relative to root), "game_id", "move_id"}, ...],
          "categories": [{"id", "name": "white-pawn" ... "black-king", "empty"}, ...],
          "annotations": {
            "pieces":  [{"image_id", "category_id", "chessboard_position": "e4", "bbox"}, ...],
            "corners": [{"image_id", "corners": {"top_left": [x, y], ...}}, ...]  # ChessReD2K subset
          },
          "splits": {"train": {"image_ids": [...]}, "val": {...}, "test": {...},
                     "chessred2k": {"train": {...}, ...}}
        }

    Only images with corner annotations can be warped (about 2k images). The board
    rotation in each photo is resolved from the piece bounding boxes (_pick_orientation),
    so we do not depend on what "top_left" means. Squares without a piece annotation are
    "empty". Crops are cached under cache_dir (default <root>/gambit_crops/<split>), one
    session per game: session_id = "chessred_<game_id>".
    Returns a load_manifest-style DataFrame (manifest columns + abs_path, y, y_occ, y_color3).
    """
    raise NotImplementedError("TODO: implement load_chessred")


def load_chesscog_synthetic(root: str | Path, split: str = "train", cache_dir: str | Path | None = None,
                            geom: CropGeometry | None = None, max_images: int | None = None) -> pd.DataFrame:
    """chesscog synthetic renders (Wölflein & Arandjelović 2021) -> crop manifest.

    Source layout: <root>/<split>/NNNN.png with NNNN.json = {"fen": ..., "corners": [[x, y] x4],
    "white_turn": bool, ...}. The corners are unordered image points; as in chesscog, we sort
    them TL, TR, BR, BL and the camera looks from the side of the player to move: white_turn
    -> white at the bottom of the image, else black at the bottom (board rotated 180 deg).
    Labels come from the FEN. Crops cached under cache_dir (default
    <root>/gambit_crops/<split>), one session: session_id = "synth_<split>".
    """
    raise NotImplementedError("TODO: implement load_chesscog_synthetic")


def load_external(cfg, which: str, split: str = "train", **kw) -> pd.DataFrame:
    """Dispatch used by train.py for cfg.cnn.pretrain_on: "chessred" or "synthetic"."""
    raise NotImplementedError("TODO: implement load_external")
