"""M3: board geometry from the four ArUco corner markers.

Board frame (meters, on the board top): origin at the outer corner of a1, x along the files
(a -> h), y along the ranks (1 -> 8). The playing area is [0, 8s] x [0, 8s] with s = square size.
Each marker's center sits border/2 outside the nearest playing-area corner on both axes
(gambit_bringup/config/board.yaml), so the 4 marker centers fix a homography between the
board plane and the image no matter how the camera is placed.

Pipeline: detect markers -> marker centers (image) -> H_board_to_image -> the playing-area
corners a1, h1, h8, a8 in the image -> dataset.crops_from_image (warp + 64 crops).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOARD_YAML = REPO_ROOT / "gambit_bringup" / "config" / "board.yaml"


@dataclass(frozen=True)
class BoardGeometry:
    square: float = 0.025           # square edge (m)
    border: float = 0.030           # frame width around the playing area (m)
    marker_size: float = 0.022      # ArUco marker edge (m)
    dictionary: str = "DICT_4X4_50"
    ids: tuple[tuple[str, int], ...] = (("a1", 0), ("h1", 1), ("h8", 2), ("a8", 3))

    @property
    def side(self) -> float:
        """Playing-area side (m)."""
        return 8 * self.square

    def id_of(self, corner: str) -> int:
        return dict(self.ids)[corner]


def load_board_geometry(board_yaml: str | Path | None = None) -> BoardGeometry:
    """Read square/border/marker settings from board.yaml (defaults if missing)."""
    import yaml

    path = Path(board_yaml) if board_yaml else DEFAULT_BOARD_YAML
    if not path.exists():
        return BoardGeometry()
    cfg = yaml.safe_load(path.read_text()) or {}
    b, m = cfg.get("board", {}), cfg.get("markers", {})
    d = BoardGeometry()
    ids = m.get("ids", dict(d.ids))
    return BoardGeometry(
        square=float(b.get("square", d.square)),
        border=float(b.get("border", d.border)),
        marker_size=float(m.get("size", d.marker_size)),
        dictionary=str(m.get("dictionary", d.dictionary)),
        ids=tuple((k, int(ids[k])) for k in ("a1", "h1", "h8", "a8")),
    )


# --------------------------------------------------------------------------- board frame
def playing_area_corners(geom: BoardGeometry) -> np.ndarray:
    """Outer corners of a1, h1, h8, a8 in the board frame, (4, 2) meters."""
    s = geom.side
    return np.float32([[0, 0], [s, 0], [s, s], [0, s]])


def marker_centers_board(geom: BoardGeometry) -> dict[int, np.ndarray]:
    """Marker id -> center (x, y) in the board frame (meters)."""
    h = geom.border / 2
    corners = dict(zip(("a1", "h1", "h8", "a8"), playing_area_corners(geom)))
    outward = {"a1": (-1, -1), "h1": (1, -1), "h8": (1, 1), "a8": (-1, 1)}
    return {geom.id_of(k): corners[k] + h * np.float32(outward[k]) for k in corners}


def square_centers_board(geom: BoardGeometry) -> np.ndarray:
    """(64, 2) centers of the squares in python-chess order (a1 = 0 ... h8 = 63)."""
    s = geom.square
    sq = np.arange(64)
    return np.stack([(sq % 8 + 0.5) * s, (sq // 8 + 0.5) * s], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- detection
def detect_markers(image: np.ndarray, geom: BoardGeometry) -> dict[int, np.ndarray]:
    """ArUco detection. Returns id -> (4, 2) corner pixels for the board's marker ids only."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, geom.dictionary))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    wanted = set(dict(geom.ids).values())
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in wanted:
                out[int(i)] = c.reshape(4, 2).astype(np.float32)
    return out


def board_to_image_homography(markers: dict[int, np.ndarray], geom: BoardGeometry) -> np.ndarray:
    """3x3 homography board frame (m) -> image (px) from the detected marker centers.

    Needs all 4 markers (exact homography). With 3 markers an affine fit would work for a
    near-overhead camera; not implemented, so missing markers raise.
    """
    import cv2

    centers = marker_centers_board(geom)
    missing = sorted(set(centers) - set(markers))
    if missing:
        raise ValueError(f"board markers not found: ids {missing}")
    ids = sorted(centers)
    src = np.float32([centers[i] for i in ids])
    dst = np.float32([markers[i].mean(axis=0) for i in ids])
    return cv2.getPerspectiveTransform(src, dst)


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a homography to (N, 2) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H, dtype=np.float64).T
    return (p[:, :2] / p[:, 2:3]).astype(np.float32)


def board_homography_from_image(image: np.ndarray, geom: BoardGeometry | None = None) -> np.ndarray:
    """Detect the markers and return H_board_to_image. Raises ValueError if one is missing."""
    geom = geom or BoardGeometry()
    return board_to_image_homography(detect_markers(image, geom), geom)


def board_corners_in_image(image: np.ndarray, geom: BoardGeometry | None = None) -> np.ndarray:
    """The a1, h1, h8, a8 playing-area corners in the image, (4, 2) px, ready for
    dataset.crops_from_image. Raises ValueError if a marker is missing."""
    geom = geom or BoardGeometry()
    return project(board_homography_from_image(image, geom), playing_area_corners(geom))


def square_centers_image(H_board_to_image: np.ndarray, geom: BoardGeometry) -> np.ndarray:
    """(64, 2) square centers in the image."""
    return project(H_board_to_image, square_centers_board(geom))


def square_center_errors(pred: np.ndarray, true: np.ndarray) -> dict:
    """Pixel distances between predicted and true square centers: mean, max, all."""
    d = np.linalg.norm(np.asarray(pred, float) - np.asarray(true, float), axis=1)
    return {"mean_px": float(d.mean()), "max_px": float(d.max()), "per_square_px": d.tolist()}


# --------------------------------------------------------------------------- overlay
def draw_grid_overlay(image: np.ndarray, H_board_to_image: np.ndarray, geom: BoardGeometry,
                      color=(0, 255, 0), thickness: int = 1, label_squares: bool = True) -> np.ndarray:
    """Draw the 9 + 9 grid lines (and a1/h1/h8/a8 labels) on a copy of the image."""
    import cv2

    out = image.copy()
    s = geom.side
    for k in range(9):
        t = k * geom.square
        for a, b in (((t, 0), (t, s)), ((0, t), (s, t))):
            p = project(H_board_to_image, np.float32([a, b]))
            cv2.line(out, tuple(int(v) for v in np.round(p[0])), tuple(int(v) for v in np.round(p[1])),
                     color, thickness, cv2.LINE_AA)
    if label_squares:
        centers = square_centers_image(H_board_to_image, geom)
        for name, idx in (("a1", 0), ("h1", 7), ("h8", 63), ("a8", 56)):
            x, y = centers[idx]
            cv2.putText(out, name, (int(x) - 8, int(y) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        color, 1, cv2.LINE_AA)
    return out
