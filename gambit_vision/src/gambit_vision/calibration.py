"""M3: camera intrinsic calibration with a ChArUco board.

Workflow: show the printed ChArUco board to the camera in 15-30 different poses (tilted,
near the image corners), detect its corners in each view, then solve for the camera matrix K
and the lens distortion with cv2.calibrateCamera. The mean reprojection error (pixels) is the
acceptance number (aim under 0.5 px).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CharucoSpec:
    squares: tuple[int, int] = (7, 5)    # squares along x, y
    square_len: float = 0.04             # m (measure the print!)
    marker_len: float = 0.03             # m
    dictionary: str = "DICT_5X5_100"     # different from the board's DICT_4X4_50 corner markers


def make_board(spec: CharucoSpec = CharucoSpec()):
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard(spec.squares, spec.square_len, spec.marker_len, d)


def board_image(spec: CharucoSpec = CharucoSpec(), px_per_m: float = 4000, margin_px: int = 40) -> np.ndarray:
    """Printable board image (white margin). At 4000 px/m a 0.04 m square is 160 px."""
    w = int(round(spec.squares[0] * spec.square_len * px_per_m)) + 2 * margin_px
    h = int(round(spec.squares[1] * spec.square_len * px_per_m)) + 2 * margin_px
    return make_board(spec).generateImage((w, h), marginSize=margin_px)


def detect_view(image: np.ndarray, board, min_corners: int = 6):
    """Detect ChArUco corners in one view. Returns (object_points (N,3), image_points (N,2))
    or None if fewer than min_corners were found."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cc, ci, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if cc is None or len(cc) < min_corners:
        return None
    obj, img = board.matchImagePoints(cc, ci)
    return obj.reshape(-1, 3).astype(np.float32), img.reshape(-1, 2).astype(np.float32)


@dataclass
class Calibration:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]               # (w, h)
    rms: float                                # OpenCV's overall RMS reprojection error (px)
    per_view_px: list[float] = field(default_factory=list)  # mean error per view (px)

    @property
    def mean_error_px(self) -> float:
        return float(np.mean(self.per_view_px)) if self.per_view_px else float("nan")


def calibrate(views: list[tuple[np.ndarray, np.ndarray]], image_size: tuple[int, int],
              fix_k3: bool = True) -> Calibration:
    """Solve K and distortion from detected views [(object_points, image_points), ...]."""
    import cv2

    if len(views) < 3:
        raise ValueError(f"need at least 3 views, got {len(views)}")
    obj = [v[0] for v in views]
    img = [v[1] for v in views]
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, image_size, None, None, flags=flags)
    per_view = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per_view.append(float(np.linalg.norm(proj.reshape(-1, 2) - i, axis=1).mean()))
    return Calibration(K=K, dist=dist.ravel(), image_size=tuple(image_size), rms=float(rms), per_view_px=per_view)


def calibrate_images(images: list[np.ndarray], spec: CharucoSpec = CharucoSpec()) -> tuple[Calibration, int]:
    """Detect + calibrate. Returns (calibration, number of views used)."""
    board = make_board(spec)
    views = [v for v in (detect_view(im, board) for im in images) if v is not None]
    h, w = images[0].shape[:2]
    return calibrate(views, (w, h)), len(views)


def compare_intrinsics(K_est: np.ndarray, K_true: np.ndarray) -> dict:
    """Relative error (%) of fx, fy, cx, cy against a known camera matrix (simulation)."""
    names = {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}
    return {k: float(100 * abs(K_est[i] - K_true[i]) / K_true[i]) for k, i in names.items()}


def save_intrinsics(cal: Calibration, path: str | Path) -> None:
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({
        "image_size": list(cal.image_size),
        "K": np.asarray(cal.K).tolist(),
        "dist": np.asarray(cal.dist).tolist(),
        "rms_px": cal.rms,
        "mean_reprojection_error_px": cal.mean_error_px,
    }, sort_keys=False))


def load_intrinsics(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (K, dist) from a YAML written by save_intrinsics."""
    import yaml

    d = yaml.safe_load(Path(path).read_text())
    return np.asarray(d["K"], dtype=np.float64), np.asarray(d["dist"], dtype=np.float64)


def undistort(image: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.undistort(image, K, dist)
