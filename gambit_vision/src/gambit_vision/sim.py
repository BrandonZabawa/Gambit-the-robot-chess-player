"""Lightweight board simulator (stand-in for the Gazebo camera, no ROS needed).

Renders what the fixed board camera would see: the board top with its frame and the four
ArUco corner markers (planar texture warped by the true camera pose), pieces as stacked
cylinders/boxes like the Gazebo piece models, and per-session lighting and camera jitter.
Everything is in the board frame used by homography.py (meters, origin at a1's outer corner,
x along files, y along ranks, z up from the board top).

Defaults mirror gambit_bringup: 640x480 camera, horizontal FOV 0.95 rad, mounted on the far
(rank 8) side, raised 0.40 m, looking at the board center; colors and piece heights from
board.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import chess
import numpy as np

from gambit_vision.homography import BoardGeometry, playing_area_corners, project, square_centers_board

LIGHT_RGB = (235, 220, 190)
DARK_RGB = (120, 85, 60)
FRAME_RGB = (70, 50, 35)
WHITE_PIECE = (0.93, 0.90, 0.82)
BLACK_PIECE = (0.12, 0.10, 0.10)
HEIGHT_FRAC = {"P": 0.9, "N": 1.15, "B": 1.25, "R": 1.05, "Q": 1.45, "K": 1.6}
RADIUS_FRAC = 0.34


# --------------------------------------------------------------------------- camera
@dataclass(frozen=True)
class Camera:
    width: int = 640
    height: int = 480
    hfov: float = 0.95                                   # radians
    position: tuple[float, float, float] = (0.10, 0.355, 0.394)
    look_at: tuple[float, float, float] = (0.10, 0.10, 0.0)
    roll: float = 0.0                                    # radians about the optical axis

    @property
    def K(self) -> np.ndarray:
        f = (self.width / 2) / np.tan(self.hfov / 2)
        return np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1]], dtype=np.float64)

    def extrinsics(self) -> tuple[np.ndarray, np.ndarray]:
        """(R, t) mapping board-frame points into the OpenCV camera frame (x right, y down, z forward)."""
        p, q = np.asarray(self.position, float), np.asarray(self.look_at, float)
        fwd = (q - p) / np.linalg.norm(q - p)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        c, s = np.cos(self.roll), np.sin(self.roll)
        right, down = c * right + s * down, -s * right + c * down
        R = np.stack([right, down, fwd])
        return R, -R @ p

    def project(self, pts3: np.ndarray) -> np.ndarray:
        R, t = self.extrinsics()
        pc = np.asarray(pts3, float).reshape(-1, 3) @ R.T + t
        uv = pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def depth(self, pt3) -> float:
        R, t = self.extrinsics()
        return float((R @ np.asarray(pt3, float) + t)[2])

    def plane_homography(self) -> np.ndarray:
        """Board plane (z = 0, meters) -> image pixels."""
        R, t = self.extrinsics()
        return self.K @ np.column_stack([R[:, 0], R[:, 1], t])


# --------------------------------------------------------------------------- session style
@dataclass(frozen=True)
class Style:
    gain: float = 1.0                       # overall brightness
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)   # per-channel (B, G, R) multipliers
    gradient: float = 0.0                   # strength of a linear light falloff
    gradient_angle: float = 0.0             # direction of the falloff (radians)
    noise: float = 3.0                      # Gaussian pixel noise (std, 0-255 scale)
    blur: float = 0.0                       # Gaussian blur sigma (px)
    table_rgb: tuple[int, int, int] = (150, 150, 145)


def random_session(rng: np.random.Generator, base: Camera = Camera()) -> tuple[Camera, Style]:
    """Sample one capture session: camera jitter + lighting (domain randomization)."""
    pos = np.asarray(base.position) + rng.uniform([-0.02, -0.02, -0.02], [0.02, 0.02, 0.03])
    look = np.asarray(base.look_at) + rng.uniform([-0.01, -0.01, 0], [0.01, 0.01, 0])
    cam = replace(base, position=tuple(pos), look_at=tuple(look), roll=float(rng.uniform(-0.05, 0.05)))
    style = Style(
        gain=float(rng.uniform(0.65, 1.25)),
        tint=tuple(float(v) for v in rng.uniform(0.85, 1.15, 3)),
        gradient=float(rng.uniform(0.0, 0.45)),
        gradient_angle=float(rng.uniform(0, 2 * np.pi)),
        noise=float(rng.uniform(1.5, 7.0)),
        blur=float(rng.uniform(0.0, 1.0)),
        table_rgb=tuple(int(v) for v in rng.integers(90, 200, 3)),
    )
    return cam, style


# --------------------------------------------------------------------------- board texture
def board_texture(geom: BoardGeometry, px_per_m: float = 2500, pad: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Top-down BGR texture of the board top (squares, frame, markers) and the 3x3 map
    texture pixels -> board frame meters."""
    import cv2

    x0 = y0 = -(geom.border + pad)
    x1 = y1 = geom.side + geom.border + pad
    w = int(round((x1 - x0) * px_per_m))
    tex = np.zeros((w, w, 3), np.uint8)
    tex[:] = FRAME_RGB[::-1]

    def to_px(bx, by):
        return int(round((bx - x0) * px_per_m)), int(round((y1 - by) * px_per_m))

    s = geom.square
    for sq in range(64):
        f, r = sq % 8, sq // 8
        color = DARK_RGB if (f + r) % 2 == 0 else LIGHT_RGB      # a1 is dark
        (u0, v1), (u1, v0) = to_px(f * s, r * s), to_px((f + 1) * s, (r + 1) * s)
        tex[v0:v1, u0:u1] = color[::-1]

    from gambit_vision.homography import marker_centers_board
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, geom.dictionary))
    m_px = int(round(geom.marker_size * px_per_m))
    quiet = int(round(m_px * 0.18))
    for mid, (cx, cy) in marker_centers_board(geom).items():
        u, v = to_px(cx, cy)
        tex[v - m_px // 2 - quiet:v + m_px // 2 + quiet, u - m_px // 2 - quiet:u + m_px // 2 + quiet] = 255
        marker = cv2.aruco.generateImageMarker(d, mid, m_px)
        tex[v - m_px // 2:v - m_px // 2 + m_px, u - m_px // 2:u - m_px // 2 + m_px] = marker[..., None]
    A = np.array([[1 / px_per_m, 0, x0], [0, -1 / px_per_m, y1], [0, 0, 1]], dtype=np.float64)
    return tex, A


# --------------------------------------------------------------------------- pieces
def _piece_parts(symbol: str, s: float):
    """List of ('cyl', z0, z1, radius) / ('box', center(x, y, z), half sizes) in piece-local meters."""
    kind = symbol.upper()
    h, R = HEIGHT_FRAC[kind] * s, RADIUS_FRAC * s
    parts = [("cyl", 0.0, 0.12 * h, R)]
    if kind == "P":
        parts += [("cyl", 0.12 * h, 0.6 * h, 0.55 * R), ("cyl", 0.6 * h, h, 0.48 * R)]
    elif kind == "R":
        parts += [("cyl", 0.12 * h, 0.8 * h, 0.7 * R), ("cyl", 0.8 * h, h, 0.88 * R)]
    elif kind == "B":
        parts += [("cyl", 0.12 * h, 0.75 * h, 0.52 * R), ("cyl", 0.75 * h, 0.92 * h, 0.38 * R),
                  ("cyl", 0.92 * h, h, 0.16 * R)]
    elif kind == "N":
        sign = 1 if symbol.isupper() else -1                 # knights face the opponent
        parts += [("cyl", 0.12 * h, 0.6 * h, 0.62 * R),
                  ("box", (0.0, sign * 0.3 * R, 0.78 * h), (0.28 * R, 0.62 * R, 0.22 * h))]
    elif kind == "Q":
        parts += [("cyl", 0.12 * h, 0.85 * h, 0.55 * R), ("cyl", 0.85 * h, h, 0.72 * R)]
    elif kind == "K":
        parts += [("cyl", 0.12 * h, 0.82 * h, 0.58 * R), ("cyl", 0.82 * h, 0.9 * h, 0.66 * R),
                  ("box", (0.0, 0.0, 0.95 * h), (0.1 * R, 0.1 * R, 0.05 * h)),
                  ("box", (0.0, 0.0, 0.95 * h), (0.32 * R, 0.08 * R, 0.025 * h))]
    return parts


def _draw_piece(img, cam: Camera, center_xy, symbol: str, s: float, gain: float) -> None:
    import cv2

    base = np.array(WHITE_PIECE if symbol.isupper() else BLACK_PIECE)[::-1] * 255
    side = tuple(float(v) for v in np.clip(base * 0.78 * gain, 0, 255))
    top = tuple(float(v) for v in np.clip(base * 1.0 * gain + 10, 0, 255))
    edge = tuple(float(v) for v in np.clip(base * 0.45 * gain, 0, 255))
    cx, cy = center_xy
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for part in _piece_parts(symbol, s):
        if part[0] == "cyl":
            _, z0, z1, r = part
            ring = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)
            bot = cam.project(np.column_stack([ring, np.full(len(ang), z0)]))
            tp = cam.project(np.column_stack([ring, np.full(len(ang), z1)]))
            hull = cv2.convexHull(np.vstack([bot, tp]).astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(img, hull, side, cv2.LINE_AA)
            cv2.polylines(img, [hull], True, edge, 1, cv2.LINE_AA)
            cv2.fillConvexPoly(img, np.round(tp).astype(np.int32), top, cv2.LINE_AA)
        else:
            _, (ox, oy, oz), (hx, hy, hz) = part
            corners = np.array([[cx + ox + a * hx, cy + oy + b * hy, oz + c * hz]
                                for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
            hull = cv2.convexHull(cam.project(corners).astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(img, hull, side, cv2.LINE_AA)
            cv2.polylines(img, [hull], True, edge, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- rendering
@dataclass
class Renderer:
    """Renders camera frames of a board position for one session (camera + style)."""

    camera: Camera = field(default_factory=Camera)
    style: Style = field(default_factory=Style)
    geom: BoardGeometry = field(default_factory=BoardGeometry)
    seed: int = 0

    def __post_init__(self):
        self._tex, self._A = board_texture(self.geom)
        self._rng = np.random.default_rng(self.seed)

    def render(self, board: chess.Board) -> np.ndarray:
        """BGR image of `board` (piece placement) seen by this session's camera."""
        import cv2

        cam, st = self.camera, self.style
        img = np.zeros((cam.height, cam.width, 3), np.uint8)
        img[:] = st.table_rgb[::-1]
        H = cam.plane_homography() @ self._A
        warped = cv2.warpPerspective(self._tex, H, (cam.width, cam.height), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(self._tex.shape[:2], 255, np.uint8), H, (cam.width, cam.height))
        img[mask > 0] = warped[mask > 0]

        centers = square_centers_board(self.geom)
        pieces = [(sq, p.symbol()) for sq, p in board.piece_map().items()]
        pieces.sort(key=lambda sp: -cam.depth([*centers[sp[0]], 0.0]))     # far to near
        for sq, sym in pieces:
            _draw_piece(img, cam, centers[sq], sym, self.geom.square, 1.0)
        return self._finish(img)

    def _finish(self, img: np.ndarray) -> np.ndarray:
        import cv2

        st, h, w = self.style, img.shape[0], img.shape[1]
        out = img.astype(np.float32) * st.gain * np.asarray(st.tint, np.float32)
        if st.gradient > 0:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            d = (np.cos(st.gradient_angle) * (xx / w - 0.5) + np.sin(st.gradient_angle) * (yy / h - 0.5))
            out *= (1.0 - st.gradient * (d + 0.5))[..., None]
        if st.blur > 0.05:
            out = cv2.GaussianBlur(out, (0, 0), st.blur)
        out += self._rng.normal(0, st.noise, out.shape).astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    # ---- ground truth for evaluation
    def true_corners(self) -> np.ndarray:
        """Exact a1, h1, h8, a8 playing-area corners in the image (from the known pose)."""
        return project(self.camera.plane_homography(), playing_area_corners(self.geom))

    def true_square_centers(self) -> np.ndarray:
        return project(self.camera.plane_homography(), square_centers_board(self.geom))


def render_charuco_views(n: int, camera: Camera, rng: np.random.Generator, spec=None,
                         noise: float = 2.0) -> list[np.ndarray]:
    """n images of a flat ChArUco board seen from random poses by `camera` (same K)."""
    import cv2

    from gambit_vision.calibration import CharucoSpec, board_image
    spec = spec or CharucoSpec()
    ppm, margin = 4000.0, 40
    tex = board_image(spec, ppm, margin)
    bw, bh = spec.squares[0] * spec.square_len, spec.squares[1] * spec.square_len
    # texture px -> board-plane meters (board centered at the origin)
    A = np.array([[1 / ppm, 0, -bw / 2 - margin / ppm], [0, -1 / ppm, bh / 2 + margin / ppm], [0, 0, 1]])
    views = []
    while len(views) < n:
        dist = rng.uniform(0.45, 0.7)
        az, el = rng.uniform(0, 2 * np.pi), rng.uniform(np.radians(45), np.radians(85))
        pos = (dist * np.cos(el) * np.cos(az), dist * np.cos(el) * np.sin(az), dist * np.sin(el))
        look = (rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04), 0.0)
        cam = replace(camera, position=pos, look_at=look, roll=float(rng.uniform(-np.pi, np.pi)))
        corners = cam.project(np.array([[-bw / 2, -bh / 2, 0], [bw / 2, -bh / 2, 0],
                                        [bw / 2, bh / 2, 0], [-bw / 2, bh / 2, 0]]))
        if (corners < 5).any() or (corners[:, 0] > cam.width - 5).any() or (corners[:, 1] > cam.height - 5).any():
            continue
        H = cam.plane_homography() @ A
        img = cv2.warpPerspective(tex, H, (cam.width, cam.height), borderValue=128)
        img = img.astype(np.float32) + rng.normal(0, noise, img.shape)
        views.append(np.clip(img, 0, 255).astype(np.uint8))
    return views
