"""M5 (optional): move detection from a stream of warped top-down board images.

Pipeline per move:
    1. StableFrameDetector watches frame-to-frame differences (on blurred, downsampled
       grayscale frames) and fires once the board is still again after a period of motion
       (the player's hand came in and left).
    2. The stable frame is cut into 64 crops and classified -> (64, 13) probabilities.
    3. infer_move() scores every legal move of the previous position (plus "no move")
       against those probabilities and returns the most likely one. Because candidates
       come from python-chess, castling, en passant and promotion need no special cases.
       Optional extensions: unknown side to move (try both colours) and two-ply candidates
       (a stable frame between two plies was missed).
    4. MoveTracker glues 1-3 together and keeps the game board; evaluate_on_game() replays
       a recorded game against its PGN and reports move-level metrics.

simulate_game_frames() produces synthetic frames + a fake classifier for a PGN, so the
whole tracker can be tested without a camera (see tests/test_move_detection.py).

Thresholds are constructor parameters with defaults chosen on synthetic data; they must be
tuned on real footage (see docs/M5_TODO.md). This module must import without torch; cv2 is
imported lazily (only for reading images/videos and the optional skin mask).

Image orientation convention (top-down warped image): a8 is the top-left square, h1 the
bottom-right one (white at the bottom, like a printed diagram), with `margin_px` pixels of
border around the 8 x 8 squares. Pass white_at_bottom=False if the warp is rotated 180 deg.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Union

import chess
import chess.pgn
import numpy as np

from gambit_vision.labels import CLASS_TO_INDEX, NUM_CLASSES, SQUARE_NAMES, board_to_labels

if TYPE_CHECKING:  # board_assembly is M4; import lazily at runtime
    from gambit_vision.board_assembly import BoardPrediction  # noqa: F401


# --------------------------------------------------------------------------- preprocessing

def _to_gray(frame: np.ndarray) -> np.ndarray:
    raise NotImplementedError("TODO: implement _to_gray")


def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur in plain numpy (edge-replicated borders)."""
    raise NotImplementedError("TODO: implement _gaussian_blur")


def preprocess_frame(frame: np.ndarray, downsample: int = 1, blur_sigma: float = 0.0) -> np.ndarray:
    """Grayscale -> block-average downsample by `downsample` -> Gaussian blur (in output pixels).

    Both steps suppress sensor noise and flicker so that only real changes (a hand, a moved
    piece) produce large differences; downsampling also makes everything after it cheaper.
    """
    raise NotImplementedError("TODO: implement preprocess_frame")


def frame_difference(a: np.ndarray, b: np.ndarray, *, downsample: int = 1,
                     blur_sigma: float = 0.0) -> float:
    """Mean absolute difference between two frames, in [0, 255] intensity units.

    Color frames are averaged to grayscale first; optionally downsampled and blurred
    (see preprocess_frame). With the defaults this is the raw per-pixel mean difference.
    """
    raise NotImplementedError("TODO: implement frame_difference")


def _per_square_mean(img: np.ndarray, square_px: float, margin_px: float = 0.0,
                     white_at_bottom: bool = True) -> np.ndarray:
    """Mean of a (H, W) image over each board square -> (64,) in square-index order (a1=0).

    square_px / margin_px are in the pixel units of `img` (may be fractional after
    downsampling; square borders are rounded to whole pixels).
    """
    raise NotImplementedError("TODO: implement _per_square_mean")


def square_differences(a: np.ndarray, b: np.ndarray, square_px: int, margin_px: int = 0, *,
                       downsample: int = 1, blur_sigma: float = 0.0,
                       white_at_bottom: bool = True) -> np.ndarray:
    """Per-square mean absolute difference between two warped top-down frames.

    `square_px` / `margin_px` describe the full-resolution warped image (configs/camera.yaml
    `warp:`). Returns a (64,) array in python-chess square order (a1 first).
    """
    raise NotImplementedError("TODO: implement square_differences")


def changed_squares_between(a: np.ndarray, b: np.ndarray, square_px: int, margin_px: int = 0,
                            threshold: float = 10.0, **kwargs) -> list[str]:
    """Names of squares whose mean absolute difference exceeds `threshold` (a1 order)."""
    raise NotImplementedError("TODO: implement changed_squares_between")


def skin_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of "skin-ish" pixels using a fixed HSV box (OpenCV H in 0..180).

    Deliberately crude: H in [0, 25] or [165, 180], S in [40, 200], V >= 60. Wooden boards
    and brown pieces also fall in this range, which is why StableFrameDetector only counts
    skin pixels that are NEW compared with the reference (pre-motion) frame.
    Tune the box on real footage (lighting and skin tones vary).
    """
    raise NotImplementedError("TODO: implement skin_mask")


# --------------------------------------------------------------------------- stable frames

class State(str, Enum):
    IDLE = "idle"          # board static, nothing happening
    MOTION = "motion"      # large frame differences (hand over the board)
    SETTLING = "settling"  # differences small again, waiting for settle_frames in a row
    STABLE = "stable"      # emitted for exactly one frame after settling; then back to IDLE


class StableFrameDetector:
    """State machine IDLE -> MOTION -> SETTLING -> STABLE -> IDLE.

    Feed frames with update(frame); it returns True exactly once per motion episode, on the
    frame where the board has been still for `settle_frames` consecutive frames after at
    least `min_motion_frames` frames of motion. `stable_frame` / `reference_frame` hold the
    frames after and before the episode.

    Motion statistic: frames are converted to gray, block-downsampled by `downsample` and
    blurred (`blur_sigma`, in downsampled pixels). Then
      - without board geometry: mean absolute difference over the whole image;
      - with `square_px` (warped image geometry from configs/camera.yaml): the MAX over the
        64 per-square mean differences, so a small hand at the board edge is not averaged
        away. `last_square_diff` holds the per-square values.

    Hand-presence heuristic (checked only at the moment the detector would fire, comparing
    the candidate stable frame with the reference frame from before the motion):
      - changed-area test: if more than `max_changed_fraction` of the (downsampled) pixels
        differ by more than `pixel_change_threshold`, something big is still on the board.
        A legal move changes at most 4 squares (castling) = 6% of the board, a hand/arm
        resting on it usually much more.
      - optional skin test (`skin_check=True`, BGR colour frames only): more than
        `skin_fraction` of the pixels are skin-coloured now but were not in the reference.
    If a hand is detected the detector keeps waiting; after `hand_timeout_frames` still
    frames it fires anyway (a permanent lighting change must not block it forever).

    Defaults were chosen on synthetic frames: tune diff_threshold (between the noise floor
    and hand motion; plot `last_diff` over a recorded game) and settle_frames (~0.3-0.5 s).
    """

    def __init__(self, diff_threshold: float = 4.0, settle_frames: int = 10,
                 min_motion_frames: int = 2, *, downsample: int = 4, blur_sigma: float = 1.0,
                 square_px: int | None = None, margin_px: int = 0,
                 white_at_bottom: bool = True, square_change_threshold: float = 10.0,
                 hand_check: bool = True, pixel_change_threshold: float = 25.0,
                 max_changed_fraction: float = 0.2, skin_check: bool = False,
                 skin_fraction: float = 0.02, hand_timeout_frames: int | None = None) -> None:
        raise NotImplementedError("TODO: implement __init__")

    def reset(self) -> None:
        raise NotImplementedError("TODO: implement reset")

    # -- helpers
    def _prep(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO: implement _prep")

    def _square_means(self, diff: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO: implement _square_means")

    def _motion_statistic(self, p_prev: np.ndarray, p_cur: np.ndarray) -> float:
        raise NotImplementedError("TODO: implement _motion_statistic")

    def hand_present(self, frame: np.ndarray, frame_p: np.ndarray | None = None) -> bool:
        """Heuristic: is something large (a hand) on the board compared with the reference?"""
        raise NotImplementedError("TODO: implement hand_present")

    def changed_squares(self, threshold: float | None = None) -> list[str]:
        """Squares that differ before/after the last stable event (needs square_px).

        Compares stable_frame with the reference frame as it was when the event fired
        (reference_frame itself moves on while the board stays idle).

        A cheap cross-check for infer_move: a normal move changes 2 squares, castling and
        en passant 3-4. Many changed squares hint at a bumped board or a lighting change.
        """
        raise NotImplementedError("TODO: implement changed_squares")

    # -- main entry point
    def update(self, frame: np.ndarray) -> bool:
        raise NotImplementedError("TODO: implement update")


# --------------------------------------------------------------------------- move inference

Candidate = Union[chess.Move, None, tuple]  # single move, "no move", or (move1, move2)


@dataclass
class MoveResult:
    move: chess.Move | None        # None = board judged unchanged; first ply for two-ply
    san: str | None                # SAN in the previous position ("e4 e5" for two plies)
    score: float                   # log-likelihood of the best candidate (minus penalties)
    runner_up: Candidate           # second-best candidate (None may mean "no move")
    margin: float                  # score(best) - score(runner_up), >= 0
    ambiguous: bool                # margin below threshold -> ask for confirmation / wait
    ranking: list[tuple[Candidate, float]] = field(default_factory=list, repr=False)
    moves: list[chess.Move] = field(default_factory=list)  # all plies (0, 1 or 2)
    sans: list[str] = field(default_factory=list)
    turn: chess.Color | None = None   # colour that made the (first) move; None for no move
    turn_flipped: bool = False        # True if the move was found with the turn flipped
    two_ply_searched: bool = False    # two-ply candidates were scored
    deficit: float = 0.0              # upper bound - best single-ply score (>= 0), in nats


def placement_log_likelihood(labels: Sequence[str], log_probs: np.ndarray) -> float:
    """Sum over squares of log P(square has this label)."""
    raise NotImplementedError("TODO: implement placement_log_likelihood")


def _flip_turn(board: chess.Board) -> chess.Board:
    raise NotImplementedError("TODO: implement _flip_turn")


def infer_move(prev_board: chess.Board, square_probs_after: np.ndarray, *,
               include_null: bool = True, ambiguity_margin: float = 2.0,
               eps: float = 1e-6, unknown_turn: bool = False,
               two_ply_threshold: float | None = None,
               two_ply_penalty: float = 1.0) -> MoveResult:
    """Most likely legal move from prev_board given (64, 13) probabilities of the new frame.

    Each candidate (every legal move, plus "no move" if include_null) is pushed onto a copy
    of prev_board and scored by the log-likelihood of the resulting piece placement, treating
    squares as independent. `ambiguity_margin` is in nats: 2.0 means the best candidate is
    ~7x more likely than the runner-up.

    unknown_turn: the side to move is not trusted (tracking started mid-game). Legal moves
        of BOTH colours are scored (the turn is flipped on a copy, en passant cleared) and
        the result reports which colour moved in `turn` / `turn_flipped`.
    two_ply_threshold: if not None, and the best single-ply candidate explains the frame
        poorly - its score is more than this many nats below the upper bound
        sum_sq max_c log p (the score of the per-square argmax placement) - then all legal
        move PAIRS are scored too (a stable frame between two plies was missed). Pairs pay
        `two_ply_penalty` nats (prior: missing a stable frame is rarer than not).
        Ranking entries for pairs use a (move1, move2) tuple as the candidate.
    """
    raise NotImplementedError("TODO: implement infer_move")


def changed_squares(prev_labels: Sequence[str], new_labels: Sequence[str]) -> list[str]:
    """Names of squares whose label differs, in square-index order (a1 first)."""
    raise NotImplementedError("TODO: implement changed_squares")


# --------------------------------------------------------------------------- frame sources

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _natural_key(path: Path) -> list:
    """Sort key so that frame_2.png comes before frame_10.png."""
    raise NotImplementedError("TODO: implement _natural_key")


def iter_frames(source: str | Path | Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """Yield frames from a directory of images (natural sort order = time order), a video
    file (cv2.VideoCapture) or any iterable of arrays."""
    raise NotImplementedError("TODO: implement iter_frames")


# --------------------------------------------------------------------------- tracking

ProbaFn = Callable[[np.ndarray], np.ndarray]  # warped frame -> (64, 13) probabilities
AskFn = Callable[[chess.Board, MoveResult], "chess.Move | None"]


@dataclass
class MoveEvent:
    frame_index: int
    result: MoveResult
    fen_after: str
    kind: str = "move"             # "move" (accepted), "ambiguous" or "no_move"
    probs: np.ndarray | None = field(default=None, repr=False)


class MoveTracker:
    """Detector + classifier + infer_move over a frame stream, maintaining the game board.

    `board_proba` maps a warped top-down frame to (64, 13) probabilities; build it from
    capture.py's crop function + an M4 model's predict_proba.

    On every stable frame:
      - best candidate is "no move" (hand passed over, a piece was adjusted) -> recorded in
        `no_move_events`, board unchanged;
      - result ambiguous -> `on_ambiguous(board, result)` is asked if given (e.g. the robot
        UI asks the player); it may return the confirmed legal move. Otherwise the event is
        recorded in `ambiguous_events` and the board is kept: the next stable frame is
        compared with the same board (two-ply search can then catch up);
      - else the move(s) are pushed and a MoveEvent is appended to `events` and returned.
    `history` holds every stable-frame event of any kind, in order.

    unknown_turn: do not trust whose turn it is until the first accepted move (then the
    turn is known). two_ply_threshold / two_ply_penalty: see infer_move; None disables.
    """

    def __init__(self, board_proba: ProbaFn, start_board: chess.Board | None = None,
                 detector: StableFrameDetector | None = None,
                 ambiguity_margin: float = 2.0, *, unknown_turn: bool = False,
                 two_ply_threshold: float | None = 4.0, two_ply_penalty: float = 1.0,
                 on_ambiguous: AskFn | None = None) -> None:
        raise NotImplementedError("TODO: implement __init__")

    def _ask(self, result: MoveResult) -> MoveResult | None:
        """Let the caller confirm an ambiguous result; returns an accepted result or None."""
        raise NotImplementedError("TODO: implement _ask")

    def _apply(self, result: MoveResult) -> None:
        raise NotImplementedError("TODO: implement _apply")

    def _record(self, kind: str, result: MoveResult, probs: np.ndarray) -> MoveEvent:
        raise NotImplementedError("TODO: implement _record")

    def process_frame(self, frame: np.ndarray) -> MoveEvent | None:
        """Feed one warped frame; return a MoveEvent when a move was recognized."""
        raise NotImplementedError("TODO: implement process_frame")

    def run(self, frames: str | Path | Iterable[np.ndarray],
            on_event: Callable[[MoveEvent], None] | None = None) -> list[MoveEvent]:
        """Process a whole stream: a directory of frames, a video file or an iterable of
        (already warped) frames. `on_event` is called for every accepted move."""
        raise NotImplementedError("TODO: implement run")


# --------------------------------------------------------------------------- evaluation

def _load_game(pgn: str | Path | chess.pgn.Game) -> chess.pgn.Game:
    """Accept a chess.pgn.Game, a path to a .pgn file, or PGN text."""
    raise NotImplementedError("TODO: implement _load_game")


def _special_kind(board: chess.Board, move: chess.Move) -> str | None:
    raise NotImplementedError("TODO: implement _special_kind")


def evaluate_on_game(pgn_path: str | Path | chess.pgn.Game,
                     frames_dir: str | Path | Iterable[np.ndarray],
                     board_proba: ProbaFn | None = None, *,
                     out_dir: str | Path | None = None,
                     frame_plies: Sequence[int] | None = None,
                     lookahead: int = 4, **tracker_kwargs) -> dict:
    """Replay one recorded game through MoveTracker and score it against its PGN.

    Inputs: the game's PGN (ground truth; path, PGN text or chess.pgn.Game), the frames (a
    directory of warped frames whose names sort in time order, a video file, or an iterable
    of arrays) and `board_proba` (frame -> (64, 13) probabilities; for a raw video it must
    also do the warp). `tracker_kwargs` go to MoveTracker (detector, two_ply_threshold, ...).

    Ground truth for each stable frame = how many plies of the PGN had been played when it
    was taken. If `frame_plies` (true ply count per frame, e.g. manifest `move_idx`) is
    given it is used; otherwise it is estimated as the PGN position among the next
    `lookahead` plies that best matches the frame's probabilities (fine when the
    classifier is decent; prefer frame_plies when available).

    Scoring (tracker at ply k, the stable frame shows ply j):
      - accepted detection equal to PGN plies k, k+1, ... -> those plies are correct;
      - wrong detection -> one error (+ missed for further plies it skipped), or spurious
        if nothing had happened (j <= k); the tracker is then RESYNCED to the true position
        so one mistake does not cascade (game_completed becomes False);
      - no detection although j > k -> the tracker may still catch up (ambiguous frame,
        then two-ply search); if it falls further behind than it can recover, the skipped
        plies count as missed and it is resynced. Plies never reached by the end are missed.

    Returns (and writes to out_dir/move_metrics.json when out_dir is given):
        n_moves, correct, move_accuracy (= correct / n_moves), wrong, missed, spurious,
        ambiguous (stable frames flagged ambiguous), resyncs,
        special_moves {castling|en_passant|promotion: {total, correct, accuracy}},
        game_completed (full game reproduced without any resync), events (per stable frame).
    """
    raise NotImplementedError("TODO: implement evaluate_on_game")


# --------------------------------------------------------------------------- simulation

# Synthetic "camera": each square is drawn as a flat patch whose intensity encodes its
# label, so a fake classifier can read the position back from any still frame.
_SIM_BASE, _SIM_STEP = 30.0, 15.0


def render_board(board: chess.Board, square_px: int = 8) -> np.ndarray:
    """Synthetic top-down image (a8 top-left): square intensity = 30 + 15 * class index."""
    raise NotImplementedError("TODO: implement render_board")


@dataclass
class SimulatedGame:
    frames: list[np.ndarray]
    board_proba: ProbaFn            # frame -> noisy one-hot probabilities of what it shows
    frame_plies: list[int]          # true number of plies played at each frame
    boards: list[chess.Board]       # true position after 0..n plies
    square_px: int


def simulate_game_frames(pgn: str | Path | chess.pgn.Game, noise: float = 0.1, *,
                         seed: int = 0, square_px: int = 8, still_frames: int = 15,
                         motion_frames: int = 6, sensor_noise: float = 1.0,
                         hand_fraction: float = 0.4,
                         skip_pause_after: Iterable[int] = (),
                         spurious_motion_after: Iterable[int] = ()) -> SimulatedGame:
    """Synthetic frame stream + fake classifier for a PGN, to test the tracker without a camera.

    Stream: still frames of the start position, then for every ply `motion_frames` "hand"
    frames (a random-noise blob covering `hand_fraction` of the board at a random place;
    the position under it switches half way) followed by `still_frames` still frames of the
    new position. Still frames carry Gaussian sensor noise (`sensor_noise`, intensity units).

    skip_pause_after: ply numbers (1 = after the first move) with NO still pause, so the
        next ply's motion follows immediately -> a missed stable frame.
    spurious_motion_after: ply numbers (0 = before the first move) after which an extra
        motion episode happens without any move (hand hovering) -> should give "no move".

    board_proba(frame) reads each square's mean intensity back to a label (a perfect
    "classifier") and returns (1 - noise) * one_hot + noise * Dirichlet(1) per square.
    """
    raise NotImplementedError("TODO: implement simulate_game_frames")
