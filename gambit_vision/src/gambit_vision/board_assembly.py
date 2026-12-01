"""M4: combine 64 square predictions into a board state.

Input: a (64, 13) probability array from any square classifier (rows in python-chess
square order a1..h8, columns in labels.CLASSES order). See docs/contracts.md.
Output: a BoardPrediction (FEN, per-square labels/confidence, low-confidence squares,
legality verdict).

Pipeline:
    probs --argmax--> labels --check_legality--> issues
    (optional) illegal? --repair--> most plausible legal labels nearby
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from gambit_vision.labels import CLASS_TO_INDEX, CLASSES, NUM_CLASSES, SQUARE_NAMES, labels_to_board

# Hard caps per piece letter (8 pawns can promote, so e.g. at most 1 + 8 = 9 queens).
MAX_PIECES = {"K": 1, "Q": 9, "R": 10, "B": 10, "N": 10, "P": 8}
MAX_PER_COLOR = 16
# Pieces each side starts with. Anything above this must come from a promotion, and every
# promotion uses up one pawn: sum(extra pieces) <= 8 - pawns. Tighter than the fixed caps.
START_COUNTS = {chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 2, chess.KNIGHT: 2}

COLOR_NAMES = {chess.WHITE: "white", chess.BLACK: "black"}
KING_CLASS = {chess.WHITE: CLASS_TO_INDEX["K"], chess.BLACK: CLASS_TO_INDEX["k"]}
PAWN_CLASSES = [CLASS_TO_INDEX["P"], CLASS_TO_INDEX["p"]]
BACK_RANK_SQUARES = [sq for sq in chess.SQUARES if chess.square_rank(sq) in (0, 7)]


@dataclass
class BoardPrediction:
    fen: str                       # piece placement only (board_fen), e.g. "rnbqkbnr/pppppppp/8/..."
    labels: list[str]              # 64 labels, square-index order
    confidence: list[float]        # 64 probabilities of the output label (= max-prob unless repaired)
    low_confidence: list[str] = field(default_factory=list)  # square names below threshold
    legal: bool = True
    issues: list[str] = field(default_factory=list)          # human-readable problems
    repaired: bool = False                                   # True if repair() changed labels
    changed_squares: list[str] = field(default_factory=list)  # squares changed by repair()


# --------------------------------------------------------------------------- legality
def _problems(board: chess.Board, turn: chess.Color | None = None) -> list[tuple[str, int]]:
    """All plausibility problems as (message, severity) pairs.

    Severity is roughly "how many squares must change to fix it". repair() minimizes the
    summed severity; check_legality() only reports the messages.
    """
    raise NotImplementedError("TODO: implement _problems")


def check_legality(board: chess.Board, turn: chess.Color | None = None) -> list[str]:
    """Plausibility checks on piece placement. Empty list = no problems found.

    turn: side to move if known (e.g. from the game record); None = unknown, then only
    turn-independent checks are applied.
    """
    raise NotImplementedError("TODO: implement check_legality")


def _score(labels_idx: np.ndarray, turn: chess.Color | None) -> int:
    raise NotImplementedError("TODO: implement _score")


# --------------------------------------------------------------------------- repair
def repair(
    probs: np.ndarray,
    issues: list[str] | None = None,
    max_steps: int = 8,
    turn: chess.Color | None = None,
) -> np.ndarray | None:
    """Constrained fixing of an illegal board.

    Works on a boolean mask `allowed` (64, 13): each step forbids some classes on some
    squares, and the label of a square is always its most probable *allowed* class.

      1. Kings: each color gets exactly one king. If there are several, keep the one with
         the highest king probability; if there is none, put it on the square with the
         highest king probability. All other squares are forbidden that king class
         (so they fall back to their best non-king class).
      2. Pawns can never stand on rank 1 or 8: forbid P/p there (-> best non-pawn class).
      3. Greedy: while problems remain (at most `max_steps` times), try switching every
         square to its next-best allowed class; among the switches that reduce the total
         violation score, apply the cheapest one (smallest drop in log-probability).

    Returns the masked + renormalized (64, 13) probs (argmax gives the repaired labels),
    or None if no legal board was reached. If `issues` is an empty list the board is
    taken as legal and a copy of probs is returned.
    """
    raise NotImplementedError("TODO: implement repair")


# --------------------------------------------------------------------------- assemble
def assemble(
    probs: np.ndarray,
    threshold: float = 0.6,
    expected_board: chess.Board | None = None,
    repair: bool = False,
    turn: chess.Color | None = None,
) -> BoardPrediction:
    """Turn (64, 13) class probabilities into a BoardPrediction.

    threshold: squares whose output-label probability is below this are flagged as
        low-confidence (config: assembly.low_confidence_threshold).
    expected_board: optional prior (e.g. the previous position from M5). Only used to
        report disagreements in `issues` (M5 does the move-level reasoning).
    repair: if True and the argmax board is illegal, run repair(). On success the
        repaired labels are returned with legal=True, repaired=True, `changed_squares`,
        and `issues` lists the original problems ("fixed: ...") and each change.
    turn: side to move if known; enables the "side not to move is in check" check.
    """
    raise NotImplementedError("TODO: implement assemble")


_repair = repair  # inside assemble() the `repair` flag shadows the function name
