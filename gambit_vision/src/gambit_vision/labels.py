"""Shared label and square conventions. Every module imports from here.

Role in the pipeline
    This is the single source of truth for two things every stage must agree on:
    how the 64 squares are numbered and what the 13 classes are. If capture,
    training, board assembly and move detection used different conventions, a
    model trained on one would silently produce wrong boards in another, so all
    of them import these constants instead of redefining them.

Conventions
    Squares use python-chess indexing: a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63.
    Classes use FEN piece letters (uppercase white, lowercase black) plus "empty".

Work done (M4): defined the 13-class label set, the coarser baseline targets
(occupancy, color), and the board <-> label-list conversions used by capture
(auto-labeling from a known position) and by board assembly (labels -> FEN).
"""

from __future__ import annotations

import chess

# Order is fixed: model output index i means CLASSES[i]. Do not reorder after training,
# or every saved checkpoint will map its outputs to the wrong pieces.
CLASSES: tuple[str, ...] = (
    "empty",
    "P", "N", "B", "R", "Q", "K",   # white
    "p", "n", "b", "r", "q", "k",   # black
)
NUM_CLASSES = len(CLASSES)  # 13
# Reverse lookup: label string -> model output index (e.g. "Q" -> 5).
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
EMPTY = 0  # index of "empty" in CLASSES; used to test occupancy from a class index

# Baseline (M4) predicts coarser targets derived from the 13 classes.
# A color/edge feature classifier can tell "is something here" and "light or dark piece"
# but not piece type, so it is scored on these targets instead of all 13 classes.
OCCUPANCY = ("empty", "occupied")
COLOR3 = ("empty", "white", "black")

SQUARE_NAMES: tuple[str, ...] = tuple(chess.SQUARE_NAMES)  # index -> "a1".."h8"


def label_to_occupancy(label: str) -> int:
    """Collapse a 13-class label to the 2-class occupancy target.

    Returns 0 for "empty" and 1 for any piece. Used to build the baseline's
    occupancy targets and to score the CNN on occupancy for a like-for-like
    comparison with the baseline.
    """
    return 0 if label == "empty" else 1


def label_to_color3(label: str) -> int:
    """Collapse a 13-class label to the 3-class color target.

    Returns 0 for "empty", 1 for a white piece (uppercase FEN letter) and 2 for a
    black piece (lowercase). Index order matches COLOR3.
    """
    if label == "empty":
        return 0
    return 1 if label.isupper() else 2


def board_to_labels(board: chess.Board) -> list[str]:
    """Return the 64 square labels, in square-index order, for a python-chess board.

    This is how capture auto-labels its crops: the game replay knows the true
    position at every frame, so each crop's label comes straight from the board
    instead of being hand-annotated.
    """
    out = []
    for sq in chess.SQUARES:                 # 0..63, a1 first, h8 last
        piece = board.piece_at(sq)
        out.append("empty" if piece is None else piece.symbol())
    return out


def labels_to_board(labels: list[str]) -> chess.Board:
    """Build a board from 64 labels (inverse of board_to_labels).

    Only piece placement is set; side to move, castling rights and en passant are
    left at python-chess defaults because a single image cannot show them.
    Board assembly uses this to turn the classifier's 64 predictions into a board
    it can legality-check and print as FEN.

    Raises ValueError if the list is not exactly 64 long.
    """
    if len(labels) != 64:
        raise ValueError(f"expected 64 labels, got {len(labels)}")
    board = chess.Board(None)                # start from an empty board, not the opening
    for sq, lab in enumerate(labels):
        if lab != "empty":
            board.set_piece_at(sq, chess.Piece.from_symbol(lab))
    return board
