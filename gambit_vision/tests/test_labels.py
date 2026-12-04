"""Tests for labels.py: the 13-class set and board <-> label conversions every stage relies on."""

import chess

from gambit_vision.labels import (
    CLASSES, NUM_CLASSES, board_to_labels, label_to_color3, labels_to_board,
)


def test_thirteen_classes():
    """There are 13 classes and index 0 is "empty" (the model output contract)."""
    assert NUM_CLASSES == 13 and CLASSES[0] == "empty"


def test_board_roundtrip():
    """board_to_labels puts pieces on the right squares and labels_to_board inverts it."""
    board = chess.Board()
    labels = board_to_labels(board)
    assert labels[chess.E1] == "K" and labels[chess.E8] == "k" and labels[chess.E4] == "empty"
    assert labels_to_board(labels).board_fen() == board.board_fen()


def test_color3():
    """The coarse color target maps empty/white/black to 0/1/2."""
    assert [label_to_color3(x) for x in ("empty", "Q", "q")] == [0, 1, 2]
