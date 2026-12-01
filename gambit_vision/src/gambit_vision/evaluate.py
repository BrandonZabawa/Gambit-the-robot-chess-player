"""M4: evaluation metrics and the results/<run_name>/ report.

Outputs (docs/contracts.md) in results/<run_name>/:
    metrics.json          headline numbers (see evaluate_model)
    per_square.csv        one row per test crop (true/pred label, confidence, ...)
    boards.csv            one row per test frame (fen_true, fen_pred, fen_pred_repaired, ...)
                          -> input for chesscog_compare.compare()
    confusion_matrix.png  13x13, row-normalized
    failures.png          most confident wrong crops (failure_gallery)
Heavy imports (sklearn, matplotlib, pandas, dataset) are done inside functions so this
module imports without them (and without torch).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from gambit_vision.labels import CLASSES, COLOR3, label_to_color3, label_to_occupancy


# --------------------------------------------------------------------------- metrics
def per_square_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Fraction of square crops whose predicted label equals the true label."""
    raise NotImplementedError("TODO: implement per_square_accuracy")


def full_board_accuracy(true_fens: Sequence[str], pred_fens: Sequence[str]) -> float:
    """Fraction of boards where the predicted placement matches exactly (all 64 squares).

    Compares only the piece-placement field, so full FENs and board_fens both work.
    """
    raise NotImplementedError("TODO: implement full_board_accuracy")


def per_class_accuracy(y_true: Sequence[str], y_pred: Sequence[str],
                       classes: Sequence[str] = CLASSES) -> dict[str, float | None]:
    """Recall per true class: of the crops that really are class c, the fraction predicted c.

    Classes absent from y_true map to None (JSON null) rather than NaN.
    """
    raise NotImplementedError("TODO: implement per_class_accuracy")


def occupancy_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Accuracy of empty-vs-occupied derived from 13-class labels (comparable with the baseline)."""
    raise NotImplementedError("TODO: implement occupancy_accuracy")


def color3_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Accuracy of empty/white/black derived from 13-class labels (comparable with the baseline)."""
    raise NotImplementedError("TODO: implement color3_accuracy")


def confusion_matrix_plot(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    out_path: str | Path,
    normalize: bool = True,
    title: str = "Square classifier confusion matrix",
    class_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Save a confusion matrix (rows = true, cols = predicted) and return it.

    class_names defaults to the 13 labels.CLASSES; pass e.g. labels.COLOR3 for the baseline.
    """
    raise NotImplementedError("TODO: implement confusion_matrix_plot")


def failure_gallery(per_square, out_path: str | Path, n: int = 24, cols: int = 8,
                    pred_col: str = "pred") -> int:
    """Save a grid of the most confidently wrong crops (good slides for "failure cases").

    per_square: DataFrame with columns path, square, label, `pred_col`, confidence
        (as written by evaluate_model). Returns the number of crops drawn (0 = no file).
    """
    raise NotImplementedError("TODO: implement failure_gallery")


# --------------------------------------------------------------------------- data access
def _prepare(cfg):
    """cfg -> (cfg dict, output dir, test manifest DataFrame)."""
    raise NotImplementedError("TODO: implement _prepare")


def iter_frames(df) -> Iterator[tuple[str, str, object, list[np.ndarray]]]:
    """Yield (session_id, frame_id, frame_rows, crops) per frame.

    frame_rows: the 64 manifest rows sorted into square-index order (a1, b1, ..., h8);
    crops: the matching RGB images via dataset.read_crop. Raises if a frame is incomplete.
    """
    raise NotImplementedError("TODO: implement iter_frames")


def _nan_to_none(x):
    raise NotImplementedError("TODO: implement _nan_to_none")


def _write_metrics(metrics: dict, out_dir: Path) -> None:
    raise NotImplementedError("TODO: implement _write_metrics")


# --------------------------------------------------------------------------- 13-class model
def evaluate_model(cfg, classifier) -> dict:
    """Run `classifier` on the held-out test sessions and write results/<run_name>/.

    cfg: parsed configs/train.yaml (uses data.crops_root, data.test_sessions,
        assembly.low_confidence_threshold, eval.run_name, eval.results_dir).
    classifier: anything with predict_proba(crops) -> (N, 13) (the CNN, or a fake in tests).
    Every board is assembled twice: plain argmax, and with repair=True.
    Returns the metrics dict that is also written to metrics.json.
    """
    raise NotImplementedError("TODO: implement evaluate_model")


# --------------------------------------------------------------------------- baseline
def evaluate_baseline(cfg, baseline_classifier) -> dict:
    """Evaluate the M4 baseline (occupancy + color3 only) on the test sessions.

    baseline_classifier: a baseline.BaselineClassifier (anything with
        predict(crops, target=...) -> int labels and a `targets` tuple).
    Writes per_square.csv, metrics.json and confusion_matrix_<target>.png to
    results/<run_name>/ (use a different run_name than the CNN run).
    Reports per-square accuracy per target and the fraction of boards where all 64
    squares are right at that level ("full-board" occupancy / color accuracy).
    """
    raise NotImplementedError("TODO: implement evaluate_baseline")
