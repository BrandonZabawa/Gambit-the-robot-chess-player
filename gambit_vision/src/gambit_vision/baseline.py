"""M4 baseline: hand-crafted color + edge features -> scikit-learn classifier.

Predicts the coarse targets from labels.py: occupancy (empty/occupied) and color3
(empty/white/black). It does not tell piece types apart, so it is compared with the CNN at
the occupancy / color level, not on all 13 classes.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from gambit_vision.labels import COLOR3, OCCUPANCY

TARGETS = {"occupancy": ("y_occ", OCCUPANCY), "color3": ("y_color3", COLOR3)}


# --------------------------------------------------------------------------- features
def _gray(crop: np.ndarray) -> np.ndarray:
    raise NotImplementedError("TODO: implement _gray")


def hsv_histogram(crop: np.ndarray, bins: tuple[int, int, int] = (8, 4, 4)) -> np.ndarray:
    """Normalized 3D HSV histogram of an RGB crop, flattened (prod(bins),).

    Hue gets the most bins: it separates piece colors best; saturation / value bins help
    with white vs black pieces and with lighting. OpenCV hue range is [0, 180).
    Possible extension: separate histograms for the lower part of the crop (the square,
    occupancy) and the upper part (the piece body, color).
    """
    raise NotImplementedError("TODO: implement hsv_histogram")


def edge_density(crop: np.ndarray, low: int = 50, high: int = 150, grid: int = 2) -> np.ndarray:
    """Fraction of Canny edge pixels, overall and per cell of a grid x grid split
    (1 + grid*grid,). Empty squares have few edges; pieces have many.
    """
    raise NotImplementedError("TODO: implement edge_density")


def lbp_histogram(crop: np.ndarray, points: int = 8, radius: int = 1) -> np.ndarray:
    """Histogram of uniform local binary patterns on the gray crop (points + 2,).

    Small numpy implementation (no scikit-image dependency), same definition as
    skimage's method="uniform":
      1. For every pixel, sample `points` neighbours on a circle of `radius`
         (bilinear interpolation for off-grid positions).
      2. Bit p = 1 if neighbour p >= centre pixel.
      3. A pattern is "uniform" if the circular bit string has <= 2 0/1 transitions
         (edges, corners, flat spots). Uniform patterns get code = number of 1 bits
         (0..points); all others share code points + 1.
    The normalized histogram of codes describes texture: flat squares vs carved pieces.
    """
    raise NotImplementedError("TODO: implement lbp_histogram")


FEATURES = {"hsv_hist": hsv_histogram, "edge_density": edge_density, "lbp": lbp_histogram}


def extract_features(crops, features: list[str]) -> np.ndarray:
    """Stack the named features for each crop -> (N, D) float32."""
    raise NotImplementedError("TODO: implement extract_features")


# --------------------------------------------------------------------------- classifier
def make_estimator(kind: str, **params):
    """StandardScaler + the chosen sklearn classifier, with predict_proba enabled.

    Extra keyword args override the classifier defaults, e.g. make_estimator("svm", C=10)
    or make_estimator("random_forest", n_estimators=500) when tuning on the val sessions.
    """
    raise NotImplementedError("TODO: implement make_estimator")


class BaselineClassifier:
    """One sklearn model per target ("occupancy", "color3") on shared features."""

    def __init__(self, features: list[str], classifier: str = "svm",
                 targets: tuple[str, ...] = ("occupancy", "color3")):
        raise NotImplementedError("TODO: implement __init__")

    def featurize(self, crops) -> np.ndarray:
        raise NotImplementedError("TODO: implement featurize")

    def fit(self, crops, y: dict[str, np.ndarray]) -> "BaselineClassifier":
        """y maps target name -> int labels (e.g. df["y_occ"]). Features are computed once."""
        raise NotImplementedError("TODO: implement fit")

    def predict_proba(self, crops, target: str = "color3") -> np.ndarray:
        """(N, len(OCCUPANCY)) or (N, len(COLOR3)) probabilities for one target.

        Columns follow the class order in labels.OCCUPANCY / COLOR3. Note: this is not the
        (N, 13) model contract; the baseline cannot see piece types.
        If a class was missing from the training data, sklearn has no column for it; we
        re-insert a zero column so the shape is always fixed.
        """
        raise NotImplementedError("TODO: implement predict_proba")

    def predict(self, crops, target: str = "color3") -> np.ndarray:
        raise NotImplementedError("TODO: implement predict")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("TODO: implement save")

    @staticmethod
    def load(path: str | Path) -> "BaselineClassifier":
        raise NotImplementedError("TODO: implement load")


def evaluate_baseline(clf: BaselineClassifier, crops, y: dict[str, np.ndarray]) -> dict:
    """Accuracy + confusion matrix (rows = true, cols = predicted) per target."""
    raise NotImplementedError("TODO: implement evaluate_baseline")


def train_baseline(cfg, out_path: str | Path = "models/baseline/baseline.pkl") -> BaselineClassifier:
    """Fit the baseline on cfg.data.train_sessions, report val accuracy, save to out_path.

    Also writes <out_path without suffix>.json (e.g. models/baseline/baseline.json) with
    train and val accuracy + confusion matrices per target, the sessions used and the
    settings, so M4 / the report can pick the numbers up.
    """
    raise NotImplementedError("TODO: implement train_baseline")
