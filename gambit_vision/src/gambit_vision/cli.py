"""Single command-line entry point: `gambit-vision <command>` (run from gambit_vision/).

Command bodies stay thin: parse args, load config, call a function in the stage module.
Skeleton: every command body is yours to write (see the tests and docs/*_TODO.md).
Remaining work: docs/M3_calibration_TODO.md, M4_board_state_TODO.md, M5_move_detection_TODO.md.
"""

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(no_args_is_help=True, help="Gambit Vision pipeline commands.")

DEFAULT_CFG = Path("configs/train.yaml")


def _cfg(path: Path):
    raise NotImplementedError("TODO: implement _cfg")


@app.command()
def version() -> None:
    """Print the package version."""
    raise NotImplementedError("TODO: implement version")


# ---------------------------------------------------------------- M4: training
@app.command("list-sessions")
def list_sessions(config: Path = DEFAULT_CFG) -> None:
    """List capture sessions under data.crops_root with their crop counts."""
    raise NotImplementedError("TODO: implement list_sessions")


@app.command("train-baseline")
def train_baseline(config: Path = DEFAULT_CFG,
                   out: Path = Path("models/baseline/baseline.pkl")) -> None:
    """Fit the color/edge-feature baseline (occupancy + piece color)."""
    raise NotImplementedError("TODO: implement train_baseline")


@app.command("train-cnn")
def train_cnn(config: Path = DEFAULT_CFG, run_name: Optional[str] = None) -> None:
    """Fine-tune ResNet-18 on the 13 square classes."""
    raise NotImplementedError("TODO: implement train_cnn")


# ------------------------------------------------------- M4: assembly + eval
@app.command()
def evaluate(checkpoint: Path, config: Path = DEFAULT_CFG,
             run_name: Optional[str] = None) -> None:
    """Evaluate a CNN checkpoint on the test sessions; writes results/<run_name>/.

    The baseline is not 13-class (occupancy/color only), so it is evaluated
    separately; see docs/M4_board_state_TODO.md.
    """
    raise NotImplementedError("TODO: implement evaluate")


@app.command()
def assemble(probs: Path, threshold: float = 0.6) -> None:
    """Debug: turn a saved (64, 13) .npy probability array into a FEN."""
    raise NotImplementedError("TODO: implement assemble")


@app.command("chesscog-compare")
def chesscog_compare(ours: Path, chesscog: Path, out: Path) -> None:
    """Join our per-board predictions with chesscog's into chesscog_vs_ours.csv."""
    raise NotImplementedError("TODO: implement chesscog_compare")


# ------------------------------------------------------- M5: move detection
@app.command("eval-moves")
def eval_moves(pgn: Path, frames_dir: Path) -> None:
    """Replay a recorded game and report move-detection accuracy.

    Needs a frame -> (64, 13) board_proba function (homography warp + crops + CNN);
    that wiring needs M3 (homography) and M4 capture.py, which are still TODO, so this errors until it exists.
    """
    raise NotImplementedError("TODO: implement eval_moves")


if __name__ == "__main__":
    app()
