# Class reference solution (branch `claude/class-reference-solution`)

> File paths in the table below are relative to `gambit_vision/`, except the results, which now live at the repo root in `docs/vision/reference_results/`. The branch has been merged into `main`.

A finished version of the CAP5415 pieces (M3, M4, M5), run end to end on simulated images.
**It is an answer key, not a submission.** `main` keeps the skeleton (signatures, docstrings,
contracts, tests) for you to write yourself; use this branch to check your work after you've
tried a piece, not before.

## What is here

| File | Deliverable | What it does |
|---|---|---|
| `src/gambit_vision/calibration.py` | M3 | ChArUco board, corner detection, `cv2.calibrateCamera`, reprojection error, save/load intrinsics |
| `src/gambit_vision/homography.py` | M3 | Board geometry from `board.yaml`, ArUco detection, board-plane homography, 8x8 grid, overlay, square-center error |
| `src/gambit_vision/capture.py` | M4 | Replay a game, label every ply from the known position, write crops + `manifest.csv`; `frame_to_probs` for live inference |
| `src/gambit_vision/sim.py` | sim | OpenCV stand-in for the Gazebo camera: board, frame, markers, cylinder pieces, randomized lighting and camera per session, ChArUco views |
| `scripts/run_class_pipeline.py` | M3-M5 | Calibrate -> homography check -> capture 5 sessions -> train baseline + ResNet-18 -> evaluate -> move detection on replayed games -> `SUMMARY.md` |
| `configs/class_reference.yaml` | | Sessions, training settings for the pipeline |
| `tests/test_homography.py`, `test_calibration.py`, `test_capture.py` | | Tests for the new modules |
| `docs/vision/reference_results/` | | Results of the full run (summary + figures) |

The M4/M5 modules (`dataset`, `baseline`, `train`, `board_assembly`, `evaluate`,
`move_detection`) are the implemented versions that were on `main` before the skeleton.

## Run it

```bash
cd gambit_vision
pip install -e ".[train,dev]"
python -m pytest -q tests
python scripts/run_class_pipeline.py --quick     # ~3 min smoke run
python scripts/run_class_pipeline.py             # full run (CPU ~1 h, GPU minutes)
```

Results go to `results/class_reference/` (`SUMMARY.md`, `summary.json`, `metrics.json`,
`confusion_matrix.png`, `failures.png`, `move_metrics.json`, figures).

## Design decisions worth comparing with your own

- **Board corners from markers, not from the camera pose.** Even in sim, the pipeline uses the
  real M3 path (ArUco markers -> homography), so the simulated results exercise the same code
  the real board will.
- **Marker centers, not marker corners,** fix the homography: a marker's orientation on the
  board then doesn't matter.
- **One 13-class CNN** with board-level legality repair, rather than chesscog's two stages.
- **Sim sessions differ in camera pose and lighting** (domain randomization); splits are by session.
- **Move detection threshold tuned on the sim stream** (`diff_threshold=1.0`): still frames score
  ~0.1, a hand 2-6. Real footage needs its own tuning.
- **CPU run uses random init** because the ImageNet weights could not be downloaded in the build
  environment; on Colab set `cnn.pretrained: true` (and `freeze_backbone_epochs: 1`,
  `backbone_lr_mult: 0.1`).

## Limits

- Simulated images with simple cylinder pieces: the numbers are not real-board results.
- chesscog was not run (separate install; trained on real pieces, so not a fair test on sim pieces).
- No hand detection is needed in sim beyond the simulated arm; real games need tuning.
- Longer training did not help. A 16-epoch rerun on the same data (`--reuse-data --epochs 16`)
  reached 0.966 validation accuracy, but on the test session it scored lower: per-square 0.918,
  full-board 0.012, M5 93/95. It overfits the three training sessions, and sim_s5's lighting is
  a domain gap. The committed results (`docs/vision/reference_results/`) are from the 8-epoch run.
  Better levers: pretrained weights, more sessions, stronger color augmentation, and early stopping on val.
