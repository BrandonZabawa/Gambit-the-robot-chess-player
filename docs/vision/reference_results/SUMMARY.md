# Class reference results (SIMULATED sessions)

All numbers come from `scripts/run_class_pipeline.py` on images rendered by `sim.py`
(board camera geometry from gambit_bringup, randomized lighting and camera jitter).
They are not real-board results.

## M3: calibration and board geometry
- ChArUco calibration: 25/25 views, mean reprojection error **0.128 px** (RMS 0.161 px)
- Intrinsics vs true camera: fx 0.06%, fy 0.08%, cx 0.30%, cy 0.02%
- ArUco homography: markers found in 19/20 random sessions; square-center error mean **0.30 px**, max **0.76 px**; all 64 centers inside their true square in 19/19 frames
- Figures: `fig_sim_frame.png`, `fig_grid_overlay.png`

## M4: board state recognition
- Dataset: 5 sessions, 398 positions, 25472 crops; test session sim_s5 (82 positions)
- CNN: ResNet-18, random init, trained 41.1 min on cpu

| method | per-square acc | occupancy acc | full-board acc | legal rate |
|---|---|---|---|---|
| Baseline (color/edge, random forest) | n/a (coarse targets) | 0.7464 | n/a | n/a |
| ResNet-18 | 0.9354 | 0.9954 | 0.0366 | 0.0488 |
| ResNet-18 + repair | 0.9453 | | 0.2805 | 1.0000 |

- Baseline color3 accuracy: 0.6059
- Figures: `confusion_matrix.png`, `failures.png` (in this folder)
- chesscog comparison: not run (needs a separate chesscog install; its models are trained on
  real pieces, so the simple sim pieces are not a fair test).

## M5: move detection
- 3 replayed games, 95 moves, simulated hand between moves
- Move accuracy **0.9895** (94/95); wrong 1, missed 0, spurious 0, ambiguous 2
- Special moves: castling 2/2, en_passant 1/1, promotion 0/1

Total runtime: 51.3 min.
