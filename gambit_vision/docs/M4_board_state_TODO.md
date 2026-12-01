# M4 TODO: board state recognition

> **Skeleton note (Dec 2):** the function bodies on `main` were removed so you can write them yourself; the tests in `gambit_vision/tests/` are the acceptance checks (`python -m pytest -q gambit_vision/tests`). Items marked [x] below describe what the finished version does, as a spec. A finished reference is on `claude/class-reference-solution`.

Numbering follows the master deliverables doc (see `docs/ROADMAP.md` at the repo root).
M4 = capture and auto-labeling, a classical baseline, ResNet-18 on 13 classes, board assembly
with a legality check, and evaluation including the chesscog comparison.

Status: **skeleton.** Signatures, docstrings and tests are in place; every function body is yours to write.

## Acceptance test (from the master doc)
Labeled crops for at least 50 positions, split by capture session; per-square accuracy,
full-board accuracy and a confusion matrix on the held-out session; chesscog run on the same
test set. Roadmap target: correct FEN on 95% of 50 positions (the proposal only promises to
report what you get).

---

## Part A: capture and auto-labeling (not written)
Sim first: there is no physical board yet, so the first sessions come from Gazebo.

- [ ] **Sim data generator** (`capture.py` or `gambit_sim/`): replay PGN games by teleporting
      pieces (`/world/gambit_chess/set_pose`, see `docs/gazebo.md`), grab one `/camera/image`
      frame per ply, compute the board corners from the known camera pose, cut 64 crops with
      `dataset.crops_from_image`, write `manifest.csv` exactly as in `docs/contracts.md`.
- [ ] Vary lighting (and a little camera jitter) per session; name sessions `sim_*`.
- [ ] Save the full warped frame and the raw frame per ply (raw frames are what chesscog needs).
- [ ] Target: 5+ sessions (e.g. 3 train, 1 val, 1 test), at least 50 positions in the test set.
- [ ] Later, real board: same tool with real frames, sessions named `s01_*`, ...

## Part B: classifiers (spec; to write)
- [x] Manifest loading, session splits, label columns (`y`, `y_occ`, `y_color3`), `SquareCropDataset`.
- [x] `dataset.py:build_transforms`: ColorJitter (+ small hue), RandomAffine, horizontal flip,
      occasional Gaussian blur. No vertical flip: the crop is not symmetric up/down.
- [x] Shared board geometry in `dataset.py` (capture should reuse it): `CropGeometry` /
      `load_crop_geometry`, `warp_board` (corners a1, h1, h8, a8 -> top-down image),
      `crop_squares` (64 crops a1..h8), `crops_from_image`, `sort_corner_points`,
      `corner_orientations`.
- [x] Baseline: `hsv_histogram`, `edge_density` (Canny), `lbp_histogram` (numpy LBP);
      `train_baseline` writes train/val accuracy + confusion matrix to `baseline.json`.
- [x] `train.py:train_cnn`: class-weighted CrossEntropy, backbone LR = `lr * backbone_lr_mult`,
      head-only warm-up, cosine schedule, `best.pt` by val accuracy, `history.json`, TensorBoard.
- [x] Optional pretraining (`cfg.cnn.pretrain_on`: `chessred` | `synthetic`) with cached loaders.

Optional config keys (read with `config.cfg_get`): `backbone_lr_mult` [0.1], `weight_decay`
[1e-4], `num_workers` [2], `class_weighted_loss` [true], `pretrain_epochs` [5],
`pretrain_max_images` [all].

Remaining:
- [ ] Fill `data.train_sessions / val_sessions / test_sessions` in `configs/train.yaml`.
- [ ] Look at a few augmented crops; adjust `cnn.augment` if they look unrealistic.
- [ ] ChessReD (if used): check `annotations.json` against the field names in the
      `load_chessred` docstring (written from memory, marked "verify").
- [ ] Tune baseline hyperparameters on the val sessions.
- [ ] Train in Colab: `pip install -e gambit_vision[train]`, `gambit-vision train-cnn --run-name sim_only`.
- [ ] Experiments: `sim_only` now; `real_only` and `mixed` once real sessions exist
      (same held-out test sessions for every run).

## Part C: board assembly and evaluation (spec; to write)
- [x] `board_assembly.check_legality`: king counts, piece caps (promotion-aware), no back-rank
      pawns, kings not adjacent, check rule (with unknown or known turn).
- [x] `board_assembly.repair` / `assemble(..., repair=True)`: constrained fix of illegal boards
      using next-best classes ("snap to the nearest legal board", master doc Wave 1 item).
- [x] `evaluate.evaluate_model`: per-square, per-class, occupancy, color3, full-board, legal
      rate, low/high-confidence accuracy, repair rate; writes `metrics.json`, `per_square.csv`,
      `boards.csv`, `confusion_matrix.png`, `failures.png`.
- [x] `evaluate.evaluate_baseline`: occupancy + color3 metrics for the baseline.
- [x] `chesscog_compare.run_chesscog`, `run_chesscog_to_csv`, `compare` (tested with a fake
      recognizer only).

Remaining:
- [ ] Run both models on the test sessions (`gambit-vision evaluate <checkpoint>` for the CNN,
      `evaluate_baseline` from Python for the baseline), one `eval.run_name` each.
- [ ] Sweep `assembly.low_confidence_threshold` using `per_square.csv`.
- [ ] chesscog: install in a separate venv; it needs raw frames. On the sim's simple cylinder
      pieces it will likely do poorly, so either run it on ChessReD or on the real board later,
      or report it as future work.

## Results the report needs
| method | per-square acc | occupancy acc | full-board acc | legal rate | notes |
|---|---|---|---|---|---|
| Baseline (color/edge features) | n/a (coarse targets) | | n/a | n/a | occupancy + color only |
| ResNet-18 | | | | | |
| ResNet-18 + repair | | | | | |
| chesscog (pretrained) | | | | | ChessReD or real board |

Plus: the 13x13 confusion matrix, the dataset summary table (sessions, positions, crops), and
a few failure examples (`results/<run>/failures.png`).
