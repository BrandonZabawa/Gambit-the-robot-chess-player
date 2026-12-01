# M3 TODO: camera and board calibration

> **Skeleton note (Dec 2):** the function bodies on `main` were removed so you can write them yourself; the tests in `gambit_vision/tests/` are the acceptance checks (`python -m pytest -q gambit_vision/tests`). A finished reference is on `claude/class-reference-solution`.

Numbering follows the master deliverables doc (see `docs/ROADMAP.md` at the repo root).
Status: **not started.** `src/gambit_vision/calibration.py` and `homography.py` are empty.

## Acceptance test (from the master doc)
- Mean reprojection error reported in pixels (aim under 0.5 px).
- Every square center within 5 px.
- Every crop lands on its square across 20 test frames.
- Saved for the report: `calibration.py`, `configs/camera.yaml`, a warped-board figure with the
  grid overlay, and the error numbers.

## Simulation first (no physical board yet)
Professor Rawat approved Gazebo (Nov 7), so M3 can be done in simulation:
- [ ] Add a ChArUco board model to the Gazebo world and capture views from the board camera.
- [ ] Calibrate (`cv2.calibrateCamera` / ChArUco detection) and compare against the camera's
      true intrinsics: `fx = (width/2) / tan(hfov/2)` from `gambit_bringup/models/board_camera`.
      The gap between estimated and true intrinsics is a good report result.
- [ ] Shortcut while M3 is in progress: in sim the board corners in the image can be computed
      exactly from the camera pose, so M4 capture can start before homography works.

## To build
- [ ] `calibration.py`: ChArUco board definition, corner detection, `calibrateCamera` wrapper,
      per-view reprojection error, save/load intrinsics YAML (`calibration/camera_intrinsics.yaml`).
- [ ] `homography.py`: detect the 4 ArUco corner markers (ids and positions from
      `gambit_bringup/config/board.yaml`: marker centers sit border/2 outside the playing-area
      corners), image -> top-down homography, 8x8 grid model, grid overlay, square-center
      pixel error. Reuse `dataset.warp_board` / `crop_squares` for the warp and crops.
- [ ] `scripts/make_markers.py`: print the ChArUco board and the 4 ArUco markers
      (PNGs for the real board already exist in `gambit_bringup/models/aruco_markers/`).
- [ ] `tests/test_homography.py`: synthetic board with known homography -> recovered grid.

## Real board (when it arrives)
- [ ] Rigid overhead camera mount, locked focus, diffuse light.
- [ ] Real ChArUco calibration; small real-photo test set to measure the sim-to-real gap.
