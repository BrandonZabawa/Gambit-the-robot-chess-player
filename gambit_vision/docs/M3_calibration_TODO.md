# M3 TODO: camera and board calibration

Numbering follows the master deliverables doc (see `docs/ROADMAP.md`).
Design skeleton: `notebooks/calibration.ipynb`, `homography.ipynb`, `markers.ipynb`.
Run notebooks: `run_calibrate.ipynb`, `run_grid_overlay.ipynb`; sim version:
`gambit_sim/notebooks/run_sim_calibration.ipynb`.

## Acceptance test (master doc)
- Mean reprojection error in pixels (aim under 0.5 px).
- Every square center within 5 px; every crop lands on its square across 20 test frames.
- Saved for the report: calibration code, `configs/camera.yaml`, warped-board figure with grid
  overlay, error numbers.

## Steps
- [ ] `markers.ipynb`: ChArUco board + 4 ArUco corner markers.
- [ ] `calibration.ipynb`: detect ChArUco corners, calibrate, per-view reprojection error,
      save/load intrinsics.
- [ ] `homography.ipynb`: detect the corner markers, image -> top-down homography, 8x8 grid,
      overlay, square-center pixel error.
- [ ] Sim: ChArUco board in Gazebo, compare estimated vs true intrinsics
      (`fx = (w/2) / tan(hfov/2)`).
- [ ] Real board later: rigid mount, locked focus, real calibration, small real-photo test set.
