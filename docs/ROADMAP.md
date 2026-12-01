# Gambit roadmap and game plan

Last updated: 2026-12-01.

The **master deliverables doc** ("Gambit: Master Deliverables and Timeline", the single source of
truth since Nov 13, 2026) decides scope and IDs. This file is the repo copy of the current plan:
what is done, what comes next, and the dates. When a decision changes, update the master doc and
this file together.

---

## 1. Deliverable IDs (master doc numbering)

| ID | Deliverable | Status in this repo |
|---|---|---|
| M1 | Repository, README, docs, demo video | In progress (this cleanup) |
| M2 | Arm bring-up and calibration (sim first, then real arm) | Gazebo world, URDF and controllers work (`docs/gazebo.md`); real arm not started |
| **M3** | **Camera and board calibration** (class) | **Not started** (`gambit_vision/docs/M3_calibration_TODO.md`) |
| **M4** | **Board state recognition** (class) | **Skeleton + tests on `main`; reference on `claude/class-reference-solution`** (`gambit_vision/docs/M4_board_state_TODO.md`) |
| **M5** | **Move detection** (class) | **Skeleton + tests on `main`; reference on `claude/class-reference-solution`** (`gambit_vision/docs/M5_move_detection_TODO.md`) |
| M6 | Engine integration: Stockfish + Maia over UCI | Not started |
| M7 | Piece pick-and-place | Not started |
| M8 | Game loop and recovery (teleport in sim, then real arm) | Not started |
| M9 | Safety basics (limits, heartbeat, e-stop) | Not started |
| M10 | Per-move data capture + per-stage timing log | Not started |
| Hand-eye | Camera-to-arm calibration | Not started |
| A1 + A4 + A10 | Player model, teaching policy, teaching evaluation | Stretch (minimal version) |
| A6 | Learned manipulation (ACT, later Diffusion Policy) | Stretch |
| A9 | ROS 2 architecture | First version comes with M7/M8 if they are built as ROS nodes |
| A7, A5, MoveIt 2, Kalman board tracking, SmolVLA, S6 (Orin int8) | Later Recruiter core | After the MVP |
| Point clouds (RGB-D) | Depth for placement checks, hand detection, recovery, MoveIt 2 obstacles | Phase 3 addition (not one of the 19) |

Only items whose output is a keyword in target postings and that yield one measured number go into
the Recruiter core (master doc rule).

---

## 1b. Recruiter core checklist (what is left)

The 19 job-facing deliverables from the master doc, in build order. An item is done when it
passes its acceptance test and its number is recorded in the README.

| # | ID | Deliverable | Number to capture | Status |
|---|---|---|---|---|
| **Phase 1: class** | | | | |
| 1 | M3 | Camera and board calibration | Reprojection error (px) | [ ] To write (reference on branch) |
| 2 | M4 + legality filter | Board state recognition | Per-square and full-board accuracy vs chesscog | [ ] Skeleton + tests; to write |
| 3 | M5 | Move detection | Move accuracy on 100 moves | [ ] Skeleton + tests; to write |
| **Phase 2: winter break / spring** | | | | |
| 4 | M1 | Repository, README, demo video | Demo video link | [ ] Docs done; demo video left |
| 5 | M2 | Arm bring-up in simulation (then real arm) | Joint tracking error | [ ] Gazebo arm works; measurement + real arm left |
| 6 | Hand-eye | Camera-to-robot calibration | Placement error (mm) | [ ] Not started |
| 7 | M7 | Piece pick-and-place | Grasp success rate | [ ] Not started |
| 8 | M6 + M8 | Engine integration (Stockfish + Maia) and game loop with recovery | Interventions per game | [ ] Not started |
| 9 | M9 | Safety basics | Faults caught in tests | [ ] Not started |
| 10 | M10 + timing log | Per-move data capture and per-stage timing | Milliseconds per stage | [ ] Not started |
| 11 | A9 | ROS 2 architecture | Node graph figure | [ ] Comes with M7/M8 as ROS nodes |
| **Phase 3: spring / summer 2027** | | | | |
| 12 | A6 | Learned manipulation (ACT, then Diffusion Policy) | Success vs number of demonstrations | [ ] Stretch |
| 13 | A7 + dataset | One-command benchmark + public LeRobot dataset | Benchmark table | [ ] Not started |
| 14 | New | SmolVLA fine-tune | Success vs ACT | [ ] Not started |
| 15 | A5 | Perception robustness (domain randomization) | Real-board accuracy gain | [ ] Not started |
| 16 | New | MoveIt 2 planning | Collision-free plan rate | [ ] Not started |
| 17 | New | Kalman-filtered board pose and belief grid | Accuracy with a hand blocking the view | [ ] Not started |
| 18 | A1 + A4 + A10 | Teaching layer v1 | Habit recurrence drop | [ ] Stretch (minimal version first) |
| **Phase 4: edge** | | | | |
| 19 | S6 + int8 | Jetson Orin deployment with quantization | Milliseconds per frame, accuracy drop | [ ] Not started |

**Addition (not one of the 19): point clouds from an RGB-D camera.** Builds on M7, the belief grid and
MoveIt 2. Number to capture: placement error and board accuracy with a hand in view, with vs without
depth. Rough effort: 30-50 hours, alongside items 16-17.

Rough remaining effort after the Mark-I MVP (items 1-11): items 12-19 take about 160-315 hours.
Section 3 gives the order to do them in if time runs short (13, 16, then 19 or 14).

## 1c. Reminders: Dec 1-4 work split

**First half, no Gazebo (Dec 1-2)**
- [ ] `gambit_vision/src/gambit_vision/capture.py` (M4): PGN -> labels -> crops -> `manifest.csv` (frame grab added in the Gazebo half)
- [ ] `gambit_vision/src/gambit_vision/calibration.py`, `homography.py`, `tests/test_homography.py` (M3)
- [ ] `gambit_game/src/gambit_game/`: `engine.py` (Stockfish + Maia), `physical_moves.py`, `game_manager.py`, `recovery.py`, `logger.py`, `game_loop.py`, new `habits.py`; tests; `pyproject.toml`; `gambit_bringup/config/game.yaml`
- [ ] `gambit_arm/src/gambit_arm/`: `square_map.py`, `kinematics.py`, `safety.py`, `pick_place.py` (planning); tests; `pyproject.toml`; `gambit_bringup/config/safety.yaml`

**Second half, Gazebo (Dec 2-3, Dec 4 buffer)**
- [ ] `gambit_sim/src/gambit_sim/teleport.py`, `data_generator.py`; Gazebo frame grab in `capture.py`
- [ ] `gambit_bringup/launch/gambit.launch.py`, `configs/data_generator.yaml`
- [ ] Generate sim sessions, evaluate (M4), run M5 on replayed games, M3 sim calibration
- [ ] Optional: teleport game loop, pick-and-place in Gazebo
- [ ] Report

**Both halves: GPU pipeline notebook (write it yourself)**
- [ ] `gambit_vision/notebooks/run_pipeline_gpu.ipynb`, run in Google Colab with a GPU runtime so
      training takes minutes, not hours. Suggested cells:
  1. Runtime check: `torch.cuda.is_available()`, GPU name.
  2. Clone the repo (your working branch) and `pip install -e "gambit_vision[train,dev]"`.
  3. Mount Google Drive; point `data/`, `models/`, `results/` at Drive so data and checkpoints survive the session.
  4. Run the tests (`python -m pytest -q gambit_vision/tests`) as a sanity check.
  5. Load the crops from the Gazebo half (zip on Drive); check sessions with `gambit-vision list-sessions`.
  6. Train the baseline, then the CNN (`gambit-vision train-cnn --run-name sim_only`); optional pretraining run.
  7. Evaluate (`gambit-vision evaluate <checkpoint>`, `evaluate_baseline`); show the metrics and confusion matrix.
  8. M5: run `evaluate_on_game` on replayed games with the trained model.
  9. Copy `results/` to Drive for the report.

## 2. Class track: CAP5415 (M3, M4, M5)

- **Deliverable:** a written report only. The presentation was dropped (Nov 20).
- **Simulation is allowed** (approved Nov 7) as long as the work uses computer vision concepts.
  There is no physical board yet, so the class work runs in Gazebo.
- **What makes the sim pipeline run:** a sim data generator (M4 capture: teleport pieces per ply,
  grab a frame, compute corners from the camera pose, crop, write the manifest) and the
  frame -> (64, 13) probabilities connector for M5. M3 calibration is graded separately; in sim it
  is a ChArUco board in Gazebo compared against the true intrinsics.
- **Schedule:** Dec 1-3 project work (7-8 h/day, plus 2 h/day exam prep), Dec 4 buffer for fixes
  and the report, then exam focus until the Dec 8 final.
- **Report sections:** problem; dataset (sessions, positions, crops, split by session); method
  (calibration, classifier, board assembly, move detection); results (per-square and full-board
  accuracy, confusion matrix, move accuracy); chesscog comparison or why it is future work;
  contribution; limitations and future work.
- **Contribution note:** the proposal lists the classifier, training, assembly and evaluation code
  as written by the student. Parts of M4/M5 were generated with AI assistance; disclose this in
  the report if the course policy requires it.

---

## 3. Mark-I MVP and the full timeline

**Mark-I MVP:** the real SO-ARM101 plays complete games on a real board. The camera reads the
position, Stockfish/Maia play at a fixed strength, the arm picks and places, the camera verifies,
and the loop recovers from misplacements (M2-M10 plus hand-eye).

| Period | Gambit time | Goal |
|---|---|---|
| Dec 1-4 | 7-8 h/day | Class track (section 2) |
| Dec 4-8 | Mostly exam prep | Final on Dec 8 |
| Winter break (3 weeks) | ~30 h/week (~90 h) | Arm bring-up, hand-eye, pick-and-place, real vision; **MVP close or done by mid-January** |
| Spring 2027 | One dedicated 8-10 h day/week + spare blocks | Finish MVP; ROS 2 real-time servo nodes; safety, logging, demo video; minimal teaching with Maia |
| **Checkpoint: early March 2027** | | MVP done -> 5-6 month target on track. Not done -> plan for the 9-month cap and trim later items |
| Summer 2027 | ~30 h/week | ACT, A7 + public dataset, MoveIt 2, Orin int8 or SmolVLA, Kalman tracking |
| **Target** | | Full Recruiter core around **July 2027** |
| **Hard cap** | | **~Sep 9, 2027** (9 months from Dec 9, 2026) |

### Scenarios (3 months from Dec 9)
| | Worst | Middle | Best |
|---|---|---|---|
| Gambit h/week | 4-6 | 8-12 | 20-25 |
| Done by early March | Arm bring-up, hand-eye, pick-and-place, real vision | Mark-I MVP | MVP + ROS 2 control + both stretches (+ maybe A7) |

### Cut rules
1. Class deliverables and the report beat everything else until Dec 4.
2. MVP before any stretch item.
3. If a week runs short, keep the one dedicated Gambit day; it alone is the middle-case pace.
4. If a step won't fit in a short block, split it before starting.
5. End every dedicated day with a one-line note of the next step.

### Stretch picks
- **Minimal teaching (A1 + A4 + A10):** habit detection with Stockfish analysis, one habit, one
  targeting rule, a fallback to plain strength-limited play; Maia predicts what the player is
  likely to fall for.
- **ACT (A6):** leader-arm demonstrations with LeRobot, ACT vs scripted IK
  (success vs number of demonstrations).

### Later Recruiter core, in order of value
1. A7 one-command benchmark + public LeRobot dataset on Hugging Face
2. MoveIt 2 collision-aware planning
3. Jetson Orin int8 deployment (edge roles) or SmolVLA fine-tune (robot learning roles)
4. A5 domain randomization, Kalman-filtered board pose, Diffusion Policy
5. Point clouds (RGB-D), together with the belief grid and MoveIt 2

---

## 4. Technical decisions

- **Python first.** Vision, chess, kinematics, ROS 2 nodes (`rclpy`), robot learning and edge
  inference all work in Python. Finishing Gambit does not require C++.
- **C++ only where it pays:** the `ros2_control` hardware interface for the SO-ARM101 (it must be a
  C++ plugin), which is also the resume C++ piece and transfers to Storm. Until then, a Python arm
  node can drive the servos directly at chess speeds (~50 Hz).
- **C firmware depth goes to Project Storm**, not Gambit. Share protocol definitions as plain C
  headers if both sides ever need them.
- **Real-time servo control through ROS 2:** controllers via `ros2_control`, joint limits,
  velocity clamps, heartbeat timeout and an e-stop topic in the loop (M9).
- **Engines:** Stockfish is the ground truth (evaluation, centipawn loss, blunder labels); Maia
  (on lc0, or a newer Maia release) plays human-like moves at a target rating and predicts the
  player's moves. Open question: target ~1700 (M6 / S2-lite) or 1900+ (Recruiter core).
- **Debugging and visualization: rosbag2 + Foxglove** (Storm uses Foxglove too). Record camera,
  joint states, board FEN and game events with rosbag2 during every session; inspect them live or
  replay them in Foxglove (images, 3D/TF view of the arm and board, plots of joint tracking and
  timing). Bags double as datasets for offline vision tests, and Foxglove layouts make demo footage.
  Start in Phase 2 with the first ROS 2 nodes.
- **Point clouds are a Phase 3 addition, not part of the MVP.** RGB alone covers board recognition
  and move detection, and the SO-ARM101 has no depth sensor, so this needs an RGB-D camera (a
  close-range model such as an Intel RealSense D405 suits a board about 40 cm away). Uses in Gambit:
  measuring each piece's real center and height for placement and grasp checks (M7, placement error
  budget), detecting a hand as anything above the board plane (M5, belief grid), spotting knocked-over
  or off-square pieces (M8 recovery), and giving MoveIt 2 obstacles (octomap). Tools: Open3D or PCL,
  RANSAC plane fitting, depth-to-color registration. A wrist-mounted depth camera fits the full
  design's active-perception item.
- **Known geometry issue:** with the current `gambit_bringup/config/board.yaml` (board center
  0.215 m, hover 0.07 m), squares c1-f1 are out of reach within the wrist limit. Lower the hover
  height for rank 1 or move the board slightly farther from the arm before M7.

## 5. Before winter break

Order and prepare the hardware so the 90 hours go into building: overhead camera (consider an
RGB-D model to keep the point-cloud option open) and rigid
mount, diffuse light, board and weighted pieces, printed ChArUco board and the four ArUco markers
(`gambit_bringup/models/aruco_markers/`), and confirm Stockfish and Maia install.

## 6. Storm and time split

Storm (the robotics team's autonomous rover, later with an arm) shares most skills with Gambit:
servo buses, kinematics, ROS 2, `ros2_control`, safety, real-time loops, hand-eye calibration and
C++. Gambit keeps at least one dedicated day per week; the rest of the week goes to classes,
Storm, interview prep and learning. Priorities shift with Storm's competition schedule and exams.

## 7. Branches

This copy lives on the notebook practice branch; the authoritative copy is on `main`.

| Branch | What it is |
|---|---|
| `main` | Your code. Vision is a skeleton: signatures, docstrings, contracts and 82 tests as acceptance checks; Gazebo world, docs |
| `claude/class-reference-solution` | Finished reference for the class pieces (M3, M4, M5) on simulated sessions, with results. Check your work against it after trying; not for submission. Do not merge into `main` |
| `claude/optimistic-davinci-nl1jed` | Working branch that merges into `main` |
| `claude/gambit-full-design-notebooks` | Practice branch: the whole design as notebook skeletons (signatures, design notes, test plans; no implementations). Fully implemented reference versions are in its history at commit `d2c4463`. Do not merge into `main` |
