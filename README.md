# Gambit: work in progress

Gambit is a robot arm that plays chess against you, watches how you play, and physically points out the mistake you keep repeating.

The original design was a multi-year product with custom hardware, several games, voice coaching and a learned teaching policy. The current scope is one complete loop (see, think, act, teach, learn) that can be finished and measured. The rest stays listed as future work.

> **Note to self (for future stable releases).** This README is the running record of what is done, what is being built and what was deliberately postponed. Statuses below are set from evidence in the repository only (code, tests, measured results); anything not measured yet is TBD. Update a tier's status only when its code is merged and its measure has a number.
>
> **Branches.** `main` holds my own code: the vision package is a skeleton (signatures, docstrings, data contracts and tests, with the bodies left to write; the tests are the acceptance checks). `claude/class-reference-solution` holds a finished, commented reference of the vision pieces plus the CAP 5415 report and results, used to check work afterwards. `claude/gambit-full-design-notebooks` is a notebook practice branch (do not merge).
>
> **Other docs:** the older deliverable plan and timeline are in [docs/ROADMAP.md](docs/ROADMAP.md) (not yet reconciled with this scope, see [Conflicts](#conflicts-between-this-plan-and-the-repository)). Gazebo setup: [docs/gazebo.md](docs/gazebo.md).

<!-- TODO: add demo video or GIF here -->

---

## Current scope

**First slice:** See, plus one simulated pick and place of a single move.
Status: In progress. See works end to end in simulation on the reference branch; the pick and place has not started.

Status key: **Done** = code merged and measured. **In progress** = some parts exist (evidence given). **Planned** = no code yet.

### Tier 1: See (camera frame to board state)
Status: **In progress**

Evidence: implemented, tested and measured on simulated images on branch `claude/class-reference-solution` (`gambit_vision/`, results in `gambit_vision/docs/reference_results/`). On `main` the same modules are skeletons with tests, to be rewritten. No real-camera results yet.

| Item | Status | Evidence / note |
|---|---|---|
| Camera calibration and board homography (image pixels to board squares) | In progress | ChArUco calibration and ArUco homography done in simulation (reprojection 0.128 px, square centers within 0.76 px). Real camera: TBD |
| Board corner detection | In progress | Corners come from four ArUco markers outside the board corners (fiducials, not learned detection). Simulation only |
| Piece detection with You Only Look Once (YOLO): piece type and color | Planned | Not started (`configs/yolo_data.yaml` is empty). The current code classifies 64 square crops with a ResNet-18 instead; see Conflicts |
| Square occupancy and Forsyth-Edwards Notation board state | In progress | 13-class square classifier + legality check and repair produce a FEN. Simulation only |
| Move inference from two consecutive frames | In progress | Implemented as previous known board + one stable frame, scored over all legal moves; see Conflicts. Simulation only |
| Handling occlusion by the player's hand | In progress | Stable-frame detector waits for the hand to leave and has a hand-present heuristic. Tested on a simulated hand only |
| Measure: detection accuracy, move-inference accuracy | In progress | Measured in simulation (see Results). Real board: TBD |

Known issue found during evaluation: the square crops extend toward the camera (`gambit_vision/configs/camera.yaml`, `crop.extend_up`), but with the camera behind black the pieces lean the other way in the warped image, so the tops of knights, bishops and queens fall outside the crop. Fix before the next training run.

### Tier 2: Think (what to play)
Status: **Planned**
- Legal move generation and validation (python-chess is already used inside `gambit_vision` for legality checks and move inference; no engine-side code yet)
- Universal Chess Interface engine protocol
- Maia human-like move model, one level
- Elo rating as a description of player strength

Evidence: `gambit_game/src/gambit_game/engine.py` and the rest of `gambit_game/` are empty files.

### Tier 3: Act (the arm plays the move, in simulation)
Status: **In progress**

| Item | Status | Evidence / note |
|---|---|---|
| SO-ARM101 Unified Robot Description Format model | Done | `gambit_description/urdf/so101.urdf.xacro` with ros2_control; spawns in Gazebo (`docs/gazebo.md`, tested headless 2026-11-18) |
| Simulated board and pieces | Done | `gambit_bringup/world/chess_world.sdf`, board with ArUco markers, 12 piece models, camera; controllers activate and a joint trajectory reaches its goal (`docs/gazebo.md`) |
| Inverse kinematics and motion planning | Planned | `gambit_arm/src/gambit_arm/kinematics.py` is empty |
| Staged pick and place: approach, grasp, lift, place (MoveIt Task Constructor style) | Planned | `gambit_arm/src/gambit_arm/pick_place.py` is empty |
| Grasp pose computed from a board square | Planned | `gambit_arm/src/gambit_arm/square_map.py` is empty (square-center formula is documented in `docs/gazebo.md`) |
| Captures and collision avoidance with neighboring pieces | Planned | |
| Behavior tree retry on failure | Planned | |
| Measure: placement error in millimeters, pick-and-place success rate | Planned | TBD |

### Tier 4: Teach
Status: **Planned**
- Per-game move logging (`gambit_game/src/gambit_game/logger.py` is empty)
- One rule-based habit detector (such as leaving a piece undefended)
- One arm reaction: point at the square or replay the move
- This is a rule-based demonstration, not a learned teaching policy

### Tier 5: Learn (teacher-student imitation learning)
Status: **Planned**
- Teacher: scripted or planner-based pick and place using exact simulator poses
- Student: behavior cloning, state-based first, image-based later
- Dataset Aggregation (DAgger): run the student, teacher relabels, aggregate, retrain
- Covariate shift: why a student trained only on teacher data drifts
- Measure: student versus teacher success rate and placement error
- The teacher supplies the headline number; the student is a comparison

### Show (updated as tiers finish)
Status: **Planned**
- Demo video
- README with architecture diagram

---

## Results

Simulated numbers come from the reference pipeline (`claude/class-reference-solution`, `gambit_vision/scripts/run_class_pipeline.py`) on images from an OpenCV renderer of the Gazebo camera, tested on a held-out session. They are not real-board results.

| Measure | Result |
|---|---|
| Piece detection accuracy | Simulation: 93.5% per-square accuracy (13-class ResNet-18 square classifier, not YOLO); 3.7% of whole boards exact, 28.0% after legality repair. Real board: TBD |
| Move-inference accuracy | Simulation: 98.9% (94 of 95 moves; castling 2/2, en passant 1/1, promotion 0/1). Real board: TBD |
| Board localization (added) | Simulation: calibration reprojection error 0.128 px; square centers within 0.76 px (19 of 20 frames had all markers). Real camera: TBD |
| Placement error (millimeters) | TBD |
| Pick-and-place success rate | TBD |
| Student versus teacher success rate | TBD |

Full write-up: `gambit_vision/docs/report/report.pdf` on the reference branch.

---

## Original design versus current scope

| Area | Original design | Current scope | Status |
|---|---|---|---|
| Games | Chess, Shogi, Othello, other board games | Chess only | Future |
| Playing strength | 1700 to 1800 Elo, stretch near 2500 | One Maia level, no strength target | Future |
| Arm hardware | Two custom DUM-E style arms, Mark 0 to Mark 5 | SO-ARM101 in simulation | Future |
| Board and compute | Custom chessboard, Jetson Orin | Simulated board, laptop | Future |
| Embedded depth | Real-time operating system, custom firmware, add-on boards | Not included | Future |
| Real hardware | Staged real-arm ports, real board with ChoCo or ArUco markers | Simulation only (short real-arm clip if hardware is ready) | Future |
| Perception | Position logging, segmentation, autoencoders, vision transformers | Piece detection and move inference | Simplified |
| Manipulation learning | Action Chunking Transformer, diffusion policy, leader and follower arms, vision-language-action fine-tuning, foundation model comparison, timed pick and place | Teacher-student with DAgger | Simplified |
| Teaching | Per-player model, reaction vocabulary, learned policy, simulated-player test frameworks | One habit detector, one reaction | Simplified |
| Player sensing | Hesitation, hovering, first piece touched | Not included | Future |
| Player progress | Stat grid of strengths and weaknesses | Not included | Future |
| Timed play | Moves under time limits | Not included | Future |
| Voice and language | Spoken coaching, accessibility voice control, multiple languages, language teaching | Not included | Future |
| Fetch and tidy | Voice fetch and tidy on the same arm | Not included | Future |
| Industrial cell | Programmable logic controller supervisor over Modbus TCP, hardwired emergency stop, door interlocks, protection test bench | Not included | Future |
| Human interface | Virtual reality headset and glove control | Not included | Future |
| Product | Remote play, product readiness, contributor program, public write-up | Not included | Future |
| Documentation | Wiki with rule book, sources, concept contents, backlinks | README with diagram | Future |

**Unchanged:** GNU General Public License, and the goal of making players aware of their habits while respecting their own style.

Items from the previous README that the table does not list, kept here as future work: point clouds from an RGB-D camera for placement checks (was Mark-I Phase 3), demonstration feedback (physically replaying positions), and replacing the SO-ARM101 with a more rigid custom arm if measurements show it cannot meet accuracy targets.

## Why it was scaled down
- The original design stacked perception, manipulation, learning, hardware and product work, so no single part could be finished or measured.
- One closed loop with measured numbers is stronger evidence than many unfinished parts.
- Each future item is its own project that can be added on top of this loop.

---

## Conflicts between this plan and the repository

Flagged while merging the plan; none of these are resolved yet.

1. **YOLO versus square classification.** Tier 1 plans piece detection with YOLO. The implemented and measured code (reference branch, and the skeleton on `main`) crops all 64 squares and classifies each with a ResNet-18 (13 classes), then applies chess-legality repair. `configs/yolo_data.yaml` exists but is empty. Decide whether YOLO replaces the square classifier or is compared against it.
2. **Move inference input.** The plan says "from two consecutive frames". The code compares frames only to decide *when* the board is still again; the move itself is inferred from the previously known board plus one stable frame, by scoring every legal move.
3. **Simulator used for the vision results.** The vision numbers come from an OpenCV renderer (`sim.py` on the reference branch) that copies the Gazebo camera geometry, not from Gazebo itself. The Gazebo world exists and was tested, but is not wired to the vision code yet.
4. **Status depends on the branch.** Tier 1 code is complete only on `claude/class-reference-solution`; on `main` it is stubs by design, until I rewrite it.
5. **Strength targets.** The plan has "one Maia level, no strength target". The milestone list below (kept from the previous README) still says "rating-targeted play at around 1700 Elo" and a 2500 stretch; these now belong to the original design.
6. **Real hardware.** The plan is simulation only; the previous Mark-I scope and milestones describe a physical board and real arm (leader and follower arms are in hand). Real-hardware items are future work.
7. **Roadmap.** `docs/ROADMAP.md` still uses the master-doc numbering (M1-M10, A1-A10, Recruiter core) and its own timeline (MVP by mid-January, hard cap September 2027). It has not been mapped onto Tiers 1-5.
8. **Teaching.** The "Why Gambit" section describes adaptive play aimed at the player's weaknesses ("constructive smurfing"); the current Tier 4 is one rule-based habit detector and one reaction. Adaptive play is original-design scope.
9. **Crop geometry bug.** Not a plan conflict, but it affects the Tier 1 numbers: `camera.yaml` crops extend toward the camera, the wrong way for a camera behind black (see Tier 1).

---

## Why Gambit (original vision)

Most chess platforms adjust a player's rating from game results alone. A player who has been away from the game keeps their chess intuition, but their habits get sloppier and their pattern recognition gets weaker. Losing games because of that rust says little about their real understanding.

Gambit takes a different approach: it estimates a player's current level from their **habits** (recurring mistakes, missed tactics, risky or passive tendencies) and chooses moves that target those specific weaknesses. The name nods to the chess gambit, an opening that trades something early for a long-term advantage, and is also a fan tribute to Gambit, the Marvel Comics character.

### Constructive smurfing

"Smurfing" normally means a strong player hiding behind a low rating to beat weaker opponents. Gambit uses the idea in reverse, for the player's benefit. It deliberately plays below its full strength, aims its moves at the player's weak points, and only reveals more of its real ability as the player improves.

Design goals:

- Keep games close, so players stay engaged instead of discouraged.
- Punish habits, not playstyles. Safe, aggressive, and passionate styles are all valid. Repeated mistakes are what lose games.
- Build confidence in decision making, pattern recognition, and handling pressure.

Open design question: should Gambit tell players it is adjusting its strength, and when? Decide before any user testing.

### How Gambit addresses these problems

This table describes the planned approach. Nothing here is validated yet.

| Problem | How Gambit addresses it | Status |
|---|---|---|
| Ratings reflect results, not habits | Analyze each of the player's moves with an engine (move quality, missed tactics, recurring patterns) to estimate habits and current level | Planned (beyond current scope) |
| Returning players are punished for rust | Match strength to the player's current habits instead of an old rating, and keep games close | Planned (beyond current scope) |
| The player model can be wrong | Track confidence, fall back to solid strength-limited play when unsure, and test against players who differ from their history | Planned (beyond current scope) |
| A budget arm is imprecise | Measure repeatability first, then use camera correction, grasp verification, and automatic retry. Compare scripted motion with a learned policy | Planned (Tiers 3 and 5) |
| The engine's board and the physical board can disagree | The camera is the source of truth. Infer the human's move from the changed squares and the legal moves, and ask the human when unsure | In progress (Tier 1, simulation) |
| Learning by doing beats lecturing | Gambit plays and physically demonstrates corrections instead of explaining theory | Planned (Tier 4, one reaction) |
| Hidden strength changes may feel patronizing | Decide whether and when to disclose before user testing | Open question |

---

## Original-design milestones (targets for future stable releases)

Kept from the previous plan as targets beyond the current scope. Targets marked *(proposed)* are placeholders to confirm or change after measurements exist.

### Hardware and execution

- [ ] Arm assembled, servo identifiers assigned, calibrated, and teleoperating
- [ ] Baseline repeatability measured (command the same pose 100 times, record the spread in millimeters)
- [ ] Board position registered with fixed markers at the board corners
- [ ] Rigid mounting of arm and board on one plate
- [ ] Gripper fingers shaped to the chess pieces, with grasp verification
- [ ] Pick-and-place success on the first attempt: **55 to 60 percent** (initial target)
- [ ] Pick-and-place success after automatic verify-and-retry: 95 percent *(proposed)*
- [ ] Per-move success of 99 percent or better *(stretch)*
- [ ] Complete a full game with no human intervention *(proposed: 10 consecutive games)*

### Perception and rules

- [ ] Identify the board state from the camera (simulation only so far, see Tier 1)
- [ ] Verify physical placement: piece centered on its square within tolerance
- [ ] Verify rule legality: the move is legal chess (checked separately from placement)
- [ ] Detect mismatches between the physical board and the engine's expected board, and recover

### Teaching

- [ ] Estimate player habits from game history
- [ ] Fallback behavior: when the player model is uncertain, or the player departs sharply from their history, play solid strength-limited moves instead of exploiting a habit
- [ ] Out-of-distribution testing: measure how the player model behaves against stand-in players whose style differs from their history, and against players much stronger or weaker than estimated
- [ ] Rating-targeted play at around 1700 Elo *(original design; current scope has no strength target)*
- [ ] Balanced outcomes: define the metric (for example, the share of games drawn or decided narrowly) and a target over a fixed number of games. Initial aspiration: 95 to 99 percent for typical play at the estimated rating (an aspiration, not a guarantee)
- [ ] Stretch: adapt to players near Grandmaster level (2500 Elo and above)

---

## Hardware

| Component | Status |
|---|---|
| SO-ARM101 leader and follower arms | In hand (current scope uses the arm in simulation) |
| Waveshare Bus Servo Adapter (A) | In hand, one per arm |
| Camera (overhead, rigidly mounted) | TBD; an RGB-D model (e.g. RealSense D405) keeps the point-cloud option open |
| Lighting (diffuse, constant) | TBD |
| Chessboard and pieces (weighted, uniform) | TBD |
| Laptop or Jetson Orin for training and inference | Laptop for current scope; Jetson Orin is future |
| STM32 board for the real-time layer | Future |

Notes:

- The adapter's jumper selects the control mode: position A for UART, position B for USB.
- Servo power must match the servo voltage. Check your kit's servo rating before choosing a supply.

---

## Software

| Layer | Plan |
|---|---|
| Language | Python first for everything; one C++ component (the `ros2_control` hardware interface) when real-time ROS control of the real arm needs it |
| Arm control and teleoperation | LeRobot for bring-up, then ROS 2 nodes driving the servos through `ros2_control` |
| Simulation | Gazebo + ROS 2 (world, board, pieces, camera, arm controllers; see `docs/gazebo.md`) |
| Debugging and visualization | rosbag2 recordings viewed in Foxglove (images, 3D/TF, plots), shared with the Storm team's tooling |
| Vision | OpenCV (ChArUco calibration, ArUco, homography) and PyTorch (ResNet-18, 13 square classes), python-chess legality checks (`gambit_vision/`). Tier 1 also plans YOLO (see Conflicts) |
| Chess engine | Stockfish (analysis, centipawn loss) and Maia (human-like play) over UCI via python-chess. Check both licenses |
| Training | Google Colab GPU now; teacher-student imitation learning with DAgger (Tier 5); ACT and Jetson Orin inference are future |
| Real-time / firmware | Low-level C firmware depth goes to Project Storm, not Gambit |

Development order: simulation first, then the real arm one step behind. Python until it works, C++ only where timing needs it.

---

## Known limitations and risks

- The SO-ARM101 is a low-cost arm. Expect backlash, limited repeatability, and calibration drift.
- Chess pieces are small and close together, so a small placement error can knock a neighbor.
- The engine's board state can diverge from the physical board if a piece lands badly or falls. The camera must be the source of truth after every move.
- Special moves need their own sequences: captures, castling, en passant, and promotion.
- Vision results so far are on simulated images with simple cylinder pieces; real pieces and lighting will lower them.
- Square crops currently extend the wrong way for a camera behind black (see Tier 1).

---

## What Gambit does and does not claim

- Gambit does not claim to beat every player or to avoid losing. It is designed to keep games close, so wins and losses both happen by design.
- The chess engine searches any legal position, so unusual or off-book moves do not break it. What can fail is the **player model**, which estimates a player's habits and level from past games. It can be wrong when a player behaves unlike their history: new openings, deliberate off-book play, a player much stronger or weaker than estimated, or a player hiding their strength.
- Planned: when the player model is uncertain, Gambit plays solid, strength-limited moves at its last estimated level and does not try to exploit a habit.
- The balanced-outcomes figure in the milestones is an aspiration for typical play, not a guarantee against every opponent.

---

## Documentation

Current scope: this README (architecture diagram planned under Show). The Wiki (design decision pages, code walkthroughs, measurements and test logs, glossary) is future work.

<!-- TODO: add the Wiki link once it exists -->

| Version | Scope | Status |
|---|---|---|
| Current loop | Tiers 1-5 above, in simulation | In progress (Tier 1, Tier 3) |
| Later versions | Items from "Original design versus current scope" | Future |
| Final version | Custom-built robot for chess, Shogi, and other complex board games | Future |

---

## Project log

| Date | Update |
|---|---|
| 2026-10 | Project started. Arm identified, hardware and licensing researched. |
| 2026-10-13 | README expanded with the problem and approach table, claims and limits, and the documentation plan. |
| 2026-10-21 | CAP5415 project description submitted (Gambit Vision: calibration, board state recognition, move detection). |
| 2026-11-07 | Gazebo approved for the class project. |
| 2026-11-13 | Master deliverables doc becomes the single source of truth (M1-M10, A1-A10, Recruiter core). |
| 2026-11-18 | Gazebo world, board, pieces, camera and arm controllers tested headless (`docs/gazebo.md`). |
| 2026-11-26 | Vision package set up; M4 classifiers, board assembly and evaluation, and M5 move detection implemented with tests (PRs #1, #2). |
| 2026-12-01 | Roadmap updated: class report only, MVP by mid-January, Recruiter core by ~July 2027, hard cap Sep 2027 (`docs/ROADMAP.md`). Repo cleaned up. |
| 2026-12-02 | AI-written vision implementations removed from `main` (tests and contracts kept); class reference solution moved to `claude/class-reference-solution`. Two weeks of fundamentals and architecture breakdown before rebuilding. |
| 2026-12-03 | Reference vision code fully commented; CAP 5415 report written (reference branch). README rewritten around the scaled-down scope (Tiers 1-5) with evidence-based statuses and flagged conflicts. |

---

## Open questions

- YOLO detection or square classification for Tier 1, or both compared?
- What placement tolerance does a chess square actually require, and does the SO-ARM101 meet it?
- Which board size fits the arm's reach?
- How will player habits be measured, and from how many games?
- Should the robot disclose that it is adjusting its strength?
- What should Gambit do when the player's play departs sharply from their history?
- Should Gambit ever play at full strength to avoid losing, or are losses an accepted part of teaching?
- What are the minimum and maximum strengths Gambit will play at?

---

## Tools and requirements
- chess set
- printed ChArUco board & ArUco markers
- Gazebo
- ROS2 Lyrical
- VSCode
- pytest & Hypothesis
- Jupyter Notebook
- Vision
    - OpenCV
    - NumPy
    - SciPy
- python-chess
- Deep Learning
    - PyTorch
    - torchvision
- Metrics and plots
    - scikit-learn metrics
    - pandas
    - matplotlib
- TensorBoard
- Typer, YAML config files
- Pyserial (Servo bus)
- ROS2
    - rclpy & cv_bridge
    - rclcpp
    - tf2
    - ros2_control
    - MoveIt 2
- ONNX
- CMake plus Ninja, C++20, colcon + ament_cmake
- FetchContent
- Eigen
- OpenCV C++
- ONNX Runtime C++
- GoogleTest
- spdlog off ROS
- POSIX serial (termios) -> Servo Bus
- pybind11

---

## Repository layout

| Folder | What it is | Status |
|---|---|---|
| `gambit_vision/` | Python package: calibration, capture, baseline, ResNet-18, board assembly, evaluation, chesscog comparison, move detection | Skeleton + tests on `main`; implemented, commented and measured on `claude/class-reference-solution` |
| `gambit_bringup/` | Gazebo world, models (board, pieces, camera, ArUco markers), configs (`board.yaml` is the source of truth for geometry) | World tested; some configs still empty |
| `gambit_description/` | SO-ARM101 URDF and meshes | Done |
| `gambit_arm/`, `gambit_game/`, `gambit_sim/` | Arm control, game loop, simulation tools | Placeholders (empty files) |
| `docs/` | `ROADMAP.md` (older plan), `gazebo.md` (sim setup) | |

Run the vision tests:

```bash
pip install -e "gambit_vision[train,dev]"
python -m pytest -q gambit_vision/tests
```

On `main` most vision tests fail until the skeleton is filled in (CI marks the test step `continue-on-error`). On the reference branch they pass, and `python scripts/run_class_pipeline.py --quick` (from `gambit_vision/`) runs the whole simulated pipeline in a few minutes.

## License

GNU General Public License v3.0 (see `LICENSE`). Before releasing, confirm every dependency is compatible: Stockfish and lc0 are GPLv3; check Maia's weights, LeRobot, the SO-ARM100 meshes (Apache 2.0, see `gambit_description/meshes/LICENSE-SO-ARM100`) and any vendor servo code.

---

## Acknowledgments

- SO-ARM101 open hardware design and LeRobot
- Waveshare Bus Servo Adapter documentation

Gambit is a character owned by Marvel. This project is an independent fan tribute and is not affiliated with or endorsed by Marvel.
