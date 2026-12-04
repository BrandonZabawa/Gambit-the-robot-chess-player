# Gambit: The Robot Chess Teacher

> **Status:** Mark-I in active development. Vision board-state recognition (M4) and move detection (M5) are implemented and tested on synthetic data; calibration (M3), capture, the engine, the game loop and the real arm are next. Not yet a finished chess player.
>
> **Plan:** deliverable IDs, status, timeline and decisions live in [docs/ROADMAP.md](docs/ROADMAP.md). Gazebo setup: [docs/gazebo.md](docs/gazebo.md).
>
> **CAP 5415 report:** [docs/report/UCFID-ZabawaBrandon-Project.pdf](docs/report/UCFID-ZabawaBrandon-Project.pdf) (vision: calibration, board state recognition, move detection). Results: [docs/vision/reference_results/](docs/vision/reference_results/SUMMARY.md). All docs: [docs/README.md](docs/README.md).

Gambit is an SO-ARM101 robot arm that plays physical chess against a human and adapts to that player's habits in order to teach them. The long-term goal is a platform that teaches complex board games by playing them, not by lecturing about them.

<!-- TODO: add demo video or GIF here -->

---

## Why Gambit

Most chess platforms adjust a player's rating from game results alone. A player who has been away from the game keeps their chess intuition, but their habits get sloppier and their pattern recognition gets weaker. Losing games because of that rust says little about their real understanding.

Gambit takes a different approach: it estimates a player's current level from their **habits** (recurring mistakes, missed tactics, risky or passive tendencies) and chooses moves that target those specific weaknesses. The name nods to the chess gambit, an opening that trades something early for a long-term advantage, and is also a fan tribute to Gambit, the Marvel Comics character.

### Constructive smurfing

"Smurfing" normally means a strong player hiding behind a low rating to beat weaker opponents. Gambit uses the idea in reverse, for the player's benefit. It deliberately plays below its full strength, aims its moves at the player's weak points, and only reveals more of its real ability as the player improves.

Design goals:

- Keep games close, so players stay engaged instead of discouraged.
- Punish habits, not playstyles. Safe, aggressive, and passionate styles are all valid. Repeated mistakes are what lose games.
- Build confidence in decision making, pattern recognition, and handling pressure.

Open design question: should Gambit tell players it is adjusting its strength, and when? Decide before any user testing.

---

## How Gambit addresses these problems

This table describes the planned approach. Nothing here is validated yet, and each row will get its own design decision page in the Wiki.

| Problem | How Gambit addresses it | Status |
|---|---|---|
| Ratings reflect results, not habits | Analyze each of the player's moves with an engine (move quality, missed tactics, recurring patterns) to estimate habits and current level | Planned |
| Returning players are punished for rust | Match strength to the player's current habits instead of an old rating, and keep games close | Planned |
| The player model can be wrong | Track confidence, fall back to solid strength-limited play when unsure, and test against players who differ from their history | Planned |
| A budget arm is imprecise | Measure repeatability first, then use camera correction, grasp verification, and automatic retry. Compare scripted motion with a learned policy | Planned |
| The engine's board and the physical board can disagree | The camera is the source of truth. Infer the human's move from the changed squares and the legal moves, and ask the human when unsure | Planned |
| Learning by doing beats lecturing | Gambit plays and physically demonstrates corrections instead of explaining theory | Later phase |
| Hidden strength changes may feel patronizing | Decide whether and when to disclose before user testing | Open question |

---

## Scope

### Mark-I (current)

- Standard pick-and-place actions on a physical chessboard with an SO-ARM101.
- Camera-based board and piece recognition.
- A chess engine that plays at a chosen strength: Stockfish for analysis and ground truth, Maia for human-like play at a target rating.
- Habit detection during play. Adapting to the player (teaching) is the first stretch goal: when the player model is uncertain, fall back to solid, strength-limited play.
- Later in Mark-I (Phase 3): point clouds from an RGB-D camera for placement checks, hand detection, recovery and collision-aware planning.

### Later phases

- **Shogi.** A bigger jump for the arm than for the engine: pieces are flat wedges of one color, so vision must read orientation, and captured pieces return to play, so the arm needs a piece stand and must place pieces onto the board ("drops").
- **Other complex board games.**
- **Demonstration feedback:** physically replaying positions to show players how to correct a habit.
- **Optional voice interaction.** Not committed. The project favors learning by doing over talking.
- **Custom-built robot.** Possible replacement of the SO-ARM101 with a more rigid, more repeatable arm if measurements show the budget arm cannot meet the accuracy targets.

---

## Milestones

Targets marked *(proposed)* are placeholders to confirm or change after measurements exist. The deliverable IDs (M1-M10, A1-A10), their status and dates are tracked in [docs/ROADMAP.md](docs/ROADMAP.md); this list is the outcome view.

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

- [ ] Identify the board state from the camera
- [ ] Verify physical placement: piece centered on its square within tolerance
- [ ] Verify rule legality: the move is legal chess (checked separately from placement)
- [ ] Detect mismatches between the physical board and the engine's expected board, and recover

### Teaching

- [ ] Estimate player habits from game history
- [ ] Fallback behavior: when the player model is uncertain, or the player departs sharply from their history, play solid strength-limited moves instead of exploiting a habit
- [ ] Out-of-distribution testing: measure how the player model behaves against stand-in players whose style differs from their history, and against players much stronger or weaker than estimated
- [ ] Rating-targeted play at around 1700 Elo *(current target)*
- [ ] Balanced outcomes: define the metric (for example, the share of games drawn or decided narrowly) and a target over a fixed number of games. Initial aspiration: 95 to 99 percent for typical play at the estimated rating (an aspiration, not a guarantee)
- [ ] Stretch: adapt to players near Grandmaster level (2500 Elo and above)

---

## Hardware

| Component | Status |
|---|---|
| SO-ARM101 leader and follower arms | In hand |
| Waveshare Bus Servo Adapter (A) | In hand, one per arm |
| Camera (overhead, rigidly mounted) | TBD; an RGB-D model (e.g. RealSense D405) keeps the Phase 3 point-cloud option open |
| Lighting (diffuse, constant) | TBD |
| Chessboard and pieces (weighted, uniform) | TBD |
| Laptop or Jetson Orin for training and inference | TBD |
| STM32 board for the real-time layer | Optional, planned |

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
| Vision | OpenCV (ChArUco calibration, ArUco, homography) and PyTorch (ResNet-18, 13 square classes), python-chess legality checks (`gambit_vision/`) |
| Chess engine | Stockfish (analysis, centipawn loss) and Maia (human-like play) over UCI via python-chess. Check both licenses |
| Training | Google Colab GPU now; imitation learning (ACT) with LeRobot later; Jetson Orin for edge inference |
| Real-time / firmware | Low-level C firmware depth goes to Project Storm, not Gambit |

Development order: simulation first, then the real arm one step behind. Python until it works, C++ only where timing or the resume needs it.

---

## Known limitations and risks

- The SO-ARM101 is a low-cost arm. Expect backlash, limited repeatability, and calibration drift.
- Chess pieces are small and close together, so a small placement error can knock a neighbor.
- The engine's board state can diverge from the physical board if a piece lands badly or falls. The camera must be the source of truth after every move.
- Special moves need their own sequences: captures, castling, en passant, and promotion.

---

## What Gambit does and does not claim

- Gambit does not claim to beat every player or to avoid losing. It is designed to keep games close, so wins and losses both happen by design.
- The chess engine searches any legal position, so unusual or off-book moves do not break it. What can fail is the **player model**, which estimates a player's habits and level from past games. It can be wrong when a player behaves unlike their history: new openings, deliberate off-book play, a player much stronger or weaker than estimated, or a player hiding their strength.
- Planned: when the player model is uncertain, Gambit plays solid, strength-limited moves at its last estimated level and does not try to exploit a habit.
- The balanced-outcomes figure in the milestones is an aspiration for typical play, not a guarantee against every opponent.

---

## Documentation and design decisions

A project Wiki is planned. It will explain why Gambit is built the way it is and how each piece of code works, from Mark-I through to the final version.

<!-- TODO: add the Wiki link once it exists -->

Planned Wiki contents:

- **Design decision pages:** one per decision, covering the problem, the options considered, the choice made, and the consequences. Decisions that change are marked as superseded, not deleted.
- **Code walkthroughs:** for each version, how each module is written and why (arm control, perception, chess engine and player model, game manager, STM32 firmware).
- **Measurements and test logs:** repeatability, placement success rates, calibration results, and game statistics.
- **Glossary:** the chess, robotics, and rating terms used in the project.

| Version | Scope | Status |
|---|---|---|
| Mark-I | Chess on the SO-ARM101, proof of concept | In progress |
| Later versions | To be defined as Mark-I measurements come in | Not started |
| Final version | Custom-built robot for chess, Shogi, and other complex board games | Not started |

Until the Wiki exists, this README describes the project and `docs/ROADMAP.md` holds the plan.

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
| 2026-12-04 | CAP 5415 report and class reference solution merged (PR #4). All branches merged into `main`: design notebooks, ROS 2/C++/firmware skeletons, project versions doc, archived README drafts. |

---

## Open questions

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
- Pyserial (Sevo bus)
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


## Current plan

Full version with dates, scenarios and cut rules: [docs/ROADMAP.md](docs/ROADMAP.md).

- **Now (Dec 1-4):** class track in Gazebo. M4 capture as a sim data generator, train the CNN, evaluate, M5 on replayed games, M3 calibration in sim, then the written report.
- **Winter break (~30 h/week):** arm bring-up, hand-eye calibration, pick-and-place, real-board vision. Mark-I MVP close or done by mid-January.
- **Spring 2027 (one dedicated day/week):** finish the MVP, ROS 2 real-time servo control, safety, logging, demo video, minimal teaching with Maia. Checkpoint in early March.
- **Summer 2027 (~30 h/week):** ACT, public LeRobot dataset and benchmark, MoveIt 2, Orin int8 or SmolVLA.
- **Target:** Recruiter core around July 2027; hard cap September 2027.

## Repository layout

| Folder | What it is | Status |
|---|---|---|
| `gambit_vision/` | Python package: calibration, capture, baseline, ResNet-18, board assembly, evaluation, chesscog comparison, move detection | M4/M5 implemented and tested; M3 and capture empty |
| `gambit_bringup/` | Gazebo world, models (board, pieces, camera, ArUco markers), configs (`board.yaml` is the source of truth for geometry) | World tested; some configs still empty |
| `gambit_description/` | SO-ARM101 URDF and meshes | Done |
| `gambit_arm/`, `gambit_game/`, `gambit_sim/` | Arm control, game loop, simulation tools | Placeholder modules; design notebooks in each `notebooks/` folder |
| `gambit_teach/` | Player model and teaching policy | Design notebooks only |
| `gambit_ros/`, `gambit_cpp/`, `firmware/stm32/` | ROS 2 nodes, C++ layer, STM32 firmware | Design skeletons |
| `docs/report/` | CAP 5415 project report (PDF and figures) | Done |
| `*/notebooks/` | The whole design as notebooks: signatures, design notes, test plans (see `docs/notebooks.md`) | Skeletons to fill in |
| `docs/` | All documentation, indexed in `docs/README.md`: `ROADMAP.md` (plan), `report/` (CAP 5415 report), `vision/` (vision design docs, data contracts, reference results), `gazebo.md`, `notebooks.md`, `PROJECT_VERSIONS.md`, `archive/` | |

Run the vision tests:

```bash
pip install -e "gambit_vision[train,dev]"
python -m pytest -q gambit_vision/tests
```

Branches: everything is merged into `main`. The working vision code and the CAP 5415 report are kept as they are; the notebook design skeletons from `claude/gambit-full-design-notebooks` sit alongside them, and the alternative README drafts from the other branches are kept in `docs/archive/`.

## License

GNU General Public License v3.0 (see `LICENSE`). Before releasing, confirm every dependency is compatible: Stockfish and lc0 are GPLv3; check Maia's weights, LeRobot, the SO-ARM100 meshes (Apache 2.0, see `gambit_description/meshes/LICENSE-SO-ARM100`) and any vendor servo code.

---

## Acknowledgments

- SO-ARM101 open hardware design and LeRobot
- Waveshare Bus Servo Adapter documentation

Gambit is a character owned by Marvel. This project is an independent fan tribute and is not affiliated with or endorsed by Marvel.
