# Gambit: project versions compared

This page compares four sizes of Gambit, from the full vision down to a version you could build
over a weekend or two weeks with the arm still playing chess.

1. **Full Gambit**: everything the README describes, including later phases.
2. **Recruiter core**: the 19 job-facing deliverables in `docs/ROADMAP.md` (section 1b).
3. **Mark-I MVP**: items 1-11 of the Recruiter core. The real arm plays complete games.
4. **Gambit Weekend**: the arm plays chess, with every hard part replaced by the simplest
   thing that works.

Sources: `README.md` and `docs/ROADMAP.md`. Hour figures for versions 2 and 3 are rough, worked
out from the roadmap's time budget. Version 4's hours are an estimate for this page.

---

## 1. At a glance

| | Full Gambit | Recruiter core | Mark-I MVP | Gambit Weekend |
|---|---|---|---|---|
| **Goal** | Teach complex board games by playing them, on a custom robot | Job-facing robotics and ML portfolio, each item with a measured number | Real arm plays complete chess games and recovers from mistakes | Arm moves its own pieces in a full game against a human |
| **Length** | Multi-year (no end date set) | Dec 2026 to ~Jul 2027 target, hard cap ~Sep 2027 | Mid-Jan to early-Mar 2027 | 1 weekend (~16 h) or 2 weeks (~30-40 h) |
| **Rough hours** | Not estimated | ~400-600 h | ~200-250 h | 16-40 h |
| **Deliverables** | M1-M10, A1-A10, later phases | 19 items | 11 items | 1 working demo |
| **Games** | Chess, Shogi, others | Chess | Chess | Chess |
| **Robot** | Custom-built arm (if the SO-ARM101 falls short) | SO-ARM101 | SO-ARM101 | SO-ARM101 |

---

## 2. Feature by feature

| Area | Full Gambit | Recruiter core | Mark-I MVP | Gambit Weekend |
|---|---|---|---|---|
| **Arm control** | Custom robot, real-time C++ / STM32 layer | LeRobot, then ROS 2 + `ros2_control`, MoveIt 2 | LeRobot / ROS 2 nodes | LeRobot only: replay joint poses you recorded |
| **Knowing where squares are** | Full calibration chain | Camera calibration (M3), hand-eye calibration | Same | **No calibration.** Teleoperate to each square once and save the joint angles |
| **Pick-and-place** | Learned + planned, 99%+ per move | Scripted, then ACT / Diffusion Policy, SmolVLA | Scripted with automatic retry, 95% target | Scripted replay, no retry. Human fixes misses |
| **Special moves** | All, plus Shogi drops | All | All | Captures and castling by arm. **Human does promotion and en passant removal** |
| **Seeing the board** | Robust vision for many games | Calibration, CNN classifier (M4), move detection (M5), Kalman tracking, domain randomization | M3 + M4 + M5 on the real board | **Option A:** human types their move. **Option B (2-week):** overhead phone camera, detect which squares changed, match against legal moves. No training |
| **Board/engine mismatch** | Camera is source of truth, automatic recovery | Same (M8) | Same (M8) | Human confirms the board after each robot move |
| **Engine** | Stockfish + Maia + player model | Stockfish + Maia (M6) | Stockfish + Maia | Stockfish at a fixed `UCI_Elo` |
| **Teaching** | Full habit model, demonstrations, disclosure policy | Teaching layer v1 (A1/A4/A10) | Fixed strength only (teaching is a stretch) | **2-week only:** raise or lower `UCI_Elo` to keep the eval within a band, plus a post-game blunder list |
| **Safety** | Full | M9 (limits, heartbeat, e-stop) | M9 | Slow speed, low torque limit, hand on the power switch |
| **Simulation** | Gazebo + ROS 2 | Gazebo + ROS 2 | Gazebo first, then real arm | None |
| **Learning / ML** | Yes | ACT, SmolVLA, dataset, Orin int8 | Vision CNN only | None |
| **Data and logging** | Full | M10 + timing + public dataset | M10 + timing | A CSV of moves and whether each one needed help |
| **Demo** | Full | Demo video + benchmark table | Demo video | Phone video of one game |

---

## 3. What each step down removes

**Full Gambit -> Recruiter core:** Shogi and other games, demonstration feedback, voice, the custom
robot, and the full teaching research. What's left is what employers screen for: ROS 2, vision,
calibration, imitation learning, MoveIt, edge deployment.

**Recruiter core -> Mark-I MVP:** everything after the MVP checkpoint: ACT, the dataset and
benchmark, SmolVLA, MoveIt 2, Kalman tracking, domain randomization, the Orin deployment, and the
teaching layer. What's left is a robot that plays chess reliably.

**Mark-I MVP -> Gambit Weekend:** almost all the engineering that makes the robot *reliable and
self-sufficient*:

| Removed | Replaced with |
|---|---|
| Camera calibration, hand-eye calibration, inverse kinematics | 64 joint poses recorded by hand with the leader arm |
| CNN board recognition, move detection | Human types their move (or simple change detection in the 2-week version) |
| Automatic verification and retry | Human fixes misplaced pieces and confirms the board |
| ROS 2, Gazebo, `ros2_control` | One Python script using LeRobot and python-chess |
| Safety system | Slow motion and a hand on the power switch |
| Maia, player model | Stockfish at a fixed or slowly adjusted Elo |
| Measured accuracy targets | One number: share of robot moves that needed no help |

The weekend version still has the arm playing chess. It is a **demo**: it works while a person
watches and helps. The MVP is a **system**: it plays on its own and recovers from its own mistakes.
That difference is where most of the months go.

---

## 4. Gambit Weekend: how to build it

### Assumptions
- The SO-ARM101 leader and follower arms are assembled and the servos have their IDs assigned.
  If not, add about one day.
- Pieces are light and tall with wide squares (a 5-6 cm board makes this much easier).
- The board is taped down and never moves relative to the arm. If it moves, every saved pose has
  to be recorded again.

### Parts
1. **Arm setup:** LeRobot calibration and teleoperation of the follower with the leader.
2. **Pose recording:** for each of the 64 squares, guide the arm with the leader to the grasp
   height and save the follower's joint angles. Save one "graveyard" pose beside the board for
   captured pieces and one "home" pose. The hover pose is the grasp pose with the shoulder raised
   by a fixed offset. Saved as `square_poses.json`.
3. **Move primitive:** `move_piece(from, to)` = home -> hover(from) -> grasp(from) -> close gripper
   -> hover(from) -> hover(to) -> grasp(to) -> open gripper -> hover(to) -> home.
4. **Chess logic:** python-chess holds the board. Stockfish picks moves at a fixed `UCI_Elo`.
   - Capture: move the captured piece to the graveyard first, then make the move.
   - Castling: two `move_piece` calls (king, then rook).
   - Promotion and en passant: the robot moves the pawn and asks the human to do the rest.
5. **Game loop:** human types their move (SAN) -> check it is legal -> engine replies -> arm moves
   -> human presses Enter to confirm, or types `fix` after correcting a piece by hand.
6. **Log:** one CSV row per robot move: move, needed help (yes/no), time taken.

### 2-week additions
7. **Change-detection vision:** fixed overhead phone camera. Mark the 4 board corners by clicking
   once, warp the image to a top-down grid, compare each square's average color before and after
   the human's move, and pick the legal move that best explains the changed squares. No training
   and no calibration math beyond one homography.
8. **Closeness band:** after each human move, ask Stockfish for the eval. If Gambit is ahead by more
   than 1.5 pawns, lower `UCI_Elo` by 100; if behind by more than 1.5, raise it. This is a small
   version of the README's "keep games close" idea.
9. **Post-game report:** list the human's blunders (moves losing 2 or more pawns) from the game.

### Schedules

**One weekend (~16 h)**

| Block | Work |
|---|---|
| Sat AM | LeRobot setup, calibration, teleoperation working |
| Sat PM | Record the 64 square poses plus graveyard and home; test `move_piece` on a few squares |
| Sun AM | Chess logic, captures, castling, game loop with typed moves |
| Sun PM | Play a full game, fix the worst squares by re-recording them, film it |

**Two weeks (~30-40 h, daily or weekends)**

| Days | Work |
|---|---|
| 1-2 | LeRobot setup, calibration, teleoperation |
| 3-4 | Pose recording, `move_piece`, test every square |
| 5-6 | Chess logic, special moves, typed-move game loop, CSV log |
| 7 | First full game; re-record poor squares |
| 8-10 | Change-detection vision with the phone camera |
| 11 | Closeness band and post-game blunder report |
| 12-13 | Play 3-5 games, record the help rate |
| 14 | Demo video and short write-up |

### What the weekend version can and cannot claim

**Can claim:** a low-cost robot arm plays complete chess games, including captures and castling,
against a human, using recorded poses and a chess engine. In the 2-week version, it also sees the
human's move with a camera and adjusts its strength to keep games close.

**Cannot claim:** calibrated or measured placement accuracy, recovery without a person, learned
manipulation, a ROS 2 system, habit-based teaching, or any of the Recruiter core numbers.

---

## 5. How the versions relate

The versions build on each other. The weekend version is a good first step toward Mark-I, not a
replacement for it:

- Its LeRobot setup and pose recording are the start of **M2**.
- Its python-chess and Stockfish code becomes **M6**.
- Its game loop is a first draft of **M8**.
- Its help-rate log is a first draft of **M10**.
- The change-detection vision is a baseline to compare **M4/M5** against.

After it works, Mark-I replaces each shortcut with the real version: recorded poses with
calibration and IK, typed moves with the CNN pipeline, the human fixer with automatic recovery.
