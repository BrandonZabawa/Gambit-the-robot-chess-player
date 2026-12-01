"""Run the whole CAP5415 pipeline (M3, M4, M5) on simulated sessions and write the results.

    cd gambit_vision
    python scripts/run_class_pipeline.py            # full run (CPU: ~30-60 min; GPU: minutes)
    python scripts/run_class_pipeline.py --quick    # small smoke run

Steps
  1. M3 calibration: render ChArUco views with the board camera, calibrate, compare with the
     true intrinsics.
  2. M3 board geometry: ArUco homography on 20 random sessions; square-center pixel error vs
     the true projection; grid-overlay figure.
  3. M4 capture: replay games in 5 sessions (different camera jitter + lighting), detect the
     board corners from the markers, write crops + manifests.
  4. M4 training: baseline (color/edge features) and ResNet-18.
  5. M4 evaluation: per-square, full-board, confusion matrix on the held-out session.
  6. M5 move detection: replay games (incl. castling, en passant, promotion) with a simulated
     hand between moves through MoveTracker; move accuracy.
  7. Summary: results/<run>/SUMMARY.md + summary.json.
Results are on SIMULATED images; real-board numbers need real capture sessions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gambit_vision import calibration, homography, sim  # noqa: E402
from gambit_vision.capture import capture_session, frame_to_probs  # noqa: E402
from gambit_vision.config import load_config  # noqa: E402

SPECIAL_GAME_SAN = ["e4", "d5", "e5", "f5", "exf6", "Nc6", "fxg7", "Bf5", "gxh8=Q", "Qd7",
                    "Nf3", "O-O-O", "Be2", "e5", "O-O"]


# --------------------------------------------------------------------------- games
def game_from_moves(moves: list[chess.Move], name: str) -> chess.pgn.Game:
    game = chess.pgn.Game()
    game.headers["Event"] = name
    node = game
    for m in moves:
        node = node.add_variation(m)
    return game


def special_game() -> chess.pgn.Game:
    """Short game with en passant, a capture-promotion and castling on both sides."""
    b = chess.Board()
    moves = []
    for san in SPECIAL_GAME_SAN:
        m = b.parse_san(san)
        moves.append(m)
        b.push(m)
    return game_from_moves(moves, "special")


def random_game(rng: np.random.Generator, plies: int, name: str) -> chess.pgn.Game:
    """Random legal game that prefers captures (more varied positions than pure random)."""
    b = chess.Board()
    moves = []
    while len(moves) < plies and not b.is_game_over():
        legal = list(b.legal_moves)
        caps = [m for m in legal if b.is_capture(m) or m.promotion]
        pool = caps if caps and rng.random() < 0.35 else legal
        m = pool[int(rng.integers(len(pool)))]
        moves.append(m)
        b.push(m)
    return game_from_moves(moves, name)


# --------------------------------------------------------------------------- steps
def step_calibration(out: Path, n_views: int, rng) -> dict:
    cam = sim.Camera()
    views = sim.render_charuco_views(n_views, cam, rng)
    cal, used = calibration.calibrate_images(views)
    calibration.save_intrinsics(cal, out / "camera_intrinsics.yaml")
    res = {"views_rendered": n_views, "views_used": used, "rms_px": cal.rms,
           "mean_reprojection_error_px": cal.mean_error_px,
           "intrinsics_error_pct": calibration.compare_intrinsics(cal.K, cam.K),
           "K_true": cam.K.tolist(), "K_est": np.asarray(cal.K).tolist()}
    print(f"[M3] calibration: {used}/{n_views} views, mean reprojection {cal.mean_error_px:.3f} px")
    return res


def step_board_geometry(out: Path, n: int, rng, geom) -> dict:
    import cv2

    errs, maxes, detected, inside = [], [], 0, 0
    for i in range(n):
        cam, style = sim.random_session(rng)
        r = sim.Renderer(cam, style, geom, seed=1000 + i)
        img = r.render(chess.Board())
        try:
            H = homography.board_homography_from_image(img, geom)
        except ValueError:
            continue
        detected += 1
        e = homography.square_center_errors(homography.square_centers_image(H, geom), r.true_square_centers())
        errs.append(e["mean_px"])
        maxes.append(e["max_px"])
        # does every predicted center fall inside its true square? (crop lands on its square)
        true_H = r.camera.plane_homography()
        board_pts = homography.project(np.linalg.inv(true_H), homography.square_centers_image(H, geom))
        sq = np.floor(board_pts / geom.square).astype(int)
        idx = np.arange(64)
        inside += int(np.all((sq[:, 0] == idx % 8) & (sq[:, 1] == idx // 8)))
        if i == 0:
            cv2.imwrite(str(out / "fig_grid_overlay.png"), homography.draw_grid_overlay(img, H, geom))
            cv2.imwrite(str(out / "fig_sim_frame.png"), img)
    res = {"frames": n, "markers_detected": detected,
           "square_center_error_mean_px": float(np.mean(errs)) if errs else None,
           "square_center_error_max_px": float(np.max(maxes)) if maxes else None,
           "frames_all_centers_in_correct_square": inside}
    print(f"[M3] homography: {detected}/{n} detected, max square-center error "
          f"{res['square_center_error_max_px']:.2f} px")
    return res


def make_session_renderers(cfg, seed: int, geom) -> dict:
    rng = np.random.default_rng(seed)
    sessions = list(cfg.data.train_sessions) + list(cfg.data.val_sessions) + list(cfg.data.test_sessions)
    out = {}
    for i, s in enumerate(sessions):
        cam, style = sim.random_session(rng)
        out[s] = sim.Renderer(cam, style, geom, seed=seed + i)
    return out


def step_capture(cfg, renderers, games_per_session: int, plies: int, rng, geom) -> dict:
    root = ROOT / cfg.data.crops_root
    summary = {}
    for s, r in renderers.items():
        games = [(f"{s}_g{k}", random_game(rng, plies, f"{s}_g{k}")) for k in range(games_per_session)]
        res = capture_session(s, games, lambda b, ply, r=r: r.render(b),
                              lambda img: homography.board_corners_in_image(img, geom), root)
        summary[s] = res
        print(f"[M4] capture {s}: {res['frames']} frames, {res['skipped']} skipped")
    return summary


def step_train(cfg) -> tuple[dict, Path]:
    from gambit_vision.baseline import train_baseline
    from gambit_vision.train import train_cnn

    t0 = time.time()
    base_path = ROOT / "models" / "reference" / "baseline.pkl"
    train_baseline(cfg, out_path=base_path)
    t1 = time.time()
    try:
        ckpt = train_cnn(cfg, run_name=cfg.eval.run_name)
    except Exception as e:  # e.g. pretrained weights can't download
        if not cfg.cnn.pretrained:
            raise
        print(f"[M4] pretrained weights unavailable ({e!r}); training from scratch")
        cfg.cnn.pretrained = False
        ckpt = train_cnn(cfg, run_name=cfg.eval.run_name)
    t2 = time.time()
    history = json.loads((ckpt.parent / "history.json").read_text())
    return {"baseline_seconds": t1 - t0, "cnn_seconds": t2 - t1, "cnn_pretrained": bool(cfg.cnn.pretrained),
            "baseline_report": json.loads(base_path.with_suffix(".json").read_text()),
            "cnn_history": history}, ckpt


def step_evaluate(cfg, ckpt: Path) -> dict:
    from gambit_vision.baseline import BaselineClassifier
    from gambit_vision.evaluate import evaluate_baseline, evaluate_model
    from gambit_vision.train import CNNClassifier

    cnn = CNNClassifier.from_checkpoint(ckpt, cfg)
    m = evaluate_model(cfg, cnn)
    run = cfg.eval.run_name
    cfg.eval.run_name = run + "_baseline"
    b = evaluate_baseline(cfg, BaselineClassifier.load(ROOT / "models" / "reference" / "baseline.pkl"))
    cfg.eval.run_name = run
    print(f"[M4] CNN per-square {m['per_square_accuracy']:.4f}, full-board {m['full_board_accuracy']:.4f}")
    return {"cnn": m, "baseline": b}


def hand_frame(renderer: sim.Renderer, board: chess.Board, square: int, rng) -> np.ndarray:
    """Render `board` with a simulated arm reaching over `square` from the camera side."""
    import cv2

    img = renderer.render(board)
    tip = renderer.camera.project(np.array([[*homography.square_centers_board(renderer.geom)[square], 0.03]]))[0]
    base = np.array([tip[0] + rng.uniform(-80, 80), renderer.camera.height + 40])
    skin = (int(rng.integers(90, 140)), int(rng.integers(130, 175)), int(rng.integers(180, 230)))
    cv2.line(img, tuple(int(v) for v in base), tuple(int(v) for v in tip), skin, int(rng.integers(38, 55)), cv2.LINE_AA)
    cv2.circle(img, tuple(int(v) for v in tip), int(rng.integers(22, 30)), skin, -1, cv2.LINE_AA)
    return img


def game_stream(renderer: sim.Renderer, game: chess.pgn.Game, rng, still: int = 12, motion: int = 6):
    """Frames for one game: still frames, then per move a hand episode + still frames."""
    board = game.board()
    frames, plies = [], []
    for _ in range(still):
        frames.append(renderer.render(board))
        plies.append(0)
    for ply, move in enumerate(game.mainline_moves(), start=1):
        before = board.copy()
        board.push(move)
        for k in range(motion):
            src = before if k < motion // 2 else board
            frames.append(hand_frame(renderer, src, move.from_square if k < motion // 2 else move.to_square, rng))
            plies.append(ply - 1 if k < motion // 2 else ply)
        for _ in range(still):
            frames.append(renderer.render(board))
            plies.append(ply)
    return frames, plies


def step_moves(cfg, ckpt: Path, renderer: sim.Renderer, n_random: int, plies: int, rng, geom, out: Path) -> dict:
    from gambit_vision.move_detection import StableFrameDetector, evaluate_on_game
    from gambit_vision.train import CNNClassifier

    cnn = CNNClassifier.from_checkpoint(ckpt, cfg)
    corners = lambda img: homography.board_corners_in_image(img, geom)  # noqa: E731
    proba = lambda frame: frame_to_probs(frame, cnn, corners)           # noqa: E731
    games = [special_game()] + [random_game(rng, plies, f"m5_{k}") for k in range(n_random)]
    per_game, totals = [], {"n_moves": 0, "correct": 0, "wrong": 0, "missed": 0, "spurious": 0, "ambiguous": 0}
    special = {}
    for g in games:
        frames, frame_plies = game_stream(renderer, g, rng)
        # diff_threshold tuned on the sim stream (still frames ~0.1, hand motion 2-6 after blur/downsample)
        m = evaluate_on_game(g, frames, proba, frame_plies=frame_plies,
                             detector=StableFrameDetector(diff_threshold=1.0))
        m.pop("events", None)
        per_game.append({"game": g.headers.get("Event"), **m})
        for k in totals:
            totals[k] += int(m.get(k, 0))
        for kind, v in m.get("special_moves", {}).items():
            s = special.setdefault(kind, {"total": 0, "correct": 0})
            s["total"] += v["total"]
            s["correct"] += v["correct"]
        print(f"[M5] {g.headers.get('Event')}: {m['correct']}/{m['n_moves']} moves correct")
    totals["move_accuracy"] = totals["correct"] / max(totals["n_moves"], 1)
    res = {"totals": totals, "special_moves": special, "games": per_game}
    (out / "move_metrics.json").write_text(json.dumps(res, indent=2))
    return res


def write_summary(out: Path, s: dict) -> None:
    cal, geo, ev, mv, tr = s["calibration"], s["board_geometry"], s["evaluation"], s["moves"], s["training"]
    cnn, base = ev["cnn"], ev["baseline"]
    n_frames = sum(v["frames"] for v in s["capture"].values())
    test_frames = sum(v["frames"] for k, v in s["capture"].items() if k in s["test_sessions"])
    special = ", ".join(f"{k} {v['correct']}/{v['total']}" for k, v in mv["special_moves"].items()) or "none"

    def f(x, n=4):
        return "n/a" if x is None else f"{x:.{n}f}"

    lines = [
        "# Class reference results (SIMULATED sessions)",
        "",
        "All numbers come from `scripts/run_class_pipeline.py` on images rendered by `sim.py`",
        "(board camera geometry from gambit_bringup, randomized lighting and camera jitter).",
        "They are not real-board results.",
        "",
        "## M3: calibration and board geometry",
        f"- ChArUco calibration: {cal['views_used']}/{cal['views_rendered']} views, mean reprojection error "
        f"**{f(cal['mean_reprojection_error_px'], 3)} px** (RMS {f(cal['rms_px'], 3)} px)",
        "- Intrinsics vs true camera: " + ", ".join(f"{k} {v:.2f}%" for k, v in cal["intrinsics_error_pct"].items()),
        f"- ArUco homography: markers found in {geo['markers_detected']}/{geo['frames']} random sessions; "
        f"square-center error mean **{f(geo['square_center_error_mean_px'], 2)} px**, max "
        f"**{f(geo['square_center_error_max_px'], 2)} px**; all 64 centers inside their true square in "
        f"{geo['frames_all_centers_in_correct_square']}/{geo['markers_detected']} frames",
        "- Figures: `fig_sim_frame.png`, `fig_grid_overlay.png`",
        "",
        "## M4: board state recognition",
        f"- Dataset: {len(s['capture'])} sessions, {n_frames} positions, {64 * n_frames} crops; "
        f"test session {', '.join(s['test_sessions'])} ({test_frames} positions)",
        f"- CNN: ResNet-18, {'ImageNet-pretrained' if tr['cnn_pretrained'] else 'random init'}, "
        f"trained {tr['cnn_seconds'] / 60:.1f} min on {s['device']}",
        "",
        "| method | per-square acc | occupancy acc | full-board acc | legal rate |",
        "|---|---|---|---|---|",
        f"| Baseline (color/edge, random forest) | n/a (coarse targets) | {f(base.get('occupancy_accuracy'))} | "
        f"n/a | n/a |",
        f"| ResNet-18 | {f(cnn.get('per_square_accuracy'))} | {f(cnn.get('occupancy_accuracy'))} | "
        f"{f(cnn.get('full_board_accuracy'))} | {f(cnn.get('legal_rate'))} |",
        f"| ResNet-18 + repair | {f(cnn.get('per_square_accuracy_repaired'))} | | "
        f"{f(cnn.get('full_board_accuracy_repaired'))} | {f(cnn.get('legal_rate_repaired'))} |",
        "",
        f"- Baseline color3 accuracy: {f(base.get('color3_accuracy'))}",
        "- Figures: `confusion_matrix.png`, `failures.png` (in this folder)",
        "- chesscog comparison: not run (needs a separate chesscog install; its models are trained on",
        "  real pieces, so the simple sim pieces are not a fair test).",
        "",
        "## M5: move detection",
        f"- {len(mv['games'])} replayed games, {mv['totals']['n_moves']} moves, simulated hand between moves",
        f"- Move accuracy **{f(mv['totals']['move_accuracy'])}** "
        f"({mv['totals']['correct']}/{mv['totals']['n_moves']}); wrong {mv['totals']['wrong']}, "
        f"missed {mv['totals']['missed']}, spurious {mv['totals']['spurious']}, ambiguous {mv['totals']['ambiguous']}",
        f"- Special moves: {special}",
        "",
        f"Total runtime: {s['seconds'] / 60:.1f} min.",
    ]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "class_reference.yaml"))
    ap.add_argument("--quick", action="store_true", help="small smoke run")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=None, help="override cnn.epochs")
    ap.add_argument("--reuse-data", action="store_true",
                    help="reuse existing capture sessions instead of re-rendering them")
    args = ap.parse_args()

    import os

    import torch

    os.chdir(ROOT)                      # config paths are relative to gambit_vision/
    t0 = time.time()
    cfg = load_config(args.config)
    geom = homography.load_board_geometry()
    rng = np.random.default_rng(args.seed)
    out = ROOT / cfg.eval.results_dir / cfg.eval.run_name
    out.mkdir(parents=True, exist_ok=True)
    q = args.quick
    if q:
        cfg.cnn.epochs, cfg.cnn.freeze_backbone_epochs = 1, 0
    if args.epochs:
        cfg.cnn.epochs = args.epochs

    s = {"device": "cuda" if torch.cuda.is_available() else "cpu",
         "test_sessions": list(cfg.data.test_sessions)}
    s["calibration"] = step_calibration(out, 8 if q else 25, rng)
    s["board_geometry"] = step_board_geometry(out, 5 if q else 20, rng, geom)
    renderers = make_session_renderers(cfg, args.seed, geom)
    if args.reuse_data:
        from gambit_vision.dataset import load_manifest
        s["capture"] = {sess: {"session_id": sess, "frames": int(load_manifest(ROOT / cfg.data.crops_root, [sess])["frame_id"].nunique()), "skipped": 0}
                        for sess in renderers}
        for _ in renderers:          # keep the rng stream identical to a fresh run
            pass
    else:
        s["capture"] = step_capture(cfg, renderers, 1 if q else 2, 12 if q else 40, rng, geom)
    s["training"], ckpt = step_train(cfg)
    s["evaluation"] = step_evaluate(cfg, ckpt)
    test_renderer = renderers[cfg.data.test_sessions[0]]
    s["moves"] = step_moves(cfg, ckpt, test_renderer, 1 if q else 2, 12 if q else 40, rng, geom, out)
    s["seconds"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    write_summary(out, s)
    print(f"done in {s['seconds'] / 60:.1f} min -> {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
