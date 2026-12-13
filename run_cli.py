"""CLI runner for Guardex Real-Time Conveyor Belt Counter (Task 1)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

TASK1_ROOT = Path(__file__).resolve().parent
if str(TASK1_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK1_ROOT))

from src.config import ConveyorMonitorConfig, load_config  # noqa: E402
from src.pipeline import GuardexConveyorMonitor  # noqa: E402
from src.synthetic_cctv import generate_cctv_conveyor_video  # noqa: E402


def resolve_task_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == TASK1_ROOT.name:
        return (TASK1_ROOT.parent / p).resolve()
    cwd_cand = (Path.cwd() / p).resolve()
    if cwd_cand.exists():
        return cwd_cand
    return (TASK1_ROOT / p).resolve()


def open_video_source(source: str) -> tuple[cv2.VideoCapture, bool]:
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        return cap, True
    if source.startswith(("rtsp://", "http://", "https://")):
        cap = cv2.VideoCapture(source)
        return cap, True
    src_path = resolve_task_path(source)
    if not src_path.exists() and source == "sample_data/demo_cctv_conveyor.mp4":
        print(f"[Guardex] Generating realistic CCTV demo footage at {src_path}...")
        generate_cctv_conveyor_video(src_path)
    cap = cv2.VideoCapture(str(src_path))
    return cap, False


def main() -> int:
    parser = argparse.ArgumentParser(description="Guardex Edge Conveyor Counter & Speed Monitor (Task 1)")
    parser.add_argument("--config", default=str(TASK1_ROOT / "config.json"), help="Path to config.json")
    parser.add_argument("--source", default=None, help="Video path, webcam index (e.g. 0), or RTSP URL")
    parser.add_argument("--mode", choices=["classical", "onnx"], default=None, help="Detector backend mode")
    parser.add_argument("--detect-space", choices=["rectified", "camera_roi"], default=None, help="Classical detection space")
    parser.add_argument("--onnx-model", default=None, help="Path to lightweight ONNX model (when mode=onnx)")
    parser.add_argument("--generate-demo", action="store_true", help="Generate synthetic CCTV demo video and exit")
    parser.add_argument("--save-video", default=None, help="Optional path to save annotated MP4 video")
    parser.add_argument("--export-csv", default=None, help="Optional path to save passed objects CSV")
    parser.add_argument("--show", action="store_true", help="Show live OpenCV window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = full stream)")
    args = parser.parse_args()

    cfg: ConveyorMonitorConfig = load_config(args.config)
    if args.source is not None:
        cfg.source = args.source
    if args.mode is not None:
        cfg.detector.mode = args.mode
    if args.detect_space is not None:
        cfg.detector.detect_space = args.detect_space
    if args.onnx_model is not None:
        cfg.detector.onnx_model_path = args.onnx_model
    cfg.db_path = str(resolve_task_path(cfg.db_path))

    if args.generate_demo:
        demo_out = resolve_task_path("sample_data/demo_cctv_conveyor.mp4")
        gt = generate_cctv_conveyor_video(demo_out, cfg.calibration)
        print(f"Generated CCTV demo video: {gt}")
        return 0

    cap, is_live = open_video_source(cfg.source)
    if not cap.isOpened():
        print(f"ERROR: Could not open video source: {cfg.source}", file=sys.stderr)
        return 1

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1.0 or src_fps > 120.0:
        src_fps = cfg.target_fps
    dt_fixed = None if is_live else (1.0 / src_fps)

    monitor = GuardexConveyorMonitor(cfg, enable_telemetry_db=True)
    if monitor.telemetry is not None:
        monitor.telemetry.clear_session()

    writer = None
    save_path = resolve_task_path(args.save_video) if args.save_video else None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    last_metrics = None
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1
            sim_t = None if is_live else (frame_count / src_fps)
            annotated, metrics, _trk, _belt = monitor.process_frame(frame, dt=dt_fixed, sim_time_s=sim_t)
            last_metrics = metrics

            if save_path is not None:
                if writer is None:
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(save_path), fourcc, src_fps, (w, h))
                writer.write(annotated)

            if args.show:
                cv2.imshow("Guardex Conveyor Monitor (Task 1)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    monitor.reset_pipeline()

            if frame_count % 40 == 0:
                obj_str = ", ".join(f"#{o['track_id']}:{o['speed_cm_s']}cm/s" for o in metrics.active_objects) or "none"
                print(
                    f"[Frame {frame_count:04d}] Status={metrics.line_status:12s} | "
                    f"Passed={metrics.total_count:2d} | Belt={metrics.belt_speed_cm_s:5.1f} cm/s | "
                    f"Objects=[{obj_str}] | {metrics.processing_fps:.1f} FPS"
                )

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = max(1e-3, time.perf_counter() - t_start)
    print(f"\nProcessed {frame_count} frames in {elapsed:.2f}s ({frame_count / elapsed:.1f} avg FPS).")
    if last_metrics is not None:
        print(f"Final Passed Count: {last_metrics.total_count} | Last Belt Speed: {last_metrics.belt_speed_cm_s} cm/s")

    if args.export_csv and monitor.telemetry is not None:
        csv_path = resolve_task_path(args.export_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text(monitor.telemetry.export_objects_csv(), encoding="utf-8")
        print(f"Saved telemetry CSV to {csv_path}")

    if monitor.telemetry is not None:
        monitor.telemetry.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
