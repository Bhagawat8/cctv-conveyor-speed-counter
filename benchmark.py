"""Quantitative industrial benchmark harness for Guardex Conveyor Monitor (Task 1)."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np

from src.belt_speed import BeltSpeedEstimator
from src.calibration import build_belt_geometry
from src.config import BeltSpeedConfig, load_config
from src.pipeline import GuardexConveyorMonitor
from src.synthetic_cctv import belt_speed_schedule_cm_s, generate_cctv_conveyor_video

TASK1_ROOT = Path(__file__).resolve().parent


def run_benchmark() -> dict:
    cfg = load_config(TASK1_ROOT / "config.json")
    video_path = TASK1_ROOT / "sample_data" / "demo_cctv_conveyor.mp4"
    gt_info = generate_cctv_conveyor_video(video_path, cfg.calibration, duration_s=22.0)

    monitor = GuardexConveyorMonitor(cfg, enable_telemetry_db=False)
    cap = cv2.VideoCapture(str(video_path))
    dt = 1.0 / gt_info["fps"]

    belt_errs: list[float] = []
    obj_errs: list[float] = []
    stopped_vals: list[float] = []
    frame_times_ms: list[float] = []

    idx = 0
    last_metrics = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t_s = idx * dt
        t0 = time.perf_counter()
        _ann, m, _trk, _b = monitor.process_frame(frame, dt=dt, sim_time_s=t_s)
        frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_metrics = m
        true_v = belt_speed_schedule_cm_s(t_s)
        if 3.0 <= t_s <= 8.0 or 15.5 <= t_s <= 20.5:
            belt_errs.append(abs(m.belt_speed_cm_s - true_v))
            for obj in m.active_objects:
                if obj["speed_cm_s"] > 5.0:
                    obj_errs.append(abs(obj["speed_cm_s"] - true_v))
        if 11.0 <= t_s <= 12.4:
            stopped_vals.append(m.belt_speed_cm_s)
    cap.release()

    # Edge-strip & reverse velocity verification
    geom = build_belt_geometry(cfg.calibration, 960, 540)
    rng = np.random.default_rng(7)
    strip = cv2.cvtColor(rng.integers(50, 200, (geom.rect_height_px, geom.rect_width_px), dtype=np.uint8), cv2.COLOR_GRAY2BGR)
    rev_est = BeltSpeedEstimator(geom, BeltSpeedConfig(allow_reverse=True, deadband_cm_s=1.0))
    for k in range(10):
        rev_out = rev_est.update(np.roll(strip, -4 * k, axis=1), None, dt=0.05)

    passed = last_metrics.total_count if last_metrics else 0
    expected = gt_info["expected_passed_count"]
    summary = {
        "frames": idx,
        "avg_cpu_fps": round(1000.0 / max(1e-3, float(np.mean(frame_times_ms))), 1),
        "count_passed": passed,
        "count_expected": expected,
        "count_accuracy_pct": round(100.0 * (1.0 - abs(passed - expected) / max(1, expected)), 1),
        "belt_speed_mae_cms": round(float(np.mean(belt_errs)), 2),
        "object_speed_mae_cms": round(float(np.mean(obj_errs)), 2),
        "stopped_belt_median_cms": round(float(np.median(stopped_vals)), 2),
        "reverse_detected_cms": round(float(rev_out.speed_cm_s), 2),
    }
    return summary


if __name__ == "__main__":
    stats = run_benchmark()
    print("=== Guardex Task 1 Quantitative Benchmark ===")
    for k, v in stats.items():
        print(f"  {k:26s}: {v}")
