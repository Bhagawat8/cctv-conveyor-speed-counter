"""Realistic off-angle CCTV synthetic factory conveyor generator for testing & validation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import build_belt_geometry
from .config import BeltCalibrationConfig


@dataclass
class _SimBox:
    box_id: int
    x_cm: float
    y_cm: float
    len_cm: float
    wid_cm: float
    color_bgr: tuple[int, int, int]
    label: str
    jam_at_s: tuple[float, float] | None = None
    counted: bool = False


def belt_speed_schedule_cm_s(t_s: float) -> float:
    """Realistic conveyor velocity profile: steady -> slowdown -> full stop -> restart -> brisk."""
    if t_s < 8.5:
        return 36.0
    if t_s < 10.0:
        # Smooth slowdown
        u = (t_s - 8.5) / 1.5
        return 36.0 * (1.0 - u)
    if t_s < 12.6:
        # Complete stoppage (tests stationary object retention & 0.0 cm/s belt reading)
        return 0.0
    if t_s < 14.2:
        # Smooth ramp up
        u = (t_s - 12.6) / 1.6
        return 38.0 * u
    return 38.0


def generate_cctv_conveyor_video(
    output_path: str | Path,
    calibration: BeltCalibrationConfig | None = None,
    width: int = 960,
    height: int = 540,
    fps: float = 20.0,
    duration_s: float = 22.0,
    seed: int = 42,
) -> dict:
    """Render a realistic off-angle CCTV conveyor MP4 with touching boxes, stops, and lighting shifts."""
    rng = np.random.default_rng(seed)
    cal = calibration or BeltCalibrationConfig()
    geom = build_belt_geometry(cal, width, height)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pre-render high-texture tiled belt strip (width = 2 * rect_w so it scrolls seamlessly)
    rw, rh = geom.rect_width_px, geom.rect_height_px
    belt_tile = np.full((rh, rw * 2, 3), (68, 74, 80), dtype=np.uint8)
    # Fine woven belt grain + diagonal ribbing + transverse belt seams every ~45 px
    grain = rng.integers(-14, 15, size=(rh, rw * 2, 1), dtype=np.int16)
    belt_tile = np.clip(belt_tile.astype(np.int16) + grain, 20, 220).astype(np.uint8)
    for x in range(0, rw * 2, 28):
        cv2.line(belt_tile, (x, 0), (x, rh - 1), (52, 57, 63), 1)
        if x % 84 == 0:
            cv2.line(belt_tile, (x, 0), (x, rh - 1), (95, 102, 110), 2)
    for y in range(6, rh, 14):
        cv2.line(belt_tile, (0, y), (rw * 2, y), (74, 80, 86), 1)
    # Add occasional wear marks/rivets so optical flow matches realistic factory belt wear
    for _ in range(90):
        rx = int(rng.integers(0, rw * 2))
        ry = int(rng.integers(8, rh - 8))
        cv2.circle(belt_tile, (rx, ry), int(rng.integers(1, 3)), (96, 100, 106), -1)

    # Static factory floor & metallic side rails background
    bg_base = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
    floor_noise = rng.integers(-6, 7, size=(height, width, 1), dtype=np.int16)
    bg_base = np.clip(bg_base.astype(np.int16) + floor_noise, 0, 255).astype(np.uint8)
    # Draw floor safety yellow line and conveyor frame rails
    quad_i = np.round(geom.img_quad).astype(np.int32)
    cv2.polylines(bg_base, [quad_i], True, (115, 122, 130), 10)
    cv2.line(bg_base, (40, height - 35), (width - 40, height - 60), (45, 165, 200), 3)

    # Schedule boxes including: single spaced, flush touching pairs, cluster, and a jammed box
    # Spawn schedule (spawn_t_s, y_cm, len_cm, wid_cm, color, label, jam_window)
    spawn_plan = [
        (0.2, 22.0, 18.0, 16.0, (112, 154, 198), "box1", None),
        (1.6, 36.0, 17.0, 15.0, (96, 138, 182), "box2", None),
        (3.4, 24.0, 19.0, 16.0, (130, 172, 212), "box3", None),
        # Touching pair #1 (flush end-to-end along travel axis)
        (5.0, 26.0, 16.0, 15.0, (108, 148, 194), "touchA1", None),
        (5.47, 26.0, 16.0, 15.0, (92, 130, 172), "touchA2", None),
        # Touching pair #2 (side-by-side touching edges)
        (7.2, 17.0, 17.0, 14.0, (124, 166, 206), "touchB1", None),
        (7.35, 31.2, 17.0, 14.0, (104, 142, 184), "touchB2", None),
        # Post-stop batch + lighting change
        (14.5, 28.0, 18.0, 16.0, (116, 158, 200), "box8", None),
        # Touching pair #3 during dim lighting
        (16.3, 25.0, 16.0, 15.0, (98, 140, 186), "touchC1", None),
        (16.78, 25.0, 16.0, 15.0, (132, 172, 214), "touchC2", None),
    ]

    active_boxes: list[_SimBox] = []
    spawn_idx = 0
    next_box_id = 1
    belt_scroll_px = 0.0
    dt = 1.0 / fps
    total_frames = int(round(duration_s * fps))
    expected_passed = 0
    counting_x_cm = cal.counting_line_ratio * cal.belt_length_cm

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    belt_mask_full = geom.roi_mask > 0

    for f_idx in range(total_frames):
        t_s = f_idx * dt
        v_cm_s = belt_speed_schedule_cm_s(t_s)
        belt_scroll_px = (belt_scroll_px + v_cm_s * geom.px_per_cm_x * dt) % float(rw)
        sx = int(round(belt_scroll_px))
        # Reverse scroll slice so belt moves from left (0) to right (+X)
        start_x = (rw - sx) % rw
        rect_strip = belt_tile[:, start_x : start_x + rw].copy()

        # Spawn scheduled boxes at entry X = -10 cm
        while spawn_idx < len(spawn_plan) and t_s >= spawn_plan[spawn_idx][0]:
            _, y_cm, l_cm, w_cm, col, lbl, jam = spawn_plan[spawn_idx]
            active_boxes.append(
                _SimBox(
                    box_id=next_box_id,
                    x_cm=-l_cm * 0.4,
                    y_cm=y_cm,
                    len_cm=l_cm,
                    wid_cm=w_cm,
                    color_bgr=col,
                    label=lbl,
                    jam_at_s=jam,
                )
            )
            next_box_id += 1
            spawn_idx += 1

        # Advance boxes and render onto rectified belt first + 3D top face in camera view
        for b in active_boxes:
            prev_x = b.x_cm
            is_jammed = b.jam_at_s is not None and b.jam_at_s[0] <= t_s <= b.jam_at_s[1]
            if not is_jammed:
                b.x_cm += v_cm_s * dt
            if not b.counted and prev_x < counting_x_cm <= b.x_cm:
                b.counted = True
                expected_passed += 1

            # Draw carton with realistic bevel/tape seam on rectified belt
            x1 = int(round((b.x_cm - b.len_cm * 0.5) * geom.px_per_cm_x))
            y1 = int(round((b.y_cm - b.wid_cm * 0.5) * geom.px_per_cm_y))
            x2 = int(round((b.x_cm + b.len_cm * 0.5) * geom.px_per_cm_x))
            y2 = int(round((b.y_cm + b.wid_cm * 0.5) * geom.px_per_cm_y))
            cv2.rectangle(rect_strip, (x1 + 3, y1 + 3), (x2 + 3, y2 + 3), (32, 35, 38), -1)  # shadow
            cv2.rectangle(rect_strip, (x1, y1), (x2, y2), b.color_bgr, -1)
            cv2.rectangle(rect_strip, (x1, y1), (x2, y2), (55, 72, 92), 2)  # crisp edge seam
            # Carton packing tape stripe
            mid_y = (y1 + y2) // 2
            cv2.rectangle(rect_strip, (x1 + 2, mid_y - 3), (x2 - 2, mid_y + 3), (175, 198, 222), -1)

        active_boxes = [b for b in active_boxes if b.x_cm < cal.belt_length_cm + 22.0]

        warped_belt = cv2.warpPerspective(rect_strip, geom.H_rect_to_img, (width, height), flags=cv2.INTER_LINEAR)
        frame = bg_base.copy()
        frame[belt_mask_full] = warped_belt[belt_mask_full]

        # Simulate factory lighting shifts & moving overhead shadow after 15.5s
        if 15.5 <= t_s < 18.5:
            frame = np.clip(frame.astype(np.float32) * 0.68, 0, 255).astype(np.uint8)
        elif 18.5 <= t_s < 21.0:
            frame = np.clip(frame.astype(np.float32) * 1.18 + 8.0, 0, 255).astype(np.uint8)

        # Passing shadow band across part of the belt between 17s and 20s
        if 17.0 <= t_s < 20.0:
            sx_band = int(((t_s - 17.0) / 3.0) * (width - 180))
            shadow_overlay = frame.copy()
            cv2.rectangle(shadow_overlay, (sx_band, 120), (sx_band + 160, height - 40), (15, 15, 18), -1)
            frame = cv2.addWeighted(shadow_overlay, 0.25, frame, 0.75, 0)

        # Mild CCTV sensor grain + slight compression softness
        sensor_noise = rng.normal(0, 2.2, size=frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + sensor_noise, 0, 255).astype(np.uint8)
        writer.write(frame)

    writer.release()

    gt = {
        "video_path": str(out_path),
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration_s,
        "total_frames": total_frames,
        "expected_passed_count": expected_passed,
        "total_spawned": len(spawn_plan),
        "belt_speed_moving_cm_s": 36.0,
    }
    gt_path = out_path.with_suffix(".ground_truth.json")
    gt_path.write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt
