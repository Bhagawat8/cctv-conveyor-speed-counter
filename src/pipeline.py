"""Main Guardex Conveyor Monitor orchestrator combining calibration, belt flow, detection, tracking, and HUD."""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from .belt_speed import BeltSpeedEstimate, BeltSpeedEstimator
from .calibration import BeltGeometry, build_belt_geometry
from .config import ConveyorMonitorConfig
from .detector import ConveyorObjectDetector
from .telemetry import TelemetryStore
from .tracker import ConveyorTracker, TrackerStepResult


@dataclass
class FrameMetrics:
    """Structured live telemetry snapshot emitted for every processed frame."""

    frame_index: int
    timestamp_s: float
    processing_fps: float
    line_status: str
    total_count: int
    items_per_minute: float
    belt_speed_cm_s: float
    belt_speed_m_s: float
    belt_confidence: float
    belt_method: str
    active_objects: list[dict]
    detector_mode: str


class GuardexConveyorMonitor:
    """Industry-grade real-time conveyor counter and speed monitor."""

    def __init__(
        self,
        config: ConveyorMonitorConfig,
        enable_telemetry_db: bool = True,
    ) -> None:
        try:
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass
        _ = cv2.cvtColor(np.zeros((128, 128, 3), dtype=np.uint8), cv2.COLOR_BGR2LAB)
        self.config = config
        self.enable_telemetry_db = enable_telemetry_db
        self.geometry: BeltGeometry | None = None
        self.detector: ConveyorObjectDetector | None = None
        self.belt_estimator: BeltSpeedEstimator | None = None
        self.tracker: ConveyorTracker | None = None
        self.telemetry: TelemetryStore | None = (
            TelemetryStore(config.db_path, config.line_name) if enable_telemetry_db else None
        )

        self._frame_idx = 0
        self._prev_belt_speed_cm_s = 0.0
        self._prev_tracks_rect: list[tuple[float, float, float, float]] = []
        self._prev_tracks_img: list[tuple[float, float, float, float]] = []
        self._flash_frames = 0
        self._ema_fps = float(config.target_fps)
        self._last_wall_t = time.perf_counter()
        self.show_rectified_pip = True

    def _ensure_initialized(self, frame_bgr: np.ndarray) -> np.ndarray:
        proc = self._resize_frame(frame_bgr)
        h, w = proc.shape[:2]
        if self.geometry is None or self.geometry.frame_width != w or self.geometry.frame_height != h:
            self.geometry = build_belt_geometry(self.config.calibration, w, h)
            self.detector = ConveyorObjectDetector(self.geometry, self.config.detector)
            self.belt_estimator = BeltSpeedEstimator(self.geometry, self.config.belt_speed)
            self.tracker = ConveyorTracker(self.geometry.counting_line_x_cm, self.config.tracker)
        return proc

    def _resize_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        target_w = self.config.process_width
        if w == target_w:
            return frame_bgr
        scale = float(target_w) / float(max(1, w))
        target_h = max(120, int(round(h * scale)))
        return cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    def reset_pipeline(self, new_config: ConveyorMonitorConfig | None = None) -> None:
        if new_config is not None:
            self.config = new_config
        self.geometry = None
        self.detector = None
        self.belt_estimator = None
        self.tracker = None
        self._frame_idx = 0
        self._prev_belt_speed_cm_s = 0.0
        self._prev_tracks_rect.clear()
        self._prev_tracks_img.clear()
        self._flash_frames = 0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        dt: float | None = None,
        sim_time_s: float | None = None,
    ) -> tuple[np.ndarray, FrameMetrics, TrackerStepResult, BeltSpeedEstimate]:
        t0 = time.perf_counter()
        proc = self._ensure_initialized(frame_bgr)
        assert self.geometry is not None
        assert self.detector is not None
        assert self.belt_estimator is not None
        assert self.tracker is not None

        self._frame_idx += 1
        step_dt = float(dt) if dt is not None else max(1e-3, t0 - self._last_wall_t)
        self._last_wall_t = t0
        now_ts = sim_time_s if sim_time_s is not None else time.time()

        rect_bgr = self.geometry.warp_to_rectified(proc)

        # 1. Detect foreground objects (freeze BG on slow/stop AND protect active tracked boxes)
        freeze_bg = abs(self._prev_belt_speed_cm_s) < self.config.detector.slow_freeze_speed_cm_s
        detections, rect_fg_mask = self.detector.detect(
            proc,
            rect_bgr,
            freeze_bg=freeze_bg,
            protected_rect_boxes=self._prev_tracks_rect,
            protected_img_boxes=self._prev_tracks_img,
        )

        # 2. Build union mask of detected + tracked items so belt flow only reads bare belt texture
        occ_mask = rect_fg_mask.copy()
        for det in detections:
            if det.bbox_rect is not None:
                rx1, ry1, rx2, ry2 = [int(round(v)) for v in det.bbox_rect]
                cv2.rectangle(occ_mask, (rx1, ry1), (rx2, ry2), 255, -1)
        for rx1, ry1, rx2, ry2 in self._prev_tracks_rect:
            cv2.rectangle(occ_mask, (int(round(rx1)), int(round(ry1))), (int(round(rx2)), int(round(ry2))), 255, -1)

        # 3. Estimate independent belt surface speed
        belt_est = self.belt_estimator.update(rect_bgr, occ_mask, step_dt)
        self._prev_belt_speed_cm_s = belt_est.speed_cm_s

        # 4. Track objects in calibrated world cm space, measure per-object speed, count & check jams
        trk_res = self.tracker.update(detections, belt_est.speed_cm_s, step_dt, now_ts=now_ts)
        self._prev_tracks_rect = [t.bbox_rect for t in trk_res.active_tracks if t.bbox_rect is not None]
        self._prev_tracks_img = [t.bbox_img for t in trk_res.active_tracks]

        if trk_res.newly_counted:
            self._flash_frames = 6

        if self.telemetry is not None:
            for trk in trk_res.newly_counted:
                self.telemetry.log_passed_object(trk, belt_est.speed_cm_s, ts=now_ts)
            for trk in trk_res.newly_jammed:
                self.telemetry.record_alert(
                    "ITEM_JAMMED",
                    "critical",
                    f"Track #{trk.track_id} stalled ({trk.speed_cm_s:.1f} cm/s vs belt {belt_est.speed_cm_s:.1f} cm/s)",
                    ts=now_ts,
                )
            self.telemetry.update_belt_state(belt_est.is_stopped, len(trk_res.active_tracks) > 0, ts=now_ts)

        # Determine industrial line state (differentiate halted belts vs active un-woven roller conveyors)
        moving_tracks = [t for t in trk_res.active_tracks if t.hits >= 3 and t.speed_cm_s >= 8.0]
        if any(t.status == "JAMMED" for t in trk_res.active_tracks):
            line_status = "JAM ALERT"
        elif belt_est.is_stopped:
            line_status = "ROLLER ACTIVE" if moving_tracks else "STOPPED"
        elif belt_est.speed_cm_s < -self.config.belt_speed.deadband_cm_s:
            line_status = "REVERSE"
        elif abs(belt_est.speed_cm_s) < 12.0:
            line_status = "SLOW"
        elif len(trk_res.active_tracks) == 0:
            line_status = "IDLE (EMPTY)"
        else:
            line_status = "RUNNING"

        elapsed = max(1e-4, time.perf_counter() - t0)
        inst_fps = min(240.0, 1.0 / elapsed)
        self._ema_fps = 0.2 * inst_fps + 0.8 * self._ema_fps

        annotated = self._render_hud(proc, rect_bgr, belt_est, trk_res, line_status)

        active_payload = [
            {
                "track_id": t.track_id,
                "speed_cm_s": round(t.speed_cm_s, 1),
                "speed_m_s": round(t.speed_cm_s / 100.0, 3),
                "x_cm": round(t.x_cm, 1),
                "y_cm": round(t.y_cm, 1),
                "area_cm2": round(t.area_cm2, 1),
                "status": t.status,
                "counted": t.counted,
            }
            for t in trk_res.active_tracks
        ]

        metrics = FrameMetrics(
            frame_index=self._frame_idx,
            timestamp_s=round(float(now_ts), 3),
            processing_fps=round(self._ema_fps, 1),
            line_status=line_status,
            total_count=trk_res.total_count,
            items_per_minute=round(trk_res.items_per_minute, 1),
            belt_speed_cm_s=round(belt_est.speed_cm_s, 1),
            belt_speed_m_s=round(belt_est.speed_cm_s / 100.0, 3),
            belt_confidence=round(belt_est.confidence, 2),
            belt_method=belt_est.method,
            active_objects=active_payload,
            detector_mode=self.detector.active_mode,
        )
        return annotated, metrics, trk_res, belt_est

    def _render_hud(
        self,
        frame: np.ndarray,
        rect_bgr: np.ndarray,
        belt_est: BeltSpeedEstimate,
        trk_res: TrackerStepResult,
        line_status: str,
    ) -> np.ndarray:
        assert self.geometry is not None
        out = frame.copy()
        h, w = out.shape[:2]

        # 1. Draw calibrated conveyor ROI polygon
        quad = np.round(self.geometry.img_quad).astype(np.int32)
        cv2.polylines(out, [quad], isClosed=True, color=(56, 189, 248), thickness=2)

        # 2. Draw flow direction arrow along belt centerline
        mid_start = self.geometry.world_to_img(
            np.array([[self.geometry.belt_length_cm * 0.14, self.geometry.belt_width_cm * 0.5]], dtype=np.float32)
        )[0]
        mid_end = self.geometry.world_to_img(
            np.array([[self.geometry.belt_length_cm * 0.30, self.geometry.belt_width_cm * 0.5]], dtype=np.float32)
        )[0]
        cv2.arrowedLine(
            out,
            (int(round(mid_start[0])), int(round(mid_start[1]))),
            (int(round(mid_end[0])), int(round(mid_end[1]))),
            (56, 189, 248),
            2,
            tipLength=0.3,
        )

        # 3. Draw counting gate line (pulses bright green when an item crosses)
        lp1, lp2 = self.geometry.counting_line_img
        if self._flash_frames > 0:
            line_color = (74, 222, 128)
            thickness = 4
            self._flash_frames -= 1
        else:
            line_color = (245, 158, 11)
            thickness = 2
        cv2.line(out, lp1, lp2, line_color, thickness, cv2.LINE_AA)
        cv2.putText(
            out,
            "COUNT GATE",
            (min(lp1[0], lp2[0]) + 6, min(lp1[1], lp2[1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            line_color,
            1,
            cv2.LINE_AA,
        )

        # 4. Draw tracked items, IDs, motion trails, and per-object speeds
        status_colors = {
            "MOVING": (34, 197, 94),
            "SLOW": (0, 191, 255),
            "STOPPED": (148, 163, 184),
            "JAMMED": (48, 59, 255),
        }
        for trk in trk_res.active_tracks:
            color = status_colors.get(trk.status, (34, 197, 94))
            if trk.polygon_img is not None:
                poly = np.round(trk.polygon_img).astype(np.int32)
                cv2.polylines(out, [poly], True, color, 2, cv2.LINE_AA)
            else:
                x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox_img]
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            if len(trk.trail_img) >= 2:
                pts = np.array(trk.trail_img, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [pts], False, color, 2, cv2.LINE_AA)

        placed_labels: list[tuple[int, int, int, int]] = []
        for trk in trk_res.active_tracks:
            color = status_colors.get(trk.status, (34, 197, 94))
            bx1, by1, _bx2, by2 = [int(round(v)) for v in trk.bbox_img]
            label = f"#{trk.track_id} {trk.speed_cm_s:.1f} cm/s"
            if trk.status == "JAMMED":
                label = f"#{trk.track_id} JAMMED!"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            lx = max(4, min(w - tw - 14, bx1))
            candidates_y = [max(th + 62, by1 - 4), min(h - 6, by2 + th + 10), max(th + 62, by1 - th - 16)]
            ly = candidates_y[0]
            for cy in candidates_y:
                rect = (lx, cy - th - 6, lx + tw + 10, cy + 3)
                if not any(
                    not (rect[2] < pr[0] or rect[0] > pr[2] or rect[3] < pr[1] or rect[1] > pr[3])
                    for pr in placed_labels
                ):
                    ly = cy
                    break
            placed_labels.append((lx, ly - th - 6, lx + tw + 10, ly + 3))
            cv2.rectangle(out, (lx, ly - th - 6), (lx + tw + 10, ly + 3), (15, 23, 42), -1)
            cv2.rectangle(out, (lx, ly - th - 6), (lx + tw + 10, ly + 3), color, 1)
            cv2.putText(out, label, (lx + 5, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        # 5. Top Guardex KPI HUD strip
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, 54), (11, 18, 32), -1)
        out = cv2.addWeighted(overlay, 0.82, out, 0.18, 0)

        status_col = (
            (52, 211, 153)
            if line_status == "RUNNING"
            else (59, 130, 246)
            if line_status.startswith("IDLE")
            else (0, 191, 255)
            if line_status == "SLOW"
            else (68, 68, 239)
        )
        short_name = self.config.line_name[:22] + ("..." if len(self.config.line_name) > 22 else "")
        cv2.putText(
            out,
            f"GUARDEX | {short_name}",
            (14, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (226, 232, 240),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"STATUS: {line_status} | {self._ema_fps:.0f} FPS",
            (14, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            status_col,
            1,
            cv2.LINE_AA,
        )

        # 3 live numbers highlighted clearly on top-right
        kpi_text = (
            f"PASSED: {trk_res.total_count}  |  "
            f"BELT: {belt_est.speed_cm_s:4.1f} cm/s ({belt_est.speed_cm_s / 100.0:.2f} m/s)  |  "
            f"ACTIVE: {len(trk_res.active_tracks)}"
        )
        (kw, _kh), _ = cv2.getTextSize(kpi_text, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
        cv2.putText(
            out,
            kpi_text,
            (max(300, w - kw - 14), 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (248, 250, 252),
            2,
            cv2.LINE_AA,
        )

        # 6. Optional Picture-in-Picture rectified belt strip in bottom-left
        if self.show_rectified_pip and h >= 360 and w >= 640:
            pip_w = min(240, w // 4)
            pip_h = max(48, int(round(pip_w * (rect_bgr.shape[0] / max(1, rect_bgr.shape[1])))))
            pip = cv2.resize(rect_bgr, (pip_w, pip_h))
            scale_x = pip_w / float(rect_bgr.shape[1])
            scale_y = pip_h / float(rect_bgr.shape[0])
            for pt in belt_est.feature_points_rect:
                px = int(round(pt[0] * scale_x))
                py = int(round(pt[1] * scale_y))
                cv2.circle(pip, (px, py), 2, (56, 189, 248), -1)
            y_off = h - pip_h - 12
            x_off = 12
            out[y_off : y_off + pip_h, x_off : x_off + pip_w] = pip
            cv2.rectangle(out, (x_off, y_off), (x_off + pip_w, y_off + pip_h), (56, 189, 248), 1)
            cv2.putText(
                out,
                f"BELT TOP-DOWN ({belt_est.method})",
                (x_off + 4, y_off - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (148, 163, 184),
                1,
                cv2.LINE_AA,
            )

        return out
