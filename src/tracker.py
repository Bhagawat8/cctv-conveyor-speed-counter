"""World-space Kalman multi-object tracker, directional counting gate, and jam detector."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import TrackerConfig
from .detector import Detection


@dataclass
class TrackedObject:
    """Tracked item state in calibrated belt coordinates (cm)."""

    track_id: int
    x_cm: float
    y_cm: float
    vx_cm_s: float
    vy_cm_s: float
    speed_cm_s: float
    bbox_img: tuple[float, float, float, float]
    bbox_rect: tuple[float, float, float, float] | None
    polygon_img: np.ndarray | None
    area_cm2: float
    confidence: float
    class_name: str
    hits: int = 1
    disappeared: int = 0
    counted: bool = False
    status: str = "MOVING"
    jam_alert_emitted: bool = False
    created_ts: float = field(default_factory=time.time)
    counted_ts: float | None = None
    trail_img: list[tuple[int, int]] = field(default_factory=list)

    # Internal filter state
    _state: np.ndarray = field(default_factory=lambda: np.zeros((4, 1), dtype=np.float32), repr=False)
    _cov: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32) * 25.0, repr=False)
    _initial_x_cm: float = 0.0
    _prev_x_cm: float = 0.0
    _low_speed_s: float = 0.0


@dataclass
class TrackerStepResult:
    """Outputs produced by one tracker update step."""

    active_tracks: list[TrackedObject]
    newly_counted: list[TrackedObject]
    newly_jammed: list[TrackedObject]
    total_count: int
    items_per_minute: float


class ConveyorTracker:
    """Kalman + Hungarian tracker operating in rectified belt coordinates (cm)."""

    def __init__(self, counting_line_x_cm: float, config: TrackerConfig) -> None:
        self.counting_line_x_cm = float(counting_line_x_cm)
        self.config = config
        self._next_id = 1
        self._tracks: dict[int, TrackedObject] = {}
        self.total_count = 0
        self._count_timestamps: list[float] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self.total_count = 0
        self._count_timestamps.clear()

    def _create_track(self, det: Detection, belt_speed_cm_s: float, now_ts: float) -> TrackedObject:
        tid = self._next_id
        self._next_id += 1
        x_cm, y_cm = det.world_xy_cm
        init_vx = max(0.0, belt_speed_cm_s * 0.85)
        state = np.array([[x_cm], [y_cm], [init_vx], [0.0]], dtype=np.float32)
        cov = np.diag([16.0, 16.0, 64.0, 36.0]).astype(np.float32)

        x1, y1, x2, y2 = det.bbox_img
        cx_i = int(round(0.5 * (x1 + x2)))
        cy_i = int(round(0.5 * (y1 + y2)))

        trk = TrackedObject(
            track_id=tid,
            x_cm=x_cm,
            y_cm=y_cm,
            vx_cm_s=init_vx,
            vy_cm_s=0.0,
            speed_cm_s=init_vx if init_vx >= self.config.stationary_deadband_cm_s else 0.0,
            bbox_img=det.bbox_img,
            bbox_rect=det.bbox_rect,
            polygon_img=det.polygon_img,
            area_cm2=det.area_cm2,
            confidence=det.confidence,
            class_name=det.class_name,
            created_ts=now_ts,
            trail_img=[(cx_i, cy_i)],
            _state=state,
            _cov=cov,
            _initial_x_cm=x_cm,
            _prev_x_cm=x_cm,
        )
        self._tracks[tid] = trk
        return trk

    @staticmethod
    def _kalman_predict(trk: TrackedObject, dt: float) -> tuple[float, float]:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        q_pos = max(0.5, 4.0 * dt)
        q_vel = max(4.0, 90.0 * dt)
        Q = np.diag([q_pos, q_pos, q_vel, q_vel * 0.5]).astype(np.float32)
        trk._state = F @ trk._state
        trk._cov = F @ trk._cov @ F.T + Q
        return float(trk._state[0, 0]), float(trk._state[1, 0])

    @staticmethod
    def _kalman_correct(trk: TrackedObject, meas_x: float, meas_y: float) -> None:
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
        R = np.diag([3.0, 3.0]).astype(np.float32)
        z = np.array([[meas_x], [meas_y]], dtype=np.float32)
        y = z - (H @ trk._state)
        S = H @ trk._cov @ H.T + R
        K = trk._cov @ H.T @ np.linalg.inv(S)
        trk._state = trk._state + (K @ y)
        eye4 = np.eye(4, dtype=np.float32)
        trk._cov = (eye4 - (K @ H)) @ trk._cov

    @staticmethod
    def _rect_iou(b1: tuple[float, float, float, float] | None, b2: tuple[float, float, float, float] | None) -> float:
        if b1 is None or b2 is None:
            return 0.0
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        a1 = max(1e-3, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1e-3, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return inter / (a1 + a2 - inter)

    def _associate(
        self,
        track_ids: list[int],
        detections: list[Detection],
        pred_positions: dict[int, tuple[float, float]],
        max_dist_cm: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_ids or not detections:
            return [], list(track_ids), list(range(len(detections)))

        cost = np.full((len(track_ids), len(detections)), 1e6, dtype=np.float32)
        for ti, tid in enumerate(track_ids):
            trk = self._tracks[tid]
            px, py = pred_positions[tid]
            for di, det in enumerate(detections):
                dx = det.world_xy_cm[0] - px
                dy = det.world_xy_cm[1] - py
                dist = math.hypot(dx, dy)
                if dist <= max_dist_cm:
                    iou = self._rect_iou(trk.bbox_rect, det.bbox_rect)
                    # Blend metric world distance with IoU overlap bonus
                    cost[ti, di] = dist - 6.0 * iou

        row_ind, col_ind = linear_sum_assignment(cost)
        matched: list[tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 1e5:
                matched.append((track_ids[r], c))
                matched_t.add(track_ids[r])
                matched_d.add(c)

        unmatched_tracks = [tid for tid in track_ids if tid not in matched_t]
        unmatched_dets = [di for di in range(len(detections)) if di not in matched_d]
        return matched, unmatched_tracks, unmatched_dets

    def update(
        self,
        detections: list[Detection],
        belt_speed_cm_s: float,
        dt: float,
        now_ts: float | None = None,
    ) -> TrackerStepResult:
        dt = max(dt, 1e-3)
        ts = time.time() if now_ts is None else float(now_ts)

        pred_positions: dict[int, tuple[float, float]] = {}
        for tid, trk in self._tracks.items():
            trk._prev_x_cm = trk.x_cm
            pred_positions[tid] = self._kalman_predict(trk, dt)

        max_dist = self.config.max_match_distance_cm + abs(belt_speed_cm_s) * dt * 1.5
        confirmed_ids = [tid for tid, t in self._tracks.items() if t.hits >= 2 and t.disappeared == 0]
        other_ids = [tid for tid in self._tracks.keys() if tid not in confirmed_ids]

        matched_1, unmatched_conf, rem_dets = self._associate(
            confirmed_ids, detections, pred_positions, max_dist
        )
        rem_det_objs = [detections[i] for i in rem_dets]
        matched_2_local, unmatched_other, unmatched_rem_local = self._associate(
            other_ids, rem_det_objs, pred_positions, max_dist * 1.15
        )
        matched_2 = [(tid, rem_dets[local_di]) for tid, local_di in matched_2_local]
        unmatched_dets = [rem_dets[local_di] for local_di in unmatched_rem_local]
        unmatched_tracks = unmatched_conf + unmatched_other

        newly_counted: list[TrackedObject] = []
        newly_jammed: list[TrackedObject] = []

        for tid, di in matched_1 + matched_2:
            trk = self._tracks[tid]
            det = detections[di]
            self._kalman_correct(trk, det.world_xy_cm[0], det.world_xy_cm[1])

            trk.x_cm = float(trk._state[0, 0])
            trk.y_cm = float(trk._state[1, 0])
            trk.vx_cm_s = float(trk._state[2, 0])
            trk.vy_cm_s = float(trk._state[3, 0])

            inst_speed = math.hypot(trk.vx_cm_s, trk.vy_cm_s)
            if abs(belt_speed_cm_s) <= 0.5 and abs(trk.x_cm - trk._prev_x_cm) / dt < self.config.stationary_deadband_cm_s:
                trk._state[2, 0] *= 0.4
                trk._state[3, 0] *= 0.4
                inst_speed = 0.0

            alpha = self.config.speed_ema_alpha
            trk.speed_cm_s = alpha * inst_speed + (1.0 - alpha) * trk.speed_cm_s
            if trk.speed_cm_s < self.config.stationary_deadband_cm_s:
                trk.speed_cm_s = 0.0

            trk.bbox_img = det.bbox_img
            trk.bbox_rect = det.bbox_rect
            trk.polygon_img = det.polygon_img
            trk.area_cm2 = det.area_cm2
            trk.confidence = det.confidence
            trk.class_name = det.class_name
            trk.hits += 1
            trk.disappeared = 0

            x1, y1, x2, y2 = det.bbox_img
            trk.trail_img.append((int(round(0.5 * (x1 + x2))), int(round(0.5 * (y1 + y2)))))
            if len(trk.trail_img) > 25:
                trk.trail_img.pop(0)

            # Directional counting gate with hysteresis, travel-span check, and upstream-origin guard
            traveled_cm = abs(trk.x_cm - trk._initial_x_cm)
            if (
                not trk.counted
                and (trk.hits >= self.config.min_hits_to_count and (traveled_cm >= 6.0 or trk.hits >= 6))
                and trk._initial_x_cm < self.counting_line_x_cm + 3.0
                and trk._prev_x_cm < self.counting_line_x_cm <= trk.x_cm
            ):
                trk.counted = True
                trk.counted_ts = ts
                self.total_count += 1
                self._count_timestamps.append(ts)
                newly_counted.append(trk)

            # Jam / slippage detection: belt moves briskly while object stalls
            belt_mag = abs(belt_speed_cm_s)
            if (
                belt_mag >= self.config.jam_belt_min_speed_cm_s
                and trk.speed_cm_s < belt_mag * self.config.jam_speed_ratio_threshold
                and trk.hits >= self.config.min_hits_to_count
            ):
                trk._low_speed_s += dt
                if trk._low_speed_s >= self.config.jam_min_duration_s:
                    trk.status = "JAMMED"
                    if not trk.jam_alert_emitted:
                        trk.jam_alert_emitted = True
                        newly_jammed.append(trk)
                else:
                    trk.status = "SLOW"
            else:
                trk._low_speed_s = max(0.0, trk._low_speed_s - dt * 2.0)
                if trk.speed_cm_s <= 0.0:
                    trk.status = "STOPPED"
                elif belt_mag > 4.0 and trk.speed_cm_s < belt_mag * 0.65:
                    trk.status = "SLOW"
                else:
                    trk.status = "MOVING"

        for tid in unmatched_tracks:
            trk = self._tracks[tid]
            trk.disappeared += 1
            trk.x_cm = float(trk._state[0, 0])
            trk.y_cm = float(trk._state[1, 0])
            if trk.disappeared > self.config.max_disappeared_frames:
                del self._tracks[tid]

        for di in unmatched_dets:
            self._create_track(detections[di], belt_speed_cm_s, ts)

        # Rolling 60-second items-per-minute throughput rate
        cutoff = ts - 60.0
        self._count_timestamps = [t for t in self._count_timestamps if t >= cutoff]
        if len(self._count_timestamps) >= 2:
            span = max(10.0, ts - self._count_timestamps[0])
            ipm = (len(self._count_timestamps) / span) * 60.0
        elif len(self._count_timestamps) == 1:
            ipm = 1.0
        else:
            ipm = 0.0

        active = sorted(
            [t for t in self._tracks.values() if t.disappeared <= 2],
            key=lambda t: t.track_id,
        )
        return TrackerStepResult(
            active_tracks=active,
            newly_counted=newly_counted,
            newly_jammed=newly_jammed,
            total_count=self.total_count,
            items_per_minute=float(ipm),
        )
