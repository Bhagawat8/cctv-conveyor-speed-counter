"""Independent conveyor belt surface speed estimation via illumination-normalized optical flow."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import BeltGeometry
from .config import BeltSpeedConfig


@dataclass
class BeltSpeedEstimate:
    """Result of belt surface motion estimation for one frame."""

    speed_cm_s: float
    raw_speed_cm_s: float
    signed_speed_cm_s: float
    confidence: float
    bare_belt_ratio: float
    tracked_features: int
    method: str
    is_stopped: bool
    feature_points_rect: np.ndarray


class BeltSpeedEstimator:
    """Measures bare belt surface speed independently of foreground objects."""

    def __init__(self, geometry: BeltGeometry, config: BeltSpeedConfig) -> None:
        self.geometry = geometry
        self.config = config
        self._prev_norm: np.ndarray | None = None
        self._prev_bare_mask: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._ema_speed: float = 0.0
        self._zero_streak: int = 0
        self._border_mask = self._build_border_mask(geometry.rect_height_px, geometry.rect_width_px)
        self._edge_strip_mask = self._build_edge_strip_mask(
            geometry.rect_height_px, geometry.rect_width_px, config.edge_strip_ratio
        )
        self._hanning: np.ndarray | None = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    @staticmethod
    def _build_border_mask(h: int, w: int, margin: int = 8) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        if h > 2 * margin and w > 2 * margin:
            mask[margin : h - margin, margin : w - margin] = 255
        else:
            mask[:, :] = 255
        return mask

    @staticmethod
    def _build_edge_strip_mask(h: int, w: int, strip_ratio: float) -> np.ndarray:
        """Top and bottom conveyor rail/edge strips for roller or side-texture fallback flow."""
        mask = np.zeros((h, w), dtype=np.uint8)
        strip_h = max(6, int(round(h * strip_ratio)))
        margin_x = 8 if w > 20 else 0
        mask[2 : min(h, strip_h + 2), margin_x : w - margin_x] = 255
        mask[max(0, h - strip_h - 2) : max(0, h - 2), margin_x : w - margin_x] = 255
        return mask

    def _estimate_edge_strip_flow(
        self,
        prev_norm: np.ndarray,
        curr_norm: np.ndarray,
        bare_mask: np.ndarray,
    ) -> tuple[float | None, float]:
        """Track side-belt or roller strips when dense cargo or smooth central belt starves interior flow."""
        strip_bare = cv2.bitwise_and(bare_mask, self._edge_strip_mask)
        if int(np.count_nonzero(strip_bare)) < 80:
            strip_bare = self._edge_strip_mask
        pts0 = self._detect_features(prev_norm, strip_bare, max(40, self.config.max_features // 2))
        if len(pts0) >= 6:
            pts1, st, _err = cv2.calcOpticalFlowPyrLK(
                prev_norm,
                curr_norm,
                pts0,
                None,
                winSize=(17, 17),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if pts1 is not None and st is not None:
                good = st.reshape(-1) == 1
                p0 = pts0.reshape(-1, 2)[good]
                p1 = pts1.reshape(-1, 2)[good]
                h, w = curr_norm.shape
                kept = [
                    pt1[0] - pt0[0]
                    for pt0, pt1 in zip(p0, p1)
                    if 0 <= pt1[0] < w and 0 <= pt1[1] < h and abs(pt1[1] - pt0[1]) <= max(3.0, abs(pt1[0] - pt0[0]) * 0.45 + 1.5)
                ]
                if len(kept) >= max(4, self.config.min_features // 3):
                    dxs = np.asarray(kept, dtype=np.float32)
                    med = float(np.median(dxs))
                    mad = float(np.median(np.abs(dxs - med)))
                    inliers = dxs[np.abs(dxs - med) <= max(1.5, 2.5 * mad)]
                    if len(inliers) >= 4:
                        return float(np.median(inliers)), float(min(0.85, len(inliers) / 24.0))
        return None, 0.0

    def _normalize_texture(self, gray: np.ndarray) -> np.ndarray:
        """Divide by smooth local illumination and enhance faint belt weave via CLAHE."""
        blur = cv2.GaussianBlur(gray, (31, 31), 0)
        gray_f = gray.astype(np.float32) + 8.0
        blur_f = blur.astype(np.float32) + 8.0
        norm = np.clip((gray_f / blur_f) * 128.0, 0.0, 255.0).astype(np.uint8)
        return self._clahe.apply(norm)

    def reset(self) -> None:
        self._prev_norm = None
        self._prev_bare_mask = None
        self._prev_pts = None
        self._ema_speed = 0.0
        self._zero_streak = 0

    def _detect_features(self, norm_gray: np.ndarray, bare_mask: np.ndarray, max_count: int) -> np.ndarray:
        if max_count <= 0:
            return np.empty((0, 1, 2), dtype=np.float32)
        pts = cv2.goodFeaturesToTrack(
            norm_gray,
            maxCorners=max_count,
            qualityLevel=0.008,
            minDistance=10,
            mask=bare_mask,
            blockSize=5,
        )
        if pts is None:
            return np.empty((0, 1, 2), dtype=np.float32)
        return pts.astype(np.float32)

    def _estimate_phase_correlate(
        self,
        prev_norm: np.ndarray,
        curr_norm: np.ndarray,
        bare_mask: np.ndarray,
    ) -> tuple[float | None, float]:
        """Fallback sub-pixel translation estimation along horizontal belt strips."""
        h, w = curr_norm.shape
        if self._hanning is None or self._hanning.shape != (h, w):
            self._hanning = cv2.createHanningWindow((w, h), cv2.CV_32F)

        # Weight both frames by bare_mask so objects don't bias global phase correlation
        weight = (bare_mask > 0).astype(np.float32)
        if float(weight.mean()) < 0.25:
            return None, 0.0

        p_f = (prev_norm.astype(np.float32) - 128.0) * weight * self._hanning
        c_f = (curr_norm.astype(np.float32) - 128.0) * weight * self._hanning
        (dx, dy), response = cv2.phaseCorrelate(p_f, c_f)
        if response < 0.08 or abs(dy) > max(4.0, abs(dx) * 0.6 + 2.0):
            return None, float(response)
        return float(dx), float(min(1.0, response * 2.0))

    def update(
        self,
        rect_bgr: np.ndarray,
        rect_object_mask: np.ndarray | None,
        dt: float,
    ) -> BeltSpeedEstimate:
        """Estimate instantaneous and smoothed belt surface speed in cm/s."""
        dt = max(dt, 1e-3)
        rect_gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY) if rect_bgr.ndim == 3 else rect_bgr
        curr_norm = self._normalize_texture(rect_gray)

        h, w = curr_norm.shape
        if rect_object_mask is not None:
            dil_px = self.config.object_dilation_px
            if dil_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px * 2 + 1, dil_px * 2 + 1))
                occ = cv2.dilate((rect_object_mask > 0).astype(np.uint8) * 255, k)
            else:
                occ = (rect_object_mask > 0).astype(np.uint8) * 255
            bare_mask = cv2.bitwise_and(cv2.bitwise_not(occ), self._border_mask)
        else:
            bare_mask = self._border_mask.copy()

        total_interior = max(1, int(np.count_nonzero(self._border_mask)))
        bare_ratio = float(np.count_nonzero(bare_mask)) / float(total_interior)

        if self._prev_norm is None:
            self._prev_norm = curr_norm
            self._prev_bare_mask = bare_mask
            self._prev_pts = self._detect_features(curr_norm, bare_mask, self.config.max_features)
            return BeltSpeedEstimate(
                speed_cm_s=0.0,
                raw_speed_cm_s=0.0,
                signed_speed_cm_s=0.0,
                confidence=0.0,
                bare_belt_ratio=bare_ratio,
                tracked_features=len(self._prev_pts),
                method="warmup",
                is_stopped=True,
                feature_points_rect=self._prev_pts.reshape(-1, 2) if len(self._prev_pts) else np.empty((0, 2)),
            )

        dx_px: float | None = None
        confidence = 0.0
        method = "none"
        valid_curr_pts = np.empty((0, 2), dtype=np.float32)

        if self._prev_pts is not None and len(self._prev_pts) >= 4:
            next_pts, status, _err = cv2.calcOpticalFlowPyrLK(
                self._prev_norm,
                curr_norm,
                self._prev_pts,
                None,
                winSize=(19, 19),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if next_pts is not None and status is not None:
                good_mask = status.reshape(-1) == 1
                p0 = self._prev_pts.reshape(-1, 2)[good_mask]
                p1 = next_pts.reshape(-1, 2)[good_mask]

                # Filter out points outside frame or landing on foreground objects
                kept_p0 = []
                kept_p1 = []
                for pt0, pt1 in zip(p0, p1):
                    x0, y0 = int(round(pt0[0])), int(round(pt0[1]))
                    x1, y1 = int(round(pt1[0])), int(round(pt1[1]))
                    if 0 <= x1 < w and 0 <= y1 < h and bare_mask[y1, x1] > 0:
                        if self._prev_bare_mask is None or (0 <= x0 < w and 0 <= y0 < h and self._prev_bare_mask[y0, x0] > 0):
                            disp = pt1 - pt0
                            # Belt moves primarily along rectified X axis; reject large lateral jumps
                            if abs(disp[1]) <= max(3.5, abs(disp[0]) * 0.45 + 1.5):
                                kept_p0.append(pt0)
                                kept_p1.append(pt1)

                if len(kept_p1) >= self.config.min_features:
                    arr0 = np.asarray(kept_p0, dtype=np.float32)
                    arr1 = np.asarray(kept_p1, dtype=np.float32)
                    dxs = arr1[:, 0] - arr0[:, 0]
                    med_dx = float(np.median(dxs))
                    mad = float(np.median(np.abs(dxs - med_dx)))
                    inliers = np.abs(dxs - med_dx) <= max(1.5, 2.5 * mad)
                    if int(np.count_nonzero(inliers)) >= max(6, self.config.min_features // 2):
                        dx_px = float(np.median(dxs[inliers]))
                        valid_curr_pts = arr1[inliers]
                        inlier_ratio = float(np.count_nonzero(inliers)) / float(len(dxs))
                        feat_factor = min(1.0, float(np.count_nonzero(inliers)) / 40.0)
                        confidence = 0.5 * inlier_ratio + 0.5 * feat_factor
                        method = "lk_flow"

        if dx_px is None and self.config.use_phase_correlation_fallback:
            pc_dx, pc_conf = self._estimate_phase_correlate(self._prev_norm, curr_norm, bare_mask)
            if pc_dx is not None:
                dx_px = pc_dx
                confidence = pc_conf
                method = "phase_corr"

        if dx_px is None and self.config.edge_strip_fallback:
            es_dx, es_conf = self._estimate_edge_strip_flow(self._prev_norm, curr_norm, bare_mask)
            if es_dx is not None:
                dx_px = es_dx
                confidence = es_conf
                method = "edge_strip"

        # Refresh keypoints for the next frame across bare belt regions
        refresh_mask = bare_mask.copy()
        for pt in valid_curr_pts:
            cv2.circle(refresh_mask, (int(round(pt[0])), int(round(pt[1]))), 9, 0, -1)
        needed = max(0, self.config.max_features - len(valid_curr_pts))
        fresh_pts = self._detect_features(curr_norm, refresh_mask, needed)
        if len(valid_curr_pts) > 0 and len(fresh_pts) > 0:
            self._prev_pts = np.vstack([valid_curr_pts.reshape(-1, 1, 2), fresh_pts])
        elif len(fresh_pts) > 0:
            self._prev_pts = fresh_pts
        elif len(valid_curr_pts) > 0:
            self._prev_pts = valid_curr_pts.reshape(-1, 1, 2)
        else:
            self._prev_pts = self._detect_features(curr_norm, bare_mask, self.config.max_features)

        self._prev_norm = curr_norm
        self._prev_bare_mask = bare_mask

        if dx_px is None:
            raw_signed = self._ema_speed
            self._ema_speed *= 0.85
            method = "hold"
        else:
            raw_signed = (dx_px / self.geometry.px_per_cm_x) / dt
            if abs(raw_signed) > self.config.max_realistic_speed_cm_s:
                raw_signed = self._ema_speed
            else:
                if abs(raw_signed) < self.config.deadband_cm_s:
                    self._zero_streak += 1
                    alpha = 0.65 if self._zero_streak >= 2 else self.config.ema_alpha
                else:
                    self._zero_streak = 0
                    alpha = self.config.ema_alpha
                self._ema_speed = alpha * raw_signed + (1.0 - alpha) * self._ema_speed

        if self._zero_streak >= 3 and abs(self._ema_speed) < self.config.deadband_cm_s * 1.5:
            self._ema_speed = 0.0

        if self.config.allow_reverse:
            belt_speed = float(self._ema_speed)
            if abs(belt_speed) < self.config.deadband_cm_s:
                belt_speed = 0.0
            raw_out = float(raw_signed)
            stopped = abs(belt_speed) <= 0.0
        else:
            belt_speed = max(0.0, float(self._ema_speed))
            if belt_speed < self.config.deadband_cm_s:
                belt_speed = 0.0
            raw_out = max(0.0, float(raw_signed))
            stopped = belt_speed <= 0.0

        return BeltSpeedEstimate(
            speed_cm_s=belt_speed,
            raw_speed_cm_s=raw_out,
            signed_speed_cm_s=float(self._ema_speed),
            confidence=float(confidence),
            bare_belt_ratio=bare_ratio,
            tracked_features=int(len(valid_curr_pts)),
            method=method,
            is_stopped=stopped,
            feature_points_rect=valid_curr_pts,
        )
