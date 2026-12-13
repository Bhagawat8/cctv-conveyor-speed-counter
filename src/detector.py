"""Dual-mode object detector for Task 1: Classical CV (selective BG + watershed) and lightweight ONNX."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import BeltGeometry
from .config import DetectorConfig

try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass


@dataclass
class Detection:
    """Single detected item on the conveyor belt."""

    bbox_img: tuple[float, float, float, float]  # x1, y1, x2, y2 in camera frame
    bbox_rect: tuple[float, float, float, float] | None  # x1, y1, x2, y2 in rectified belt frame
    polygon_img: np.ndarray | None  # Nx2 corners in camera frame
    world_xy_cm: tuple[float, float]  # (X_cm along belt, Y_cm across belt)
    area_cm2: float
    confidence: float
    class_name: str = "item"
    source: str = "classical"


def split_touching_component(
    comp_mask: np.ndarray,
    comp_bgr: np.ndarray,
    px_per_cm: float,
    px_area_cm2: float,
    min_peak_dist_cm: float,
    min_child_cm2: float,
    guide_points_local: list[tuple[float, float]] | None = None,
) -> list[np.ndarray]:
    """Split touching objects using fast downscaled seam-attenuated distance transform + watershed."""
    h, w = comp_mask.shape
    if h < 10 or w < 10:
        return [comp_mask]

    # Downscale large components (e.g. 3D boxes in camera_roi) so watershed stays < 2ms on CPU
    max_side = max(h, w)
    if max_side > 160:
        ws = 160.0 / float(max_side)
        sw, sh = max(16, int(round(w * ws))), max(16, int(round(h * ws)))
        m_small = cv2.resize(comp_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        b_small = cv2.resize(comp_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        ws = 1.0
        sw, sh = w, h
        m_small = comp_mask
        b_small = comp_bgr

    dist = cv2.distanceTransform(m_small, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist <= 2.0:
        return [comp_mask]

    gray = cv2.cvtColor(b_small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    bh_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    blackhat_raw = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, bh_k).astype(np.float32)
    seam_strength = 0.70 * grad + 2.4 * blackhat_raw

    eroded = cv2.erode(m_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if np.any(eroded > 0):
        internal_seam = seam_strength * (eroded > 0).astype(np.float32)
        g_max = float(np.percentile(internal_seam[eroded > 0], 98))
        if g_max > 18.0:
            norm_seam = np.clip(internal_seam / g_max, 0.0, 1.0)
            dist_seamed = dist * (1.0 - 0.44 * norm_seam)
        else:
            dist_seamed = dist
    else:
        dist_seamed = dist

    raw_dist_smooth = cv2.GaussianBlur(dist, (5, 5), 1.0)
    bh_smooth = cv2.GaussianBlur(blackhat_raw, (5, 5), 0.8)
    dist_smooth = cv2.GaussianBlur(dist_seamed, (5, 5), 1.0)
    min_peak_dist_px = max(6, int(round(min_peak_dist_cm * px_per_cm * ws)))
    footprint_size = max(5, min_peak_dist_px | 1)
    dilated_dist = cv2.dilate(dist_smooth, np.ones((footprint_size, footprint_size), np.uint8))
    local_max = (dist_smooth == dilated_dist) & (
        dist_smooth >= max(2.0, 0.40 * float(dist_smooth.max()))
    )

    num_peaks, _peak_labels, _stats, centroids = cv2.connectedComponentsWithStats(local_max.astype(np.uint8))
    raw_peaks = [centroids[i] for i in range(1, num_peaks)]

    def _has_real_valley(p_a: tuple[float, float], p_b: tuple[float, float]) -> bool:
        n_samples = 16
        xs = np.clip(np.round(np.linspace(p_a[0], p_b[0], n_samples)).astype(int), 0, sw - 1)
        ys = np.clip(np.round(np.linspace(p_a[1], p_b[1], n_samples)).astype(int), 0, sh - 1)
        prof = dist_smooth[ys, xs]
        end_min = min(float(prof[0]), float(prof[-1]))
        if end_min <= 1e-3 or float(prof.min()) >= 0.85 * end_min:
            return False
        raw_prof = raw_dist_smooth[ys, xs]
        raw_end_min = min(float(raw_prof[0]), float(raw_prof[-1]))
        has_geom_neck = raw_end_min > 1e-3 and float(raw_prof.min()) < 0.88 * raw_end_min
        bh_peak = float(bh_smooth[ys[2:-2], xs[2:-2]].max()) if n_samples > 5 else 0.0
        has_dark_crease = bh_peak >= 22.0
        return has_geom_neck or has_dark_crease

    filtered_peaks: list[tuple[float, float]] = []
    for cx, cy in sorted(
        raw_peaks,
        key=lambda p: float(dist_smooth[int(round(p[1])), int(round(p[0]))]),
        reverse=True,
    ):
        cand_pt = (float(cx), float(cy))
        if all(
            ((cx - px) ** 2 + (cy - py) ** 2) >= (min_peak_dist_px * 0.85) ** 2
            and _has_real_valley(cand_pt, (px, py))
            for px, py in filtered_peaks
        ):
            filtered_peaks.append(cand_pt)

    if len(filtered_peaks) < 2 and guide_points_local and len(guide_points_local) >= 2:
        guided: list[tuple[float, float]] = []
        for gx_raw, gy_raw in guide_points_local:
            gx_s = min(float(sw - 1), max(0.0, gx_raw * ws))
            gy_s = min(float(sh - 1), max(0.0, gy_raw * ws))
            if m_small[int(round(gy_s)), int(round(gx_s))] == 0:
                continue
            if all(((gx_s - px) ** 2 + (gy_s - py) ** 2) >= (min_peak_dist_px * 0.65) ** 2 for px, py in guided):
                guided.append((gx_s, gy_s))
        if len(guided) >= 2:
            filtered_peaks = guided

    if len(filtered_peaks) < 2:
        return [comp_mask]

    markers = np.zeros((sh, sw), dtype=np.int32)
    certain_bg = cv2.dilate(m_small, np.ones((5, 5), np.uint8), iterations=1) == 0
    markers[certain_bg] = 1
    seed_r = max(2, min(5, min_peak_dist_px // 4))
    for idx, (px, py) in enumerate(filtered_peaks, start=2):
        cv2.circle(markers, (int(round(px)), int(round(py))), seed_r, idx, -1)

    topo_src = np.clip((seam_strength / max(1.0, float(seam_strength.max()))) * 255.0, 0, 255).astype(np.uint8)
    topo = cv2.merge([topo_src, topo_src, topo_src])
    cv2.watershed(topo, markers)

    if ws < 1.0:
        markers_full = cv2.resize(markers.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        markers_full = markers

    sub_masks: list[np.ndarray] = []
    for idx in range(2, len(filtered_peaks) + 2):
        sub = ((markers_full == idx) & (comp_mask > 0)).astype(np.uint8) * 255
        area_cm2 = float(np.count_nonzero(sub)) * px_area_cm2
        if area_cm2 >= min_child_cm2:
            sub_masks.append(sub)

    return sub_masks if len(sub_masks) >= 2 else [comp_mask]


def _collect_guide_points(
    protected_boxes: list[tuple[float, float, float, float]] | None,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> list[tuple[float, float]]:
    """Return active track centers that fall inside the local crop box for merge-prevention watershed."""
    if not protected_boxes:
        return []
    pts: list[tuple[float, float]] = []
    for bx1, by1, bx2, by2 in protected_boxes:
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            pts.append((float(cx - x0), float(cy - y0)))
    return pts


class _SelectiveBgEngine:
    """Shared selective-update MOG2 + clean-reference background engine immune to slow/jammed absorption."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=config.mog2_history,
            varThreshold=config.mog2_var_threshold,
            detectShadows=config.shadow_suppression,
        )
        self.bg_sub.setShadowThreshold(0.55)
        self.bg_sub.setShadowValue(127)
        self._frame_count = 0
        self._ref_luma: float | None = None
        self._clean_bg_bgr: np.ndarray | None = None
        self._clean_bg_l: np.ndarray | None = None
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        close_sz = 13 if config.detect_space == "camera_roi" else 5
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_sz, close_sz))

    def reset(self) -> None:
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=self.config.mog2_history,
            varThreshold=self.config.mog2_var_threshold,
            detectShadows=self.config.shadow_suppression,
        )
        self.bg_sub.setShadowThreshold(0.55)
        self.bg_sub.setShadowValue(127)
        self._frame_count = 0
        self._ref_luma = None
        self._clean_bg_bgr = None
        self._clean_bg_l = None

    def _compensate_illumination(self, bgr: np.ndarray, protect_mask: np.ndarray | None = None) -> np.ndarray:
        if not self.config.illumination_normalization:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)

        # Measure gain on identical bare pixels in current frame vs clean background reference
        # so entering/large foreground cartons never bias global illumination gain.
        bare = (~protect_mask) if protect_mask is not None else None
        if self._clean_bg_bgr is not None and self._clean_bg_bgr.shape[:2] == bgr.shape[:2]:
            if self._clean_bg_l is None or self._clean_bg_l.shape[:2] != bgr.shape[:2]:
                clean_u8 = np.clip(self._clean_bg_bgr, 0, 255).astype(np.uint8)
                self._clean_bg_l = cv2.cvtColor(clean_u8, cv2.COLOR_BGR2LAB)[:, :, 0]
            clean_l = self._clean_bg_l
            if bare is not None and int(np.count_nonzero(bare)) >= max(64, int(0.15 * bgr.shape[0] * bgr.shape[1])):
                curr_med = float(np.median(l_chan[bare]))
                ref_med = float(np.median(clean_l[bare]))
            else:
                curr_med = float(np.median(l_chan))
                ref_med = float(np.median(clean_l))
        else:
            curr_med = float(np.median(l_chan))
            if self._ref_luma is None:
                self._ref_luma = curr_med
            ref_med = self._ref_luma

        if curr_med < 5.0 or ref_med < 5.0:
            return bgr
        gain = float(np.clip(ref_med / curr_med, 0.55, 1.85))
        if abs(gain - 1.0) < 0.03:
            return bgr
        l_comp = np.clip(l_chan.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([l_comp, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    def extract_foreground(
        self,
        bgr: np.ndarray,
        freeze_bg: bool,
        protected_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._frame_count += 1
        h, w = bgr.shape[:2]

        protect_mask = np.zeros((h, w), dtype=bool)
        if protected_boxes:
            for bx1, by1, bx2, by2 in protected_boxes:
                x0 = max(0, int(np.floor(bx1)) - 6)
                y0 = max(0, int(np.floor(by1)) - 6)
                x1 = min(w, int(np.ceil(bx2)) + 6)
                y1 = min(h, int(np.ceil(by2)) + 6)
                if x1 > x0 and y1 > y0:
                    protect_mask[y0:y1, x0:x1] = True

        norm_bgr = self._compensate_illumination(bgr, protect_mask=protect_mask)

        if self._clean_bg_bgr is None or self._clean_bg_bgr.shape[:2] != (h, w):
            self._clean_bg_bgr = norm_bgr.astype(np.float32)

        if self._frame_count <= self.config.warmup_frames:
            raw_fg = self.bg_sub.apply(norm_bgr, learningRate=0.08)
            fg_bin = np.where(raw_fg == 255, 255, 0).astype(np.uint8)
            cv2.accumulateWeighted(norm_bgr, self._clean_bg_bgr, 0.15)
            self._clean_bg_l = None
        else:
            # Step 1: evaluate foreground with lr=0.0 so stationary/jammed objects never corrupt MOG2
            raw_fg = self.bg_sub.apply(norm_bgr, learningRate=0.0)
            fg_mog2 = np.where(raw_fg == 255, 255, 0).astype(np.uint8)

            # Step 2: reinforce foreground via persistent clean background reference (prevents hollow box interiors & jam fade)
            diff_bgr = np.abs(norm_bgr.astype(np.float32) - self._clean_bg_bgr)
            diff_max = np.max(diff_bgr, axis=2)
            bg_thresh = max(24.0, self.config.mog2_var_threshold * 1.15)
            if self.config.detect_space == "camera_roi":
                diff_fg = diff_max > bg_thresh
            else:
                diff_fg = (diff_max > bg_thresh) & protect_mask
            fg_bin = np.where((fg_mog2 > 0) | diff_fg, 255, 0).astype(np.uint8)

            fg_ratio = float(np.count_nonzero(fg_bin)) / float(max(1, fg_bin.size))
            flash_thresh = 0.92 if self.config.detect_space == "camera_roi" else 0.78
            if fg_ratio > flash_thresh:
                self.bg_sub.apply(norm_bgr, learningRate=0.35)
                cv2.accumulateWeighted(norm_bgr, self._clean_bg_bgr, 0.35)
                self._clean_bg_l = None
                return np.zeros((h, w), dtype=np.uint8), norm_bgr

            # Step 3: selective background learning ONLY on bare unprotected pixels on alternating moving frames
            if not freeze_bg and (self._frame_count % 2 == 0):
                clean_u8 = np.clip(self._clean_bg_bgr, 0, 255).astype(np.uint8)
                bg_feed = norm_bgr.copy()
                skip_update = protect_mask | (fg_bin > 0)
                bg_feed[skip_update] = clean_u8[skip_update]
                self.bg_sub.apply(bg_feed, learningRate=0.008)
                bare_u8 = (~skip_update).astype(np.uint8)
                cv2.accumulateWeighted(norm_bgr, self._clean_bg_bgr, 0.025, mask=bare_u8)
                self._clean_bg_l = None

        clean = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, self._k_open)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, self._k_close)
        if self.config.detect_space == "camera_roi":
            # Fill interior holes inside smooth flat cardboard/carton faces
            filled = np.zeros_like(clean)
            cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if cv2.contourArea(c) >= 120:
                    cv2.drawContours(filled, [c], -1, 255, -1)
            clean = filled
        return clean, norm_bgr


class _ClassicalRectifiedDetector:
    """Classical detector operating in scale-uniform rectified belt space."""

    def __init__(self, geometry: BeltGeometry, config: DetectorConfig) -> None:
        self.geometry = geometry
        self.config = config
        self.bg_engine = _SelectiveBgEngine(config)
        self._adaptive_single_area_cm2: float = float(config.typical_single_area_cm2)
        self._last_fg_mask_rect = np.zeros((geometry.rect_height_px, geometry.rect_width_px), dtype=np.uint8)

    def reset(self) -> None:
        self.bg_engine.reset()
        self._adaptive_single_area_cm2 = float(self.config.typical_single_area_cm2)
        self._last_fg_mask_rect.fill(0)

    def _rect_box_to_img_poly_and_box(
        self, rx1: float, ry1: float, rx2: float, ry2: float
    ) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        corners_rect = np.array(
            [[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        corners_img = cv2.perspectiveTransform(corners_rect, self.geometry.H_rect_to_img).reshape(4, 2)
        return corners_img, (
            float(np.min(corners_img[:, 0])),
            float(np.min(corners_img[:, 1])),
            float(np.max(corners_img[:, 0])),
            float(np.max(corners_img[:, 1])),
        )

    def detect(
        self,
        rect_bgr: np.ndarray,
        freeze_bg: bool = False,
        protected_rect_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[list[Detection], np.ndarray]:
        clean, norm_bgr = self.bg_engine.extract_foreground(
            rect_bgr, freeze_bg=freeze_bg, protected_boxes=protected_rect_boxes
        )
        self._last_fg_mask_rect = clean
        if self.bg_engine._frame_count < min(5, self.config.warmup_frames):
            return [], clean

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
        px_per_cm = 0.5 * (self.geometry.px_per_cm_x + self.geometry.px_per_cm_y)
        px_area_cm2 = 1.0 / (self.geometry.px_per_cm_x * self.geometry.px_per_cm_y)
        h_rect, w_rect = clean.shape

        detections: list[Detection] = []
        for label_id in range(1, num_labels):
            x, y, w, h, area_px = [int(v) for v in stats[label_id]]
            area_cm2 = float(area_px) * px_area_cm2
            if area_cm2 < self.config.min_object_area_cm2 or area_cm2 > self.config.max_object_area_cm2 * 4.0:
                continue

            pad = 2
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w_rect, x + w + pad), min(h_rect, y + h + pad)
            comp_mask = ((labels[y0:y1, x0:x1] == label_id).astype(np.uint8)) * 255
            comp_bgr = norm_bgr[y0:y1, x0:x1]

            contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            solidity = 1.0
            if contours:
                c = max(contours, key=cv2.contourArea)
                hull_area = cv2.contourArea(cv2.convexHull(c))
                if hull_area > 1.0:
                    solidity = float(cv2.contourArea(c)) / float(hull_area)

            aspect = max(w / max(1.0, float(h)), h / max(1.0, float(w)))
            ref_area = self._adaptive_single_area_cm2
            guide_pts = _collect_guide_points(protected_rect_boxes, x0, y0, x1, y1)
            should_split = self.config.split_touching_objects and (
                len(guide_pts) >= 2
                or area_cm2 > ref_area * self.config.watershed_area_trigger_ratio
                or (area_cm2 > ref_area * 1.15 and (solidity < 0.82 or aspect > 1.72))
            )

            if not should_split and solidity >= 0.88 and aspect <= 1.55 and x > 2 and (x + w) < (w_rect - 2):
                if 0.45 * ref_area <= area_cm2 <= 1.55 * ref_area:
                    self._adaptive_single_area_cm2 = 0.92 * self._adaptive_single_area_cm2 + 0.08 * area_cm2

            min_child = max(self.config.min_object_area_cm2 * 0.85, self._adaptive_single_area_cm2 * 0.38)
            sub_masks = (
                split_touching_component(
                    comp_mask,
                    comp_bgr,
                    px_per_cm=px_per_cm,
                    px_area_cm2=px_area_cm2,
                    min_peak_dist_cm=self.config.watershed_min_peak_dist_cm,
                    min_child_cm2=min_child,
                    guide_points_local=guide_pts,
                )
                if should_split
                else [comp_mask]
            )

            for sm in sub_masks:
                ys, xs = np.nonzero(sm)
                if len(xs) == 0:
                    continue
                sx1 = float(x0 + int(xs.min()))
                sy1 = float(y0 + int(ys.min()))
                sx2 = float(x0 + int(xs.max()) + 1)
                sy2 = float(y0 + int(ys.max()) + 1)
                sub_area_cm2 = float(len(xs)) * px_area_cm2
                if sub_area_cm2 < self.config.min_object_area_cm2 or sub_area_cm2 > self.config.max_object_area_cm2:
                    continue

                cx_rect = float(x0) + float(xs.mean())
                cy_rect = float(y0) + float(ys.mean())
                world_x = cx_rect / self.geometry.px_per_cm_x
                world_y = cy_rect / self.geometry.px_per_cm_y

                poly_img, bbox_img = self._rect_box_to_img_poly_and_box(sx1, sy1, sx2, sy2)
                detections.append(
                    Detection(
                        bbox_img=bbox_img,
                        bbox_rect=(sx1, sy1, sx2, sy2),
                        polygon_img=poly_img,
                        world_xy_cm=(world_x, world_y),
                        area_cm2=sub_area_cm2,
                        confidence=min(0.98, 0.72 + 0.15 * min(1.0, sub_area_cm2 / self.config.typical_single_area_cm2)),
                        class_name="item",
                        source="classical_rectified",
                    )
                )

        return detections, clean


class _CameraRoiClassicalDetector:
    """Classical detector operating in perspective camera ROI (ideal for tall 3D boxes/bottles)."""

    def __init__(self, geometry: BeltGeometry, config: DetectorConfig) -> None:
        self.geometry = geometry
        self.config = config
        self.bg_engine = _SelectiveBgEngine(config)

        xs = geometry.img_quad[:, 0]
        ys = geometry.img_quad[:, 1]
        quad_h = float(ys.max() - ys.min())
        expand_top = int(round(quad_h * config.roi_vertical_expand_ratio))
        self.crop_x1 = max(0, int(np.floor(xs.min())) - 12)
        self.crop_y1 = max(0, int(np.floor(ys.min())) - expand_top)
        self.crop_x2 = min(geometry.frame_width, int(np.ceil(xs.max())) + 12)
        self.crop_y2 = min(geometry.frame_height, int(np.ceil(ys.max())) + 12)

        mid_img = np.array(
            [
                [0.5 * (self.crop_x1 + self.crop_x2), 0.5 * (ys.min() + ys.max())],
                [0.5 * (self.crop_x1 + self.crop_x2) + 40.0, 0.5 * (ys.min() + ys.max())],
            ],
            dtype=np.float32,
        )
        mid_w = geometry.img_to_world(mid_img)
        cm_40 = max(1.0, float(np.linalg.norm(mid_w[1] - mid_w[0])))
        self.approx_px_per_cm = 40.0 / cm_40
        dilated_roi = cv2.dilate(geometry.roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        self._roi_crop_mask_full = dilated_roi[self.crop_y1 : self.crop_y2, self.crop_x1 : self.crop_x2]
        self._roi_crop_scaled: np.ndarray | None = None
        self._roi_crop_scaled_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self.bg_engine.reset()

    def detect(
        self,
        frame_bgr: np.ndarray,
        freeze_bg: bool = False,
        protected_img_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[list[Detection], np.ndarray]:
        crop_full = frame_bgr[self.crop_y1 : self.crop_y2, self.crop_x1 : self.crop_x2]
        full_h, full_w = crop_full.shape[:2]
        max_side = max(full_h, full_w)
        if max_side > self.config.camera_roi_max_dim:
            det_scale = float(self.config.camera_roi_max_dim) / float(max_side)
            crop = cv2.resize(
                crop_full,
                (max(32, int(round(full_w * det_scale))), max(32, int(round(full_h * det_scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            det_scale = 1.0
            crop = crop_full
        inv_scale = 1.0 / det_scale

        local_protect = None
        if protected_img_boxes:
            local_protect = [
                (
                    (b[0] - self.crop_x1) * det_scale,
                    (b[1] - self.crop_y1) * det_scale,
                    (b[2] - self.crop_x1) * det_scale,
                    (b[3] - self.crop_y1) * det_scale,
                )
                for b in protected_img_boxes
            ]

        clean, norm_crop = self.bg_engine.extract_foreground(
            crop, freeze_bg=freeze_bg, protected_boxes=local_protect
        )
        if self.bg_engine._frame_count < min(5, self.config.warmup_frames):
            return [], np.zeros((self.geometry.rect_height_px, self.geometry.rect_width_px), dtype=np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
        ch, cw = clean.shape
        if self._roi_crop_scaled is None or self._roi_crop_scaled_shape != (ch, cw):
            self._roi_crop_scaled = cv2.resize(
                self._roi_crop_mask_full, (cw, ch), interpolation=cv2.INTER_NEAREST
            )
            self._roi_crop_scaled_shape = (ch, cw)
        roi_crop = self._roi_crop_scaled
        scaled_px_per_cm = self.approx_px_per_cm * det_scale
        px_area_cm2 = 1.0 / max(1e-3, scaled_px_per_cm * scaled_px_per_cm)
        fg_img_full = np.zeros((self.geometry.frame_height, self.geometry.frame_width), dtype=np.uint8)

        detections: list[Detection] = []
        for label_id in range(1, num_labels):
            x, y, w, h, area_px = [int(v) for v in stats[label_id]]
            area_approx_cm2 = float(area_px) * px_area_cm2
            if area_approx_cm2 < self.config.min_object_area_cm2:
                continue

            pad = 2
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(cw, x + w + pad), min(ch, y + h + pad)
            comp_local = labels[y0:y1, x0:x1] == label_id
            roi_local = roi_crop[y0:y1, x0:x1] > 0
            if int(np.count_nonzero(comp_local & roi_local)) < max(16, int(0.12 * area_px)):
                continue
            comp_mask = (comp_local.astype(np.uint8)) * 255
            comp_bgr = norm_crop[y0:y1, x0:x1]

            aspect = max(w / max(1.0, float(h)), h / max(1.0, float(w)))
            guide_pts = _collect_guide_points(local_protect, x0, y0, x1, y1)
            should_split = self.config.split_touching_objects and (
                len(guide_pts) >= 2
                or area_approx_cm2 > self.config.typical_single_area_cm2 * self.config.watershed_area_trigger_ratio
                or (area_approx_cm2 > self.config.typical_single_area_cm2 * 1.15 and aspect > 1.75)
            )
            sub_masks = (
                split_touching_component(
                    comp_mask,
                    comp_bgr,
                    px_per_cm=scaled_px_per_cm,
                    px_area_cm2=px_area_cm2,
                    min_peak_dist_cm=self.config.watershed_min_peak_dist_cm,
                    min_child_cm2=self.config.min_object_area_cm2,
                    guide_points_local=guide_pts,
                )
                if should_split
                else [comp_mask]
            )

            for sm in sub_masks:
                ys, xs = np.nonzero(sm)
                if len(xs) == 0:
                    continue
                # Ensure physical base band of 3D item touches the calibrated conveyor ROI (filters background blur)
                y_bot_thresh = float(ys.min()) + 0.65 * max(1.0, float(ys.max() - ys.min()))
                bot_sel = ys >= y_bot_thresh
                bot_px = int(np.count_nonzero(bot_sel))
                if bot_px > 0 and int(np.count_nonzero(roi_local[ys[bot_sel], xs[bot_sel]])) < max(3, int(0.15 * bot_px)):
                    continue
                bx1 = float(self.crop_x1 + (x0 + int(xs.min())) * inv_scale)
                by1 = float(self.crop_y1 + (y0 + int(ys.min())) * inv_scale)
                bx2 = float(self.crop_x1 + (x0 + int(xs.max()) + 1) * inv_scale)
                by2 = float(self.crop_y1 + (y0 + int(ys.max()) + 1) * inv_scale)

                world_x, world_y = self.geometry.mask_to_belt_anchor_world(
                    sm,
                    roi_origin_x=float(self.crop_x1 + x0 * inv_scale),
                    roi_origin_y=float(self.crop_y1 + y0 * inv_scale),
                    inv_scale=inv_scale,
                    fallback_bbox_img=(bx1, by1, bx2, by2),
                )
                y_near_pad = max(20.0, 0.45 * self.geometry.belt_width_cm)
                if not (
                    -12.0 <= world_x <= self.geometry.belt_length_cm + 12.0
                    and -10.0 <= world_y <= self.geometry.belt_width_cm + y_near_pad
                ):
                    continue

                area_cm2 = float(len(xs)) * px_area_cm2
                if area_cm2 < self.config.min_object_area_cm2 or area_cm2 > self.config.max_object_area_cm2 * 2.5:
                    continue

                cv2.rectangle(
                    fg_img_full,
                    (max(0, int(bx1)), max(0, int(by1))),
                    (min(self.geometry.frame_width - 1, int(bx2)), min(self.geometry.frame_height - 1, int(by2))),
                    255,
                    -1,
                )
                detections.append(
                    Detection(
                        bbox_img=(bx1, by1, bx2, by2),
                        bbox_rect=None,
                        polygon_img=None,
                        world_xy_cm=(world_x, world_y),
                        area_cm2=area_cm2,
                        confidence=0.86,
                        class_name="item",
                        source="classical_camera_roi",
                    )
                )

        rect_mask = self.geometry.warp_mask_to_rectified(fg_img_full)
        return detections, rect_mask


class _OnnxEdgeDetector:
    """Lightweight ONNX Runtime detector (supports YOLOv8n/YOLO11n style exports on CPU)."""

    def __init__(self, geometry: BeltGeometry, config: DetectorConfig) -> None:
        import onnxruntime as ort

        model_path = Path(config.onnx_model_path or "")
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        self.geometry = geometry
        self.config = config
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_h = int(shape[2])
            self.input_w = int(shape[3])
        else:
            self.input_h = config.onnx_input_size
            self.input_w = config.onnx_input_size

        xs = geometry.img_quad[:, 0]
        ys = geometry.img_quad[:, 1]
        pad = 24
        self.crop_x1 = max(0, int(np.floor(xs.min())) - pad)
        self.crop_y1 = max(0, int(np.floor(ys.min())) - pad)
        self.crop_x2 = min(geometry.frame_width, int(np.ceil(xs.max())) + pad)
        self.crop_y2 = min(geometry.frame_height, int(np.ceil(ys.max())) + pad)

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        ih, iw = img.shape[:2]
        scale = min(self.input_w / max(1, iw), self.input_h / max(1, ih))
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        dx = (self.input_w - nw) * 0.5
        dy = (self.input_h - nh) * 0.5
        top, left = int(round(dy)), int(round(dx))
        canvas[top : top + nh, left : left + nw] = resized
        return canvas, scale, float(left), float(top)

    def detect(self, frame_bgr: np.ndarray) -> tuple[list[Detection], np.ndarray]:
        crop = frame_bgr[self.crop_y1 : self.crop_y2, self.crop_x1 : self.crop_x2]
        canvas, scale, pad_x, pad_y = self._letterbox(crop)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        pred = np.asarray(outputs[0])
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim == 2 and pred.shape[1] != 6 and pred.shape[0] < pred.shape[1] and pred.shape[1] >= 100:
            pred = pred.T

        if pred.ndim != 2 or pred.shape[0] == 0 or pred.shape[1] < 5:
            return [], np.zeros((self.geometry.rect_height_px, self.geometry.rect_width_px), dtype=np.uint8)

        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        class_ids: list[int] = []

        if pred.shape[1] == 6:
            for row in pred:
                conf = float(row[4])
                if conf < self.config.onnx_conf_threshold:
                    continue
                x1, y1, x2, y2 = [float(v) for v in row[:4]]
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(conf)
                class_ids.append(int(row[5]))
            indices = list(range(len(boxes_xywh)))
        else:
            cls_scores = pred[:, 4:]
            best_cls = np.argmax(cls_scores, axis=1)
            best_conf = cls_scores[np.arange(len(pred)), best_cls]
            keep = best_conf >= self.config.onnx_conf_threshold
            for row, conf, cid in zip(pred[keep], best_conf[keep], best_cls[keep]):
                cx, cy, w, h = [float(v) for v in row[:4]]
                boxes_xywh.append([cx - 0.5 * w, cy - 0.5 * h, w, h])
                scores.append(float(conf))
                class_ids.append(int(cid))
            nms_idx = cv2.dnn.NMSBoxes(
                boxes_xywh,
                scores,
                self.config.onnx_conf_threshold,
                self.config.onnx_nms_iou,
            )
            indices = [int(i) for i in np.asarray(nms_idx).reshape(-1)] if len(nms_idx) else []

        fg_mask_img = np.zeros((self.geometry.frame_height, self.geometry.frame_width), dtype=np.uint8)
        detections: list[Detection] = []
        for i in indices:
            bx, by, bw, bh = boxes_xywh[i]
            x1 = (bx - pad_x) / scale + self.crop_x1
            y1 = (by - pad_y) / scale + self.crop_y1
            x2 = (bx + bw - pad_x) / scale + self.crop_x1
            y2 = (by + bh - pad_y) / scale + self.crop_y1
            ax = 0.5 * (x1 + x2)
            ay = y1 + self.geometry.anchor_y_ratio * (y2 - y1)
            if not self.geometry.contains_point(ax, ay):
                continue

            world_xy = self.geometry.box_to_belt_anchor_world((x1, y1, x2, y2))
            area_cm2 = self.geometry.estimate_box_area_cm2((x1, y1, x2, y2))
            if area_cm2 < self.config.min_object_area_cm2 or area_cm2 > self.config.max_object_area_cm2:
                continue

            cv2.rectangle(
                fg_mask_img,
                (max(0, int(x1)), max(0, int(y1))),
                (min(self.geometry.frame_width - 1, int(x2)), min(self.geometry.frame_height - 1, int(y2))),
                255,
                -1,
            )
            detections.append(
                Detection(
                    bbox_img=(x1, y1, x2, y2),
                    bbox_rect=None,
                    polygon_img=None,
                    world_xy_cm=world_xy,
                    area_cm2=area_cm2,
                    confidence=scores[i],
                    class_name=(
                        self.config.onnx_class_names[class_ids[i]]
                        if 0 <= class_ids[i] < len(self.config.onnx_class_names)
                        else f"sku_{class_ids[i]}"
                    ),
                    source="onnx",
                )
            )

        rect_mask = self.geometry.warp_mask_to_rectified(fg_mask_img)
        return detections, rect_mask


class ConveyorObjectDetector:
    """Unified detector facade supporting Classical CV (rectified/camera_roi) and lightweight ONNX models."""

    def __init__(self, geometry: BeltGeometry, config: DetectorConfig) -> None:
        self.geometry = geometry
        self.config = config
        self.classical_rect = _ClassicalRectifiedDetector(geometry, config)
        self.classical_cam = _CameraRoiClassicalDetector(geometry, config)
        self.onnx: _OnnxEdgeDetector | None = None
        self.active_mode = "classical"
        self.status_message = f"Classical selective-BG + watershed ({config.detect_space}) active"

        if config.mode == "onnx":
            try:
                self.onnx = _OnnxEdgeDetector(geometry, config)
                self.active_mode = "onnx"
                self.status_message = f"ONNX edge detector loaded: {config.onnx_model_path}"
            except Exception as exc:
                self.active_mode = "classical"
                self.status_message = f"ONNX unavailable ({exc}); running Classical CV engine"

    def reset(self) -> None:
        self.classical_rect.reset()
        self.classical_cam.reset()

    def detect(
        self,
        frame_bgr: np.ndarray,
        rect_bgr: np.ndarray,
        freeze_bg: bool = False,
        protected_rect_boxes: list[tuple[float, float, float, float]] | None = None,
        protected_img_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[list[Detection], np.ndarray]:
        if self.active_mode == "onnx" and self.onnx is not None:
            return self.onnx.detect(frame_bgr)
        if self.config.detect_space == "camera_roi":
            return self.classical_cam.detect(
                frame_bgr, freeze_bg=freeze_bg, protected_img_boxes=protected_img_boxes
            )
        return self.classical_rect.detect(
            rect_bgr, freeze_bg=freeze_bg, protected_rect_boxes=protected_rect_boxes
        )
