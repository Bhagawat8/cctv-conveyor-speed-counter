"""Perspective calibration and planar homography utilities for off-angle CCTV feeds."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import BeltCalibrationConfig


def _order_quad_clockwise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order 4 image points into (top_left, top_right, bottom_right, bottom_left)."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(4)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    # Fallback using angle around centroid if points collapse under extreme skew
    if len({tuple(tl), tuple(tr), tuple(br), tuple(bl)}) < 4:
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        ordered = pts[np.argsort(angles)]
        return ordered[0], ordered[1], ordered[2], ordered[3]
    return tl, tr, br, bl


def order_quad_by_direction(points: list[list[float]] | np.ndarray, direction: str) -> np.ndarray:
    """Return 4 image points ordered as [entry_far, exit_far, exit_near, entry_near]."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if direction == "custom":
        return pts
    tl, tr, br, bl = _order_quad_clockwise(pts)
    mapping = {
        "left_to_right": np.array([tl, tr, br, bl], dtype=np.float32),
        "right_to_left": np.array([br, bl, tl, tr], dtype=np.float32),
        "top_to_bottom": np.array([tr, br, bl, tl], dtype=np.float32),
        "bottom_to_top": np.array([bl, tl, tr, br], dtype=np.float32),
    }
    return mapping.get(direction, mapping["left_to_right"])


@dataclass
class BeltGeometry:
    """Precomputed planar homographies between camera image pixels, rectified belt strip, and cm."""

    frame_width: int
    frame_height: int
    belt_length_cm: float
    belt_width_cm: float
    rect_width_px: int
    rect_height_px: int
    px_per_cm_x: float
    px_per_cm_y: float
    img_quad: np.ndarray
    H_img_to_world: np.ndarray
    H_world_to_img: np.ndarray
    H_img_to_rect: np.ndarray
    H_rect_to_img: np.ndarray
    roi_mask: np.ndarray
    counting_line_x_cm: float
    counting_line_img: tuple[tuple[int, int], tuple[int, int]]
    anchor_y_ratio: float
    anchor_mode: str = "bottom_contact"

    def img_to_world(self, points: np.ndarray) -> np.ndarray:
        """Transform Nx2 image pixel points to Nx2 world (X_cm, Y_cm) on the belt plane."""
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self.H_img_to_world)
        return transformed.reshape(-1, 2)

    def world_to_img(self, points: np.ndarray) -> np.ndarray:
        """Transform Nx2 world (X_cm, Y_cm) coordinates back into image pixels."""
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self.H_world_to_img)
        return transformed.reshape(-1, 2)

    def warp_to_rectified(self, frame: np.ndarray) -> np.ndarray:
        """Warp the camera frame's belt ROI into a top-down rectangular belt view."""
        return cv2.warpPerspective(
            frame,
            self.H_img_to_rect,
            (self.rect_width_px, self.rect_height_px),
            flags=cv2.INTER_LINEAR,
        )

    def warp_mask_to_rectified(self, mask: np.ndarray) -> np.ndarray:
        """Warp a binary/uint8 mask from camera image space into the rectified belt frame."""
        return cv2.warpPerspective(
            mask,
            self.H_img_to_rect,
            (self.rect_width_px, self.rect_height_px),
            flags=cv2.INTER_NEAREST,
        )

    def box_to_belt_anchor_world(self, bbox_xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
        """Project a bounding box's belt-contact anchor point into world cm."""
        x1, y1, x2, y2 = bbox_xyxy
        ax = 0.5 * (x1 + x2)
        ay = y1 + self.anchor_y_ratio * (y2 - y1)
        world_pt = self.img_to_world(np.array([[ax, ay]], dtype=np.float32))[0]
        return float(world_pt[0]), float(world_pt[1])

    def mask_to_belt_anchor_world(
        self,
        comp_mask_local: np.ndarray,
        roi_origin_x: float,
        roi_origin_y: float,
        inv_scale: float,
        fallback_bbox_img: tuple[float, float, float, float],
    ) -> tuple[float, float]:
        """Project bottom-contact silhouette band of a 3D item mask to Z=0 belt plane to reduce height parallax."""
        if self.anchor_mode != "bottom_contact":
            return self.box_to_belt_anchor_world(fallback_bbox_img)

        ys, xs = np.nonzero(comp_mask_local)
        if len(xs) < 12:
            return self.box_to_belt_anchor_world(fallback_bbox_img)

        y_min = float(ys.min())
        y_max = float(ys.max())
        span = y_max - y_min
        if span < 4.0:
            return self.box_to_belt_anchor_world(fallback_bbox_img)

        # Lower 20% band traces where tall boxes/bottles physically contact the conveyor plane
        bottom_band = ys >= (y_min + 0.80 * span)
        bx = float(np.median(xs[bottom_band])) if np.any(bottom_band) else float(np.mean(xs))
        by = float(np.percentile(ys[bottom_band], 85)) if np.any(bottom_band) else (y_min + self.anchor_y_ratio * span)
        # Mild blend with fallback bottom-ratio keeps jagged shadow corners stable
        fx = 0.5 * (fallback_bbox_img[0] + fallback_bbox_img[2])
        fy = fallback_bbox_img[1] + self.anchor_y_ratio * (fallback_bbox_img[3] - fallback_bbox_img[1])
        ax = 0.72 * (roi_origin_x + bx * inv_scale) + 0.28 * fx
        ay = 0.72 * (roi_origin_y + by * inv_scale) + 0.28 * fy
        world_pt = self.img_to_world(np.array([[ax, ay]], dtype=np.float32))[0]
        return float(world_pt[0]), float(world_pt[1])

    def estimate_box_area_cm2(self, bbox_xyxy: tuple[float, float, float, float]) -> float:
        """Estimate physical footprint area (cm^2) of a bounding box via local Jacobian."""
        x1, y1, x2, y2 = bbox_xyxy
        corners = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.float32,
        )
        w_corners = self.img_to_world(corners)
        # Shoelace polygon area in cm^2
        xs = w_corners[:, 0]
        ys = w_corners[:, 1]
        area = 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
        return area

    def contains_point(self, x: float, y: float) -> bool:
        """Check whether an image pixel coordinate lies inside the calibrated belt quad."""
        ix = int(round(x))
        iy = int(round(y))
        if ix < 0 or iy < 0 or ix >= self.frame_width or iy >= self.frame_height:
            return False
        return bool(self.roi_mask[iy, ix] > 0)


def build_belt_geometry(
    cfg: BeltCalibrationConfig,
    frame_width: int,
    frame_height: int,
) -> BeltGeometry:
    """Build BeltGeometry from calibration config and active frame dimensions."""
    raw_quad = np.asarray(cfg.belt_quad, dtype=np.float32).reshape(4, 2)
    if cfg.normalized_coords:
        raw_quad[:, 0] *= float(frame_width)
        raw_quad[:, 1] *= float(frame_height)

    img_quad = order_quad_by_direction(raw_quad, cfg.direction)

    length_cm = float(cfg.belt_length_cm)
    width_cm = float(cfg.belt_width_cm)
    world_quad = np.array(
        [
            [0.0, 0.0],
            [length_cm, 0.0],
            [length_cm, width_cm],
            [0.0, width_cm],
        ],
        dtype=np.float32,
    )

    rect_w = int(cfg.rectified_width_px)
    aspect = max(0.15, min(1.5, width_cm / length_cm))
    rect_h = max(80, int(round(rect_w * aspect)))
    rect_quad = np.array(
        [
            [0.0, 0.0],
            [float(rect_w), 0.0],
            [float(rect_w), float(rect_h)],
            [0.0, float(rect_h)],
        ],
        dtype=np.float32,
    )

    H_img_to_world = cv2.getPerspectiveTransform(img_quad, world_quad)
    H_world_to_img = np.linalg.inv(H_img_to_world)
    H_img_to_rect = cv2.getPerspectiveTransform(img_quad, rect_quad)
    H_rect_to_img = np.linalg.inv(H_img_to_rect)

    roi_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [np.round(img_quad).astype(np.int32)], 255)

    counting_x_cm = float(cfg.counting_line_ratio) * length_cm
    line_world = np.array([[counting_x_cm, 0.0], [counting_x_cm, width_cm]], dtype=np.float32)
    line_img = cv2.perspectiveTransform(line_world.reshape(-1, 1, 2), H_world_to_img).reshape(2, 2)
    p1 = (int(round(line_img[0, 0])), int(round(line_img[0, 1])))
    p2 = (int(round(line_img[1, 0])), int(round(line_img[1, 1])))

    return BeltGeometry(
        frame_width=frame_width,
        frame_height=frame_height,
        belt_length_cm=length_cm,
        belt_width_cm=width_cm,
        rect_width_px=rect_w,
        rect_height_px=rect_h,
        px_per_cm_x=float(rect_w) / length_cm,
        px_per_cm_y=float(rect_h) / width_cm,
        img_quad=img_quad,
        H_img_to_world=H_img_to_world,
        H_world_to_img=H_world_to_img,
        H_img_to_rect=H_img_to_rect,
        H_rect_to_img=H_rect_to_img,
        roi_mask=roi_mask,
        counting_line_x_cm=counting_x_cm,
        counting_line_img=(p1, p2),
        anchor_y_ratio=cfg.anchor_y_ratio,
        anchor_mode=cfg.anchor_mode,
    )
