"""Configuration models and persistence for Task 1 Conveyor Monitor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class BeltCalibrationConfig(BaseModel):
    """Defines the conveyor ROI quadrilateral, real-world dimensions, and flow axis."""

    # 4 corner points [x, y] in reference image pixel coordinates (or normalized 0..1 if normalized=True)
    belt_quad: list[list[float]] = Field(
        default_factory=lambda: [[140.0, 220.0], [860.0, 190.0], [920.0, 420.0], [80.0, 450.0]]
    )
    normalized_coords: bool = False
    direction: Literal["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top", "custom"] = "left_to_right"
    belt_length_cm: float = Field(default=180.0, gt=5.0)
    belt_width_cm: float = Field(default=60.0, gt=5.0)
    counting_line_ratio: float = Field(default=0.65, ge=0.1, le=0.9)
    rectified_width_px: int = Field(default=480, ge=160, le=1280)
    anchor_y_ratio: float = Field(default=0.72, ge=0.1, le=1.0)
    anchor_mode: Literal["bottom_contact", "fixed_ratio"] = "bottom_contact"

    @field_validator("belt_quad")
    @classmethod
    def validate_quad(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 4 or any(len(pt) != 2 for pt in value):
            raise ValueError("belt_quad must contain exactly 4 [x, y] points")
        return value


class DetectorConfig(BaseModel):
    """Settings for object detection (Classical CV or lightweight ONNX edge detector)."""

    mode: Literal["classical", "onnx"] = "classical"
    detect_space: Literal["rectified", "camera_roi"] = "rectified"
    min_object_area_cm2: float = Field(default=28.0, gt=1.0)
    max_object_area_cm2: float = Field(default=2500.0, gt=10.0)
    typical_single_area_cm2: float = Field(default=170.0, gt=4.0)
    split_touching_objects: bool = True
    watershed_area_trigger_ratio: float = Field(default=1.45, ge=1.05, le=3.5)
    watershed_min_peak_dist_cm: float = Field(default=4.5, gt=0.5)
    shadow_suppression: bool = True
    illumination_normalization: bool = True
    mog2_var_threshold: float = Field(default=26.0, ge=8.0, le=100.0)
    mog2_history: int = Field(default=350, ge=30, le=2000)
    slow_freeze_speed_cm_s: float = Field(default=8.0, ge=0.0, le=50.0)
    warmup_frames: int = Field(default=15, ge=0, le=300)
    roi_vertical_expand_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    # Optional lightweight ONNX detector settings (e.g., YOLOv8n / YOLO11n exported to ONNX)
    onnx_model_path: str | None = None
    onnx_input_size: int = Field(default=416, ge=160, le=640)
    onnx_conf_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    onnx_nms_iou: float = Field(default=0.45, ge=0.1, le=0.9)
    onnx_class_names: list[str] = Field(default_factory=list)
    camera_roi_max_dim: int = Field(default=420, ge=200, le=960)


class BeltSpeedConfig(BaseModel):
    """Settings for independent belt-surface optical flow & phase correlation."""

    ema_alpha: float = Field(default=0.30, ge=0.05, le=0.95)
    deadband_cm_s: float = Field(default=1.2, ge=0.0, le=15.0)
    max_realistic_speed_cm_s: float = Field(default=300.0, gt=10.0)
    object_dilation_px: int = Field(default=12, ge=0, le=60)
    min_features: int = Field(default=12, ge=4, le=300)
    max_features: int = Field(default=140, ge=20, le=500)
    use_phase_correlation_fallback: bool = True
    allow_reverse: bool = False
    edge_strip_fallback: bool = True
    edge_strip_ratio: float = Field(default=0.14, ge=0.05, le=0.30)


class TrackerConfig(BaseModel):
    """Settings for Kalman tracking, counting gate, and jam alerts."""

    max_disappeared_frames: int = Field(default=12, ge=1, le=120)
    max_match_distance_cm: float = Field(default=24.0, gt=2.0)
    min_hits_to_count: int = Field(default=3, ge=1, le=30)
    speed_ema_alpha: float = Field(default=0.35, ge=0.05, le=0.95)
    stationary_deadband_cm_s: float = Field(default=1.2, ge=0.0, le=15.0)
    jam_belt_min_speed_cm_s: float = Field(default=6.0, ge=1.0)
    jam_speed_ratio_threshold: float = Field(default=0.30, ge=0.05, le=0.9)
    jam_min_duration_s: float = Field(default=1.5, ge=0.2, le=30.0)


class ConveyorMonitorConfig(BaseModel):
    """Top-level configuration for the Guardex Conveyor Monitor."""

    line_name: str = "Packaging Line A"
    source: str = "sample_data/demo_cctv_conveyor.mp4"
    target_fps: float = Field(default=20.0, gt=1.0, le=120.0)
    process_width: int = Field(default=960, ge=320, le=1920)
    db_path: str = "outputs/guardex_telemetry.sqlite3"
    api_key: str | None = None
    calibration: BeltCalibrationConfig = Field(default_factory=BeltCalibrationConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    belt_speed: BeltSpeedConfig = Field(default_factory=BeltSpeedConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)


def load_config(path: str | Path | None = None) -> ConveyorMonitorConfig:
    """Load config from JSON file if provided, otherwise return defaults."""
    if path is None:
        return ConveyorMonitorConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        return ConveyorMonitorConfig()
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return ConveyorMonitorConfig.model_validate(data)


def save_config(config: ConveyorMonitorConfig, path: str | Path) -> Path:
    """Persist configuration cleanly to JSON."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    return cfg_path
