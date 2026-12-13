"""FastAPI Edge Server & Guardex Digital Supervisor Dashboard for Task 1."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
import threading
import time
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

TASK1_ROOT = Path(__file__).resolve().parent
if __package__:
    from .src.config import BeltCalibrationConfig, ConveyorMonitorConfig, load_config, save_config
    from .src.pipeline import GuardexConveyorMonitor
    from .src.synthetic_cctv import generate_cctv_conveyor_video
else:
    if str(TASK1_ROOT) not in sys.path:
        sys.path.insert(0, str(TASK1_ROOT))
    from src.config import BeltCalibrationConfig, ConveyorMonitorConfig, load_config, save_config
    from src.pipeline import GuardexConveyorMonitor
    from src.synthetic_cctv import generate_cctv_conveyor_video


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == TASK1_ROOT.name:
        return (TASK1_ROOT.parent / p).resolve()
    cwd_cand = (Path.cwd() / p).resolve()
    if cwd_cand.exists():
        return cwd_cand
    return (TASK1_ROOT / p).resolve()


class CalibrationPayload(BaseModel):
    belt_quad: list[list[float]]
    normalized_coords: bool = True
    direction: Literal["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top", "custom"] = "left_to_right"
    belt_length_cm: float = Field(gt=5.0)
    belt_width_cm: float = Field(gt=5.0)
    counting_line_ratio: float = Field(ge=0.1, le=0.9)


class SourcePayload(BaseModel):
    source: str
    loop: bool = True
    detector_mode: Literal["classical", "onnx"] | None = None
    detect_space: Literal["rectified", "camera_roi"] | None = None
    onnx_model_path: str | None = None


class ConveyorStreamService:
    """Background video processing worker feeding MJPEG & live telemetry endpoints."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config: ConveyorMonitorConfig = load_config(config_path)
        runtime_cfg = self.config.model_copy(deep=True)
        runtime_cfg.db_path = str(_resolve_path(self.config.db_path))
        self.monitor = GuardexConveyorMonitor(runtime_cfg, enable_telemetry_db=True)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.loop_video = True
        self.paused = False
        self.camera_connected = True
        self.reconnect_count = 0

        self._latest_annotated_jpeg: bytes | None = None
        self._latest_raw_jpeg: bytes | None = None
        self._latest_metrics: dict = {
            "frame_index": 0,
            "timestamp_s": 0.0,
            "processing_fps": 0.0,
            "line_status": "STARTING",
            "total_count": 0,
            "items_per_minute": 0.0,
            "belt_speed_cm_s": 0.0,
            "belt_speed_m_s": 0.0,
            "belt_confidence": 0.0,
            "belt_method": "warmup",
            "active_objects": [],
            "detector_mode": self.config.detector.mode,
            "detect_space": self.config.detector.detect_space,
            "detector_status": "Initializing...",
            "camera_connected": True,
            "reconnect_count": 0,
            "source": self.config.source,
            "paused": False,
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._ensure_default_demo()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self.monitor.telemetry is not None:
            self.monitor.telemetry.close()

    def _ensure_default_demo(self) -> None:
        if self.config.source == "sample_data/demo_cctv_conveyor.mp4":
            demo_path = _resolve_path(self.config.source)
            if not demo_path.exists():
                generate_cctv_conveyor_video(demo_path, self.config.calibration)

    def _open_capture(self) -> tuple[cv2.VideoCapture, bool, float]:
        src = self.config.source.strip()
        is_live = False
        if src.isdigit():
            cap = cv2.VideoCapture(int(src))
            is_live = True
        elif src.startswith(("rtsp://", "http://", "https://")):
            cap = cv2.VideoCapture(src)
            is_live = True
        else:
            p = _resolve_path(src)
            if not p.exists() and src == "sample_data/demo_cctv_conveyor.mp4":
                generate_cctv_conveyor_video(p, self.config.calibration)
            cap = cv2.VideoCapture(str(p))

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0 or fps > 120.0:
            fps = self.config.target_fps
        return cap, is_live, float(fps)

    def _run_loop(self) -> None:
        cap, is_live, src_fps = self._open_capture()
        frame_period = 1.0 / max(1.0, src_fps)
        sim_idx = 0
        fail_streak = 0
        backoff_s = 0.5

        while not self._stop_event.is_set():
            if self.paused:
                time.sleep(0.05)
                continue

            if not cap.isOpened():
                self.camera_connected = False
                if is_live:
                    self.reconnect_count += 1
                time.sleep(backoff_s)
                backoff_s = min(5.0, backoff_s * 1.5)
                cap, is_live, src_fps = self._open_capture()
                frame_period = 1.0 / max(1.0, src_fps)
                continue

            t_frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if not is_live and self.loop_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.monitor.reset_pipeline(self._runtime_config())
                    if self.monitor.telemetry is not None:
                        self.monitor.telemetry.clear_session()
                    sim_idx = 0
                    continue
                fail_streak += 1
                if is_live and fail_streak >= 8:
                    self.camera_connected = False
                    self.reconnect_count += 1
                    if self.monitor.telemetry is not None:
                        self.monitor.telemetry.record_alert(
                            "CAMERA_RECONNECTING",
                            "warning",
                            f"Live stream dropped; attempting reconnect #{self.reconnect_count}",
                        )
                    cap.release()
                    time.sleep(backoff_s)
                    backoff_s = min(5.0, backoff_s * 1.5)
                    cap, is_live, src_fps = self._open_capture()
                    fail_streak = 0
                    continue
                time.sleep(0.1)
                continue

            if not self.camera_connected and is_live:
                self.camera_connected = True
                backoff_s = 0.5
                if self.monitor.telemetry is not None:
                    self.monitor.telemetry.record_alert(
                        "CAMERA_RECOVERED",
                        "info",
                        f"Live stream reconnected cleanly after {self.reconnect_count} attempt(s)",
                    )
            fail_streak = 0
            self.camera_connected = True

            sim_idx += 1
            dt_step = None if is_live else frame_period
            sim_t = None if is_live else (sim_idx * frame_period)

            with self._lock:
                raw_resized = self.monitor._resize_frame(frame)
                annotated, metrics, _trk, _belt = self.monitor.process_frame(
                    frame, dt=dt_step, sim_time_s=sim_t
                )

                ok_ann, buf_ann = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                ok_raw, buf_raw = cv2.imencode(".jpg", raw_resized, [cv2.IMWRITE_JPEG_QUALITY, 86])
                if ok_ann:
                    self._latest_annotated_jpeg = buf_ann.tobytes()
                if ok_raw:
                    self._latest_raw_jpeg = buf_raw.tobytes()

                self._latest_metrics = {
                    "frame_index": metrics.frame_index,
                    "timestamp_s": metrics.timestamp_s,
                    "processing_fps": metrics.processing_fps,
                    "line_status": metrics.line_status,
                    "total_count": metrics.total_count,
                    "items_per_minute": metrics.items_per_minute,
                    "belt_speed_cm_s": metrics.belt_speed_cm_s,
                    "belt_speed_m_s": metrics.belt_speed_m_s,
                    "belt_confidence": metrics.belt_confidence,
                    "belt_method": metrics.belt_method,
                    "active_objects": metrics.active_objects,
                    "detector_mode": metrics.detector_mode,
                    "detect_space": self.config.detector.detect_space,
                    "detector_status": self.monitor.detector.status_message if self.monitor.detector else "",
                    "camera_connected": self.camera_connected,
                    "reconnect_count": self.reconnect_count,
                    "source": self.config.source,
                    "paused": self.paused,
                }

            # Pace file playback near real-time CCTV rate so live speed gauges read smoothly
            if not is_live:
                spent = time.perf_counter() - t_frame_start
                sleep_s = frame_period - spent
                if sleep_s > 0.002:
                    time.sleep(sleep_s)

        cap.release()

    def _runtime_config(self) -> ConveyorMonitorConfig:
        cfg = self.config.model_copy(deep=True)
        cfg.db_path = str(_resolve_path(self.config.db_path))
        return cfg

    def switch_source(self, payload: SourcePayload) -> None:
        with self._lock:
            self.config.source = payload.source
            self.loop_video = payload.loop
            if payload.detector_mode is not None:
                self.config.detector.mode = payload.detector_mode
            if payload.detect_space is not None:
                self.config.detector.detect_space = payload.detect_space
            if payload.onnx_model_path is not None:
                self.config.detector.onnx_model_path = payload.onnx_model_path
            save_config(self.config, self.config_path)
            self.monitor.reset_pipeline(self._runtime_config())
            if self.monitor.telemetry is not None:
                self.monitor.telemetry.clear_session()

        # Restart worker cleanly so new VideoCapture opens immediately
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def apply_calibration(self, payload: CalibrationPayload) -> None:
        with self._lock:
            self.config.calibration = BeltCalibrationConfig(
                belt_quad=payload.belt_quad,
                normalized_coords=payload.normalized_coords,
                direction=payload.direction,
                belt_length_cm=payload.belt_length_cm,
                belt_width_cm=payload.belt_width_cm,
                counting_line_ratio=payload.counting_line_ratio,
                rectified_width_px=self.config.calibration.rectified_width_px,
                anchor_y_ratio=self.config.calibration.anchor_y_ratio,
            )
            save_config(self.config, self.config_path)
            self.monitor.reset_pipeline(self._runtime_config())

    def reset_shift(self) -> None:
        with self._lock:
            self.monitor.reset_pipeline(self._runtime_config())
            if self.monitor.telemetry is not None:
                self.monitor.telemetry.clear_session()

    def get_snapshot(self, raw: bool = True) -> bytes | None:
        with self._lock:
            return self._latest_raw_jpeg if raw else self._latest_annotated_jpeg

    def get_metrics(self) -> dict:
        with self._lock:
            payload = dict(self._latest_metrics)
            payload["paused"] = self.paused
            payload["calibration"] = self.config.calibration.model_dump()
            if self.monitor.telemetry is not None:
                payload["alerts"] = self.monitor.telemetry.get_recent_alerts(15)
                payload["recent_passed"] = self.monitor.telemetry.get_recent_objects(20)
            else:
                payload["alerts"] = []
                payload["recent_passed"] = []
            return payload


def create_app(config_path: Path | None = None) -> FastAPI:
    cfg_p = config_path or (TASK1_ROOT / "config.json")
    service = ConveyorStreamService(cfg_p)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.start()
        try:
            yield
        finally:
            service.stop()

    app = FastAPI(title="Guardex Conveyor Monitor (Task 1)", lifespan=lifespan)
    app.state.service = service

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = os.environ.get("GUARDEX_API_KEY") or service.config.api_key
        if expected and x_api_key != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        html_path = TASK1_ROOT / "web" / "index.html"
        return html_path.read_text(encoding="utf-8")

    @app.get("/api/stream")
    def mjpeg_stream():
        def frame_gen():
            while True:
                jpg = service.get_snapshot(raw=False)
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
                time.sleep(0.04)

        return StreamingResponse(frame_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/snapshot")
    def snapshot(raw: bool = True):
        jpg = service.get_snapshot(raw=raw)
        if jpg is None:
            raise HTTPException(status_code=503, detail="Frame not ready yet")
        return Response(content=jpg, media_type="image/jpeg")

    @app.get("/api/metrics")
    def metrics():
        return service.get_metrics()

    @app.post("/api/calibration", dependencies=[Depends(require_api_key)])
    def update_calibration(payload: CalibrationPayload):
        service.apply_calibration(payload)
        return {"ok": True, "calibration": service.config.calibration.model_dump()}

    @app.post("/api/source", dependencies=[Depends(require_api_key)])
    def update_source(payload: SourcePayload):
        service.switch_source(payload)
        return {"ok": True, "source": service.config.source, "detector_mode": service.config.detector.mode}

    @app.post("/api/upload_video", dependencies=[Depends(require_api_key)])
    async def upload_video(file: UploadFile = File(...)):
        upload_dir = TASK1_ROOT / "outputs" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename or "uploaded_conveyor.mp4").name
        dest = upload_dir / safe_name
        content = await file.read()
        dest.write_bytes(content)
        service.switch_source(SourcePayload(source=str(dest), loop=True))
        return {"ok": True, "saved_path": str(dest)}

    @app.post("/api/control/pause", dependencies=[Depends(require_api_key)])
    def toggle_pause():
        service.paused = not service.paused
        return {"ok": True, "paused": service.paused}

    @app.post("/api/control/reset", dependencies=[Depends(require_api_key)])
    def reset_shift():
        service.reset_shift()
        return {"ok": True}

    @app.get("/api/export.csv")
    def export_csv():
        if service.monitor.telemetry is None:
            raise HTTPException(status_code=404, detail="Telemetry store disabled")
        csv_data = service.monitor.telemetry.export_objects_csv()
        return Response(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=guardex_conveyor_log.csv"},
        )

    return app


app = create_app(Path(os.getenv("GUARDEX_CONFIG", str(TASK1_ROOT / "config.json"))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Guardex Conveyor Monitor Web Dashboard (Task 1)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--config", default=os.getenv("GUARDEX_CONFIG", str(TASK1_ROOT / "config.json")))
    args = parser.parse_args()
    runtime_app = create_app(Path(args.config))
    uvicorn.run(runtime_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
