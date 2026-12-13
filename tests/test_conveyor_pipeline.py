"""Integration and unit tests for Guardex Conveyor Monitor (Task 1)."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from fastapi.testclient import TestClient

TASK1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK1_ROOT.parent

try:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from task1_conveyor_counter.run_server import create_app
    from task1_conveyor_counter.src.calibration import build_belt_geometry
    from task1_conveyor_counter.src.config import BeltCalibrationConfig, ConveyorMonitorConfig, load_config
    from task1_conveyor_counter.src.detector import ConveyorObjectDetector
    from task1_conveyor_counter.src.pipeline import GuardexConveyorMonitor
    from task1_conveyor_counter.src.synthetic_cctv import belt_speed_schedule_cm_s, generate_cctv_conveyor_video
except ImportError:
    if str(TASK1_ROOT) not in sys.path:
        sys.path.insert(0, str(TASK1_ROOT))
    from run_server import create_app
    from src.calibration import build_belt_geometry
    from src.config import BeltCalibrationConfig, ConveyorMonitorConfig, load_config
    from src.detector import ConveyorObjectDetector
    from src.pipeline import GuardexConveyorMonitor
    from src.synthetic_cctv import belt_speed_schedule_cm_s, generate_cctv_conveyor_video


def test_perspective_calibration_roundtrip() -> None:
    cal = BeltCalibrationConfig(
        belt_quad=[[0.15, 0.40], [0.90, 0.35], [0.95, 0.78], [0.08, 0.83]],
        normalized_coords=True,
        direction="left_to_right",
        belt_length_cm=180.0,
        belt_width_cm=60.0,
    )
    geom = build_belt_geometry(cal, 960, 540)
    world_pts = np.array([[20.0, 15.0], [90.0, 30.0], [150.0, 45.0]], dtype=np.float32)
    img_pts = geom.world_to_img(world_pts)
    recovered = geom.img_to_world(img_pts)
    assert np.allclose(world_pts, recovered, atol=1e-2)


def test_full_cctv_pipeline_accuracy(tmp_path: Path) -> None:
    cfg = load_config(TASK1_ROOT / "config.json")
    cfg.db_path = str(tmp_path / "test_telemetry.sqlite3")
    video_path = tmp_path / "test_cctv.mp4"

    gt = generate_cctv_conveyor_video(video_path, cfg.calibration, duration_s=22.0)
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened()

    monitor = GuardexConveyorMonitor(cfg, enable_telemetry_db=True)
    fps = gt["fps"]
    dt = 1.0 / fps

    belt_speeds_moving = []
    belt_speeds_stopped = []
    active_during_stop = []

    frame_idx = 0
    last_metrics = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        t_s = frame_idx * dt
        _ann, metrics, _trk, _belt = monitor.process_frame(frame, dt=dt, sim_time_s=t_s)
        last_metrics = metrics
        true_v = belt_speed_schedule_cm_s(t_s)
        if 3.0 <= t_s <= 8.0 or 15.5 <= t_s <= 20.5:
            belt_speeds_moving.append((metrics.belt_speed_cm_s, true_v))
        if 11.0 <= t_s <= 12.4:
            belt_speeds_stopped.append(metrics.belt_speed_cm_s)
            active_during_stop.append(len(metrics.active_objects))

    cap.release()
    assert monitor.telemetry is not None
    csv_text = monitor.telemetry.export_objects_csv()
    monitor.telemetry.close()

    assert last_metrics is not None
    expected = gt["expected_passed_count"]
    # Touching objects + stoppage + lighting change all handled accurately
    assert abs(last_metrics.total_count - expected) <= 1, (
        f"Expected ~{expected} passed objects, got {last_metrics.total_count}"
    )
    assert len(csv_text.splitlines()) >= last_metrics.total_count + 1

    # Belt surface speed accuracy during motion
    mean_err = np.mean([abs(est - tru) for est, tru in belt_speeds_moving])
    assert mean_err < 6.0, f"Mean belt speed error too high: {mean_err:.2f} cm/s"

    # Belt stops cleanly to ~0 and keeps stationary boxes tracked
    assert np.median(belt_speeds_stopped) < 1.5, f"Stopped belt speed did not drop: {belt_speeds_stopped}"
    assert max(active_during_stop) >= 1, "Stationary boxes disappeared during belt stoppage!"


def test_fastapi_endpoints(tmp_path: Path) -> None:
    cfg = load_config(TASK1_ROOT / "config.json")
    video_path = tmp_path / "mini_cctv.mp4"
    generate_cctv_conveyor_video(video_path, cfg.calibration, duration_s=3.0)
    cfg.source = str(video_path)
    cfg.db_path = str(tmp_path / "api_test.sqlite3")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    app = create_app(cfg_path)
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "GUARDEX EDGE" in r_home.text

        r_metrics = client.get("/api/metrics")
        assert r_metrics.status_code == 200
        data = r_metrics.json()
        assert "total_count" in data
        assert "belt_speed_cm_s" in data
        assert "active_objects" in data

        r_csv = client.get("/api/export.csv")
        assert r_csv.status_code == 200
        assert "track_id" in r_csv.text


def test_jammed_object_retained_on_moving_belt(tmp_path: Path) -> None:
    """Verify selective BG protection keeps a jammed box visible & raises ITEM_JAMMED alert while belt runs."""
    cfg = load_config(TASK1_ROOT / "config.json")
    cfg.db_path = str(tmp_path / "jam_test.sqlite3")
    cfg.detector.warmup_frames = 10
    cfg.tracker.jam_min_duration_s = 1.0

    # Generate belt video with 1 box moving then jamming mid-belt from 2.5s to 7.0s
    w, h, fps = 960, 540, 20.0
    dt = 1.0 / fps
    geom = build_belt_geometry(cfg.calibration, w, h)
    rw, rh = geom.rect_width_px, geom.rect_height_px

    rng = np.random.default_rng(99)
    belt_tile = np.full((rh, rw * 2, 3), (68, 74, 80), dtype=np.uint8)
    belt_tile = np.clip(belt_tile.astype(np.int16) + rng.integers(-14, 15, size=(rh, rw * 2, 1)), 20, 220).astype(np.uint8)
    for x in range(0, rw * 2, 24):
        cv2.line(belt_tile, (x, 0), (x, rh - 1), (95, 102, 110), 2)

    monitor = GuardexConveyorMonitor(cfg, enable_telemetry_db=True)
    scroll = 0.0
    box_x = 12.0
    saw_jam = False
    jam_frames_tracked = 0

    for f in range(150):
        t_s = f * dt
        scroll = (scroll + 36.0 * geom.px_per_cm_x * dt) % float(rw)
        sx = (rw - int(round(scroll))) % rw
        strip = belt_tile[:, sx : sx + rw].copy()

        if f >= 15:
            if t_s < 2.2:
                box_x += 36.0 * dt
            # From 2.2s to 7.5s, box stays jammed at ~64 cm while belt moves underneath!
            bx1 = int(round((box_x - 8.5) * geom.px_per_cm_x))
            by1 = int(round((30.0 - 7.5) * geom.px_per_cm_y))
            bx2 = int(round((box_x + 8.5) * geom.px_per_cm_x))
            by2 = int(round((30.0 + 7.5) * geom.px_per_cm_y))
            cv2.rectangle(strip, (bx1, by1), (bx2, by2), (112, 154, 198), -1)
            cv2.rectangle(strip, (bx1, by1), (bx2, by2), (55, 72, 92), 2)

        warped = cv2.warpPerspective(strip, geom.H_rect_to_img, (w, h))
        frame = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
        mask = geom.roi_mask > 0
        frame[mask] = warped[mask]

        _ann, metrics, _trk, _belt = monitor.process_frame(frame, dt=dt, sim_time_s=t_s)
        if t_s >= 3.8:
            if any(o["status"] == "JAMMED" for o in metrics.active_objects):
                saw_jam = True
                jam_frames_tracked += 1

    alerts = monitor.telemetry.get_recent_alerts(10) if monitor.telemetry else []
    if monitor.telemetry:
        monitor.telemetry.close()

    assert saw_jam, "Jammed box was not flagged as JAMMED"
    assert jam_frames_tracked >= 45, f"Jammed box faded into background too early ({jam_frames_tracked} frames)"
    assert any(a["event_type"] == "ITEM_JAMMED" for a in alerts), "ITEM_JAMMED alert missing"


def _build_valid_onnx_detector_bytes() -> bytes:
    """Build a minimal valid ONNX ModelProto [1, 3, 160, 160] -> [1, 2, 6] without needing torch/onnx pkgs."""
    import struct

    def varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def ld(field: int, data: bytes) -> bytes:
        return varint((field << 3) | 2) + varint(len(data)) + data

    def vi(field: int, val: int) -> bytes:
        return varint((field << 3) | 0) + varint(val)

    def tshape(dims: list[int]) -> bytes:
        return b"".join(ld(1, vi(1, d)) for d in dims)

    def ttype(elem_type: int, dims: list[int]) -> bytes:
        return ld(1, vi(1, elem_type) + ld(2, tshape(dims)))

    def val_info(name: str, elem_type: int, dims: list[int]) -> bytes:
        return ld(1, name.encode()) + ld(2, ttype(elem_type, dims))

    raw = struct.pack("<12f", 65.0, 68.0, 88.0, 86.0, 0.92, 0.0, 5.0, 5.0, 20.0, 20.0, 0.10, 0.0)
    tensor = vi(1, 1) + vi(1, 2) + vi(1, 6) + vi(2, 1) + ld(8, b"det_const") + ld(9, raw)
    attr = ld(1, b"value") + ld(5, tensor) + vi(20, 4)
    node = ld(2, b"output0") + ld(4, b"Constant") + ld(5, attr)
    graph = (
        ld(1, node)
        + ld(2, b"guardex_edge_nano")
        + ld(11, val_info("images", 1, [1, 3, 160, 160]))
        + ld(12, val_info("output0", 1, [1, 2, 6]))
    )
    return vi(1, 8) + ld(8, vi(2, 13)) + ld(7, graph)


def test_onnx_adapter_pipeline(tmp_path: Path) -> None:
    """Verify real ONNXRuntime execution, letterboxing, post-NMS decoding, class naming, and homography."""
    onnx_file = tmp_path / "guardex_nano.onnx"
    onnx_file.write_bytes(_build_valid_onnx_detector_bytes())

    cfg = load_config(TASK1_ROOT / "config.json")
    cfg.detector.mode = "onnx"
    cfg.detector.onnx_model_path = str(onnx_file)
    cfg.detector.onnx_class_names = ["cardboard_box"]
    geom = build_belt_geometry(cfg.calibration, 960, 540)
    det = ConveyorObjectDetector(geom, cfg.detector)
    assert det.active_mode == "onnx"

    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    rect = np.zeros((geom.rect_height_px, geom.rect_width_px, 3), dtype=np.uint8)
    dets, _mask = det.detect(frame, rect)
    assert len(dets) == 1
    assert dets[0].source == "onnx"
    assert dets[0].class_name == "cardboard_box"
    assert dets[0].confidence > 0.85


def test_api_key_auth_and_stream_reconnect(monkeypatch, tmp_path: Path) -> None:
    """Verify optional X-API-Key guard on control routes and live RTSP drop reconnect watchdog."""
    cfg = load_config(TASK1_ROOT / "config.json")
    video_path = tmp_path / "mini_cctv.mp4"
    generate_cctv_conveyor_video(video_path, cfg.calibration, duration_s=2.0)
    cfg.source = str(video_path)
    cfg.db_path = str(tmp_path / "sec_test.sqlite3")
    cfg.api_key = "guardex-secret-key"
    cfg_path = tmp_path / "cfg_sec.json"
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    app = create_app(cfg_path)
    with TestClient(app) as client:
        assert client.get("/api/metrics").status_code == 200
        assert client.post("/api/control/pause").status_code == 401
        assert client.post("/api/control/pause", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/api/control/pause", headers={"X-API-Key": "guardex-secret-key"}).status_code == 200
        assert client.post("/api/control/pause", headers={"X-API-Key": "guardex-secret-key"}).status_code == 200

    # Verify RTSP/live stream reconnect logic triggers when capture read() drops
    import threading
    import time

    try:
        from task1_conveyor_counter.run_server import ConveyorStreamService
    except ImportError:
        from run_server import ConveyorStreamService

    svc = ConveyorStreamService(cfg_path)
    state = {"reads": 0}
    dummy_frame = np.zeros((540, 960, 3), dtype=np.uint8)

    class _FlakyLiveCap:
        def isOpened(self):
            return True

        def read(self):
            state["reads"] += 1
            if 2 <= state["reads"] <= 11:
                return False, None
            return True, dummy_frame

        def get(self, _prop):
            return 20.0

        def release(self):
            pass

    svc._open_capture = lambda: (_FlakyLiveCap(), True, 20.0)
    svc.reconnect_count = 0
    svc._stop_event.clear()
    svc._thread = threading.Thread(target=svc._run_loop, daemon=True)
    svc._thread.start()
    deadline = time.perf_counter() + 4.0
    while time.perf_counter() < deadline and (svc.reconnect_count < 1 or not svc.camera_connected):
        time.sleep(0.05)
    svc.stop()
    assert svc.reconnect_count >= 1
    assert svc.camera_connected is True
