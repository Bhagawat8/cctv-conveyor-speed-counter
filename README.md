# Guardex Edge — Real-Time Conveyor Belt Counter & Speed Monitor (Task 1)

Industry-grade, CPU-first edge analytics built for existing factory CCTV cameras (`RTSP` / `USB` / `Video`). Delivers all three live operational numbers for a plant manager without requiring cloud inference or expensive GPU servers.

> **Standalone GitHub Ready:** Every runtime file, test, config, sample asset, and doc required for Task 1 lives inside this folder.

## Live Numbers Measured
1. **Objects Passed (`total_count` & `items/min`)** — Directional counting gate with world-space track deduplication.
2. **Speed of Each Object (`cm/s` & `m/s`)** — Per-object Kalman velocity in calibrated conveyor belt coordinates.
3. **Speed of the Belt Surface (`cm/s` & `m/s`)** — Measured directly on bare belt texture (independent of items) via CLAHE + illumination-normalized Lucas-Kanade optical flow + phase-correlation fallback.

## Key Factory Edge Cases Handled
* **Off-Angle CCTV & Tall 3D Boxes:** 4-corner planar homography ([src/calibration.py](src/calibration.py)) maps pixels to real-world centimeters. Supports both top-down `rectified` (`480px` belt strip) mode and downscaled `camera_roi` detection mode ([src/detector.py](src/detector.py)) so tall 3D cartons viewed from shallow angles keep crisp vertical side-edges and un-warped seams.
* **Touching & Flush Boxes:** Downscaled Euclidean distance transform attenuated by multi-channel Sobel color gradients and dark-crease `Black-Hat` morphology (`2.4x` weighting) with valley-depth watershed ([src/detector.py](src/detector.py)) splits touching items cleanly. Supports optional real `onnxruntime` nano edge detectors (`--mode onnx`, with configurable `onnx_class_names`).
* **Slowdowns, Stops & Prolonged Jams:** Selective per-pixel background protection evaluates MOG2 with `learningRate = 0.0` so foreground items never fade into the background during slowdowns or jams, updating bare-belt pixels only when active tracks are excluded and belt flow is moving.
* **Changing Light & Shadows:** CIELAB luminance gain normalization, MOG2 shadow suppression, high-pass optical flow illumination normalization, and an anti-flash guard prevent ambient lighting shifts from creating false counts.
* **Jam / Slippage Detection:** Flags `ITEM_JAMMED` when the belt runs (`>= 6 cm/s`) while an item remains stalled (`< 30%` of belt speed).
* **RTSP Resilience & Auth Guard:** Automatic exponential-backoff reconnect (`0.5s`–`5s`) with telemetry alerts plus optional `X-API-Key` header protection via the `GUARDEX_API_KEY` environment variable ([run_server.py](run_server.py)).

## Repository Contents
```text
task1_conveyor_counter/
├── config.json                                 # Calibration, detector, belt flow & tracker parameters
├── objective.txt                               # Project specification & business constraints
├── requirements.txt                            # Standalone Task 1 Python dependencies
├── run_cli.py                                  # Headless / OpenCV HUD / video & CSV exporter
├── run_server.py                               # FastAPI server + Guardex live web dashboard
├── src/
│   ├── __init__.py
│   ├── belt_speed.py                           # Bare-belt optical flow & phase correlation estimator
│   ├── calibration.py                          # 4-point perspective homography & belt geometry
│   ├── config.py                               # Pydantic configuration loader
│   ├── detector.py                             # Dual-mode detector (Classical SEAM-Watershed + ONNX Runtime)
│   ├── pipeline.py                             # Main GuardexConveyorMonitor & HUD renderer
│   ├── synthetic_cctv.py                       # Off-angle CCTV conveyor generator for benchmarking
│   ├── telemetry.py                            # SQLite event store, alerts & CSV exporter
│   └── tracker.py                              # World-space Kalman + Hungarian tracker & counting gate
├── web/index.html                              # Live Dashboard (MJPEG stream, 4-point calibration UI, chart, detectSpace toggle)
├── tests/test_conveyor_pipeline.py             # Standalone pytest suite (6 tests)
├── sample_data/
│   ├── 8686-213189350.mp4                      # Real factory case-taper roller conveyor clip
│   ├── real_box_roller_config.json             # Tuned camera_roi preset for 8686-213189350.mp4
│   ├── demo_cctv_conveyor.mp4                  # 22s synthetic off-angle CCTV benchmark video
│   └── demo_cctv_conveyor.ground_truth.json    # Ground truth timestamps & speed segments
├── outputs/                                    # Generated annotated videos, SQLite logs, and CSV exports
├── ACTION_PLAN.md                              # Implementation action plan
├── EXPLANATION.md                              # Plain-English technical explanation
├── Dockerfile                                  # Lightweight CPU container build
└── .gitignore
```

## Quick Start

### 1. Environment Setup (Python 3.11+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
*(Or inside the multi-task parent folder, use `..\.venv\Scripts\python.exe` directly.)*

### 2. Launch the Live Web Dashboard
```bash
python run_server.py --host 127.0.0.1 --port 8001
```
Optional API authentication for control routes (`POST /api/calibration`, `POST /api/source`, `POST /api/upload_video`, `POST /api/control`):
```bash
# Set GUARDEX_API_KEY before starting run_server.py
set GUARDEX_API_KEY=your-secret-key
```
Open `http://127.0.0.1:8001` to inspect the live CCTV feed, the 3 KPI numbers, rolling belt/object speed chart, interactive **Calibrate Belt ROI** 4-corner editor, `detectSpace` (`rectified` vs `camera_roi`) selector, source switcher (`RTSP` / `Webcam 0` / video upload), and CSV export.

### 3. CLI Usage & Video Export
```bash
# Synthetic 22s off-angle CCTV demo (counts 10/10 objects, exports video + CSV)
python run_cli.py --save-video outputs/demo_annotated.mp4 --export-csv outputs/shift_log.csv

# Real factory case-taper roller video (camera_roi mode for touching 3D cardboard cartons)
python run_cli.py --config sample_data/real_box_roller_config.json --save-video outputs/real_box_annotated.mp4 --export-csv outputs/shift_log.csv

# Live webcam or factory RTSP camera
python run_cli.py --source 0 --show
python run_cli.py --source rtsp://user:pass@192.168.1.50:554/stream --show

# Optional lightweight ONNX edge detector mode (CPU ONNX Runtime)
python run_cli.py --mode onnx --onnx-model path/to/model.onnx
```

## HTTP API Reference
* `GET /` — Guardex Edge Conveyor Supervisor Dashboard
* `GET /api/stream` — Annotated MJPEG video stream
* `GET /api/metrics` — Live JSON telemetry (`total_count`, `items_per_min`, `belt_speed_cms`, active objects, alerts)
* `GET /api/health` — Stream connectivity & FPS health check
* `POST /api/calibration` — Update 4-corner homography, belt dimensions (`cm`), flow direction & counting gate
* `POST /api/source` — Switch video/RTSP/webcam source, `detector_mode` (`classical` / `onnx`), and `detect_space` (`rectified` / `camera_roi`)
* `POST /api/control` — Pause, resume, or reset counters
* `POST /api/upload_video` — Upload `.mp4` / `.avi` / `.mov` footage in browser
* `GET /api/export.csv` — Download CSV shift log of every counted item

## Verification
Run standalone inside `task1_conveyor_counter/`:
```bash
pytest -v
```
Tests verify perspective homography roundtrip, the full 22s off-angle CCTV benchmark (`10/10` objects across touching pairs, belt stop/restart, and lighting shifts), 60+ frame jammed-item background retention (`ITEM_JAMMED`), real `onnxruntime.InferenceSession` box decoding and class mapping, `X-API-Key` security + RTSP reconnect watchdog, and FastAPI endpoints.

## Recording Your Own Physical Conveyor Test Video
1. **Moving Surface:** Use a treadmill, pulled fabric/paper sheet with faint texture marks, or real conveyor belt.
2. **Fixed CCTV Angle:** Prop a phone/webcam on a fixed tripod/books at ~30°–45° tilt (`720p` or `960x540`).
3. **Test Events (20–30s):** Pass 3–4 single items, pass 2 touching items side-by-side, pause the belt completely for 2–3s with an item in view then restart, and toggle room lighting midway.
4. **Calibrate & Run:** Open `http://127.0.0.1:8001`, upload your `.mp4`, click **Calibrate Belt ROI**, align the 4 corners and enter belt length/width (`cm`).
