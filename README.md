# Guardex Edge — Real-Time Conveyor Belt Counter & Speed Monitor (Task 1)

Industry-grade, CPU-first edge analytics built for existing fixed factory CCTV cameras (`RTSP` / `USB` / `Video`). Delivers all three live operational numbers in real time without GPU servers or cloud round-trips.

> **Standalone GitHub Ready:** Every runtime file, test, config, sample asset, CI workflow, and preview image required for Task 1 lives inside this folder.

## Visual Results & Live Web Dashboard

| Live FastAPI Supervisor UI (`http://127.0.0.1:8001`) |
|:---:|
| ![Guardex Conveyor Supervisor Live Dashboard](docs/dashboard_live.png) |

| Running (`JAM ALERT`, `35.6 cm/s`) vs. Stopped (`0.0 cm/s`) | Real Factory Case-Taper Rollers (`camera_roi`, `ROLLER ACTIVE`) |
|:---:|:---:|
| ![Running & Jam Alert vs Stopped Conveyor State](docs/preview_cctv_states.png) | ![Real Factory Case Taper Roller Conveyor (camera_roi Mode)](docs/preview_roller_active.png) |

## Architecture at a Glance

```mermaid
flowchart LR
    Cam["Fixed CCTV / RTSP / MP4"] --> Cal["4-Point Homography + Belt Warp"]
    Cal --> Det["Selective-BG Watershed OR ONNX"]
    Cal --> Flow["Bare-Belt LK Flow + Phase Corr"]
    Det -->|Item Masks| Flow
    Flow -->|Stop Freeze| Det
    Det --> Trk["World-cm Kalman + Hungarian"]
    Flow --> Trk
    Trk --> UI["Live Dashboard + Alerts + SQLite/CSV"]
```

## Project Specialties (Why This Solution Stands Out)

| Factory Challenge | How Guardex Edge Solves It | Engineering Advantage |
|---|---|---|
| **3 Live Operational Numbers** | Separate belt surface estimator (`belt_speed.py`, incl. `edge_strip_fallback` & optional `allow_reverse`) + per-item Kalman velocity (`tracker.py`) + single-cross gate | Belt speed reads `0.0 cm/s` at rest, falls back to belt edges under full load, and tracks reverse jogs |
| **Off-Angle CCTV & Tall Cartons** | 4-corner planar homography (`rectified` 480px strip + `camera_roi` un-stretched 3D box mode with `bottom_contact` anchoring) | Accurate metric `cm/s` speed anywhere on the belt; projects tall 3D boxes from their physical base band |
| **Belt Slowdown, Stops & Jams** | Selective per-pixel background engine (`lr=0.0` eval + unprotected bare-belt update) + `ITEM_JAMMED` alert | Stationary boxes never fade into background even across prolonged 60+ frame halts or jams |
| **Flush-Touching & Merging Packs** | Downscaled Sobel + `2.2x` Black-Hat crease watershed reinforced by active track `guide_points` | Prevents two separately tracked items from merging mid-belt (`< 2ms` watershed step) |
| **Changing Light & RTSP Drops** | CIELAB luminance gain stabilization on bare pixels + non-blocking producer capture thread (`_capture_loop`) + exponential-backoff RTSP watchdog | Resists lighting shifts; drops stale frames instead of building queue lag; auto-reconnects; `X-API-Key` + `/api/health` |
| **CPU-First + Optional AI Upgrade** | Runs classical mode natively at edge FPS; pluggable `--mode onnx` adapter via CPU ONNX Runtime | Zero GPU dependency today with an instant path to custom product-specific ONNX nano models |

## Live Numbers Measured
1. **Objects Passed (`total_count` & `items/min`)** — Directional counting gate with world-space track deduplication.
2. **Speed of Each Object (`cm/s` & `m/s`)** — Per-object Kalman velocity in calibrated conveyor belt coordinates.
3. **Speed of the Belt Surface (`cm/s` & `m/s`)** — Measured directly on bare belt texture (independent of items) via local illumination division, CLAHE, Pyramidal Lucas-Kanade optical flow, and Hanning-windowed phase-correlation fallback.

## Key Factory Edge Cases Handled
* **Off-Angle CCTV & Tall 3D Boxes:** 4-corner planar homography ([src/calibration.py](src/calibration.py)) maps pixels to real-world centimeters. Supports both top-down `rectified` (`480px` belt strip) mode and downscaled `camera_roi` detection mode ([src/detector.py](src/detector.py)) so tall 3D cartons viewed from shallow angles keep crisp vertical side-edges and un-warped seams.
* **Touching & Flush Boxes:** Downscaled Euclidean distance transform attenuated by Sobel gradient and dark-crease `Black-Hat` morphology (`2.2x` weighting) with valley-depth watershed ([src/detector.py](src/detector.py)) splits touching items cleanly. Supports optional real `onnxruntime` nano edge detectors (`--mode onnx`, with configurable `onnx_class_names`).
* **Slowdowns, Stops & Prolonged Jams:** Selective per-pixel background protection evaluates MOG2 with `learningRate = 0.0` so foreground items never fade into the background during slowdowns or jams, updating bare-belt pixels only when active tracks are excluded and belt flow is moving.
* **Changing Light & Shadows:** CIELAB luminance gain normalization, MOG2 shadow suppression, high-pass optical flow illumination normalization, and an anti-flash guard prevent ambient lighting shifts from creating false counts.
* **Jam / Slippage Detection:** Flags `ITEM_JAMMED` when the belt runs (`>= 6 cm/s`) while an item remains stalled (`< 30%` of belt speed).
* **RTSP Resilience, Low-Latency Capture & Auth Guard:** A dedicated non-blocking capture producer thread (`_capture_loop` in [run_server.py](run_server.py)) continuously drains live RTSP/webcam streams (`CAP_PROP_BUFFERSIZE=1`) into a newest-frame buffer slot so processing spikes never build capture lag, exposes `GET /api/health` (`capture_lag_ms`, `dropped_frames`, `reconnect_count`), automatically reconnects (`0.5s`–`5s` backoff), and optionally enforces `X-API-Key` via `GUARDEX_API_KEY`.
* **Operational Scope Note:** Assumes a stationary CCTV mount above the belt, forward belt travel, and at least ~`25%` visible micro-textured belt surface between objects (smooth mirror-polished belts or heavy overhead tall-box parallax require physical ruler/tachometer calibration tuning).

## Repository Contents
```text
task1_conveyor_counter/
├── .github/workflows/ci.yml                    # GitHub Actions CI: pip install, ruff check, pytest -v
├── config.json                                 # Calibration, detector, belt flow & tracker parameters
├── objective.txt                               # Project specification & business constraints
├── requirements.txt                            # Standalone Task 1 Python dependencies
├── run_cli.py                                  # Headless / OpenCV HUD / video & CSV exporter
├── run_server.py                               # FastAPI server + non-blocking capture + Guardex live dashboard
├── benchmark.py                                # Quantitative FPS, speed MAE & count accuracy benchmark
├── docs/                                       # Dashboard UI screenshot & CV state previews for README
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
├── tests/test_conveyor_pipeline.py             # Standalone pytest suite (9 tests)
├── docker-compose.yml                          # Multi-line / dual-camera edge deployment template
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
python benchmark.py
```
Tests verify **9 / 9** scenarios (standalone `pytest -v`): perspective homography roundtrip, full 22s off-angle CCTV benchmark (`10/10` = `100.0%` counts, `0.61 cm/s` belt MAE, `2.8 cm/s` object speed MAE at `24.2 avg CPU FPS` in `benchmark.py`, `0.0 cm/s` stopped belt median, `-28.79 cm/s` reverse velocity; live warm dashboard renders at `~14.6 FPS` CPU), 60+ frame jammed-item retention (`ITEM_JAMMED`), real `onnxruntime.InferenceSession` box decoding and class naming, `X-API-Key` security + RTSP reconnect watchdog, bi-directional reverse belt + edge-strip flow fallback, track-guided merge splitting + `bottom_contact` tall-box anchoring, `ROLLER ACTIVE` state on stationary-weave roller conveyors (`sample_data/8686-213189350.mp4`), and FastAPI `/api/metrics`, `/api/health`, `/api/export.csv` endpoints.

CI runs automatically via [.github/workflows/ci.yml](.github/workflows/ci.yml) (`ruff check .` + `pytest -v`).

### Multi-Camera / Container Deployment (`docker-compose.yml`)
Launch two pre-configured conveyor lines side by side using `GUARDEX_CONFIG`:
```bash
docker compose up --build
```

## Recording Your Own Physical Conveyor Test Video
1. **Moving Surface:** Use a treadmill, pulled fabric/paper sheet with faint texture marks, or real conveyor belt.
2. **Fixed CCTV Angle:** Prop a phone/webcam on a fixed tripod/books at ~30°–45° tilt (`720p` or `960x540`).
3. **Test Events (20–30s):** Pass 3–4 single items, pass 2 touching items side-by-side, pause the belt completely for 2–3s with an item in view then restart, and toggle room lighting midway.
4. **Calibrate & Run:** Open `http://127.0.0.1:8001`, upload your `.mp4`, click **Calibrate Belt ROI**, align the 4 corners and enter belt length/width (`cm`).
