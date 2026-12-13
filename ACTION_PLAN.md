# Action Plan — Real-Time Conveyor Belt Counter

1. **Perspective Calibration & 3D Box Grounding:** Map 4 camera corners to real-world centimeters via homography (`rectified` 480px strip for flat belts, `camera_roi` with `bottom_contact` base-band anchoring to cut tall-box parallax).
2. **Illumination & Shadow Resilience:** Apply CIELAB luminance gain stabilization and MOG2 shadow rejection plus anti-flash guards so lighting shifts do not trigger false detections.
3. **Foreground Detection, Merging Prevention & ONNX Option:** Run selective-update background modeling (`lr=0.0` foreground eval), Sobel + `2.2x` Black-Hat crease watershed reinforced with active tracker `guide_points`, and optional CPU ONNX Runtime inference (`--mode onnx`).
4. **Independent Belt Speed, Edge-Strip Fallback & Reverse Motion:** Track bare-belt texture with illumination-normalized Lucas-Kanade optical flow + phase correlation + upper/lower belt edge-strip fallback (`allow_reverse` supported), freezing background adaptation during belt stops.
5. **World-Space Kalman Tracking & Jam Alerts:** Track `[X, Y, Vx, Vy]` in centimeters via Kalman Filter + Hungarian matching, count once across the calibrated gate, and flag `ITEM_JAMMED` when items stall against a moving belt.
6. **Edge Deployment Stack:** Serve FastAPI MJPEG UI, 4-point calibration editor, `X-API-Key` route auth, RTSP exponential-backoff reconnect, SQLite/CSV shift export, and multi-line `docker-compose.yml`.
