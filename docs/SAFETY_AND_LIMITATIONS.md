# UVH-26 Safety Boundaries & System Limitations

## 1. Research and Demonstration Status

**UVH-26 Autonomous Traffic Intelligence Center** is a software prototype developed for **academic evaluation, algorithm research, and controlled multi-stream demonstration**.

- It has **not** undergone transportation-authority safety certification (such as NEMA TS2, Caltrans 170/2070, or ISO 26262 / IEC 61508 functional safety qualification).
- Verification results obtained on prerecorded video suites **do not guarantee** real-time, deterministic, or safety-critical performance under arbitrary hardware loads or unseen field conditions.

---

## 2. Prohibition on Physical Roadway & Dispatch Integration

> [!CAUTION]
> **Do NOT connect UVH-26 directly to physical traffic signal controllers, field cabinets, intersection relays, V2X transmitters, or public emergency-dispatch networks.**

Any real-world intersection deployment would require independent safety engineering outside the scope of this repository, including:
- Certified hardware Conflict Monitor Units (CMUs) / Malfunction Management Units (MMUs) physically preventing conflicting green phases.
- Hardware-in-the-loop environmental stress testing across weather, lighting, sensor failure, and communication-loss scenarios.
- Formal traffic-engineering approval, red-clearance civil calculations per intersection geometry, and municipal/regulatory sign-off.

---

## 3. Technical & Algorithmic Limitations

1. **Prerecorded Video Input vs. Live Field Cameras:**
   Validation uses local `.mp4` streams (`uploads/road1.mp4`–`road4.mp4`). Live RTSP/IP camera streams introduce jitter, packet drop, codec corruption, glare, night/fog occlusion, and camera drift not covered here.
2. **CPU-Bound Inference & Timing Sensitivity:**
   Inference latency depends on host CPU core count, SIMD instruction support, and competing system load. Under heavy contention, CPU inference throughput drops and latency increases, though the `SignalStateMachine` maintains deterministic `YELLOW >= 3.0s` and `ALL_RED_CLEARANCE >= 2.0s` phase transitions and falls back to `FLASHING_RED_FAILSAFE` if critical telemetry enters `OFFLINE`.
3. **Dataset-Bounded Detection & Empirical Box Guard:**
   Traffic (`UVH-26-MV-YOLOv11-S.onnx`) and Emergency (`best.onnx`) performance is bounded by training distribution. `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99` was calibrated empirically against full-frame false positives observed on `road1.mp4` vs. genuine ambulance frames on `road4.mp4`; unseen camera angles or emergency vehicle liveries may behave differently.
4. **Uncalibrated Velocity Metrics (`px/frame`):**
   Vehicle speeds computed by SORT represent 2D bounding-box pixel displacement per frame (`px/frame`) and are **not** calibrated real-world speeds (`km/h` or `mph`), because camera intrinsic/extrinsic homography matrices are not supplied.
5. **Static Geometric ROI Polygons:**
   `configs/roads.yaml` defines static pixel-space polygons. Uploading custom videos with different resolutions triggers `roi_mismatch` warnings (`HEALTH` diagnostic) unless ROI polygons match the video dimensions.
6. **Single-Process Deployment Boundary:**
   Sessions, video buffers, and FSM states are stored in memory inside one Uvicorn worker (`--workers 1`). Enabling multiple workers breaks session continuity and control-loop singularity.
7. **Network Security Boundary:**
   Local execution (`run_dashboard.ps1` / `dashboard/server.py`) binds localhost (`127.0.0.1`) by default. `docker-compose.yml` maps port `8000:8000` for container bridge access (`127.0.0.1:8000:8000` is recommended on untrusted networks); LAN exposure requires an external TLS-terminating reverse proxy and `HTTPS` cookie transport.
