---
license: apache-2.0
language: en
tags:
  - object-detection
  - yolo
  - yolo11
  - rtdetr
  - damo-yolo
  - pytorch
  - urban-traffic
  - emergency-preemption
datasets:
  - UVH-26
pipeline_tag: object-detection
pretty_name: UVH-26 Autonomous Traffic Intelligence Center
---

# UVH-26 Autonomous Traffic Intelligence Center

Real-time four-road traffic monitoring, asymmetric emergency vehicle surveillance, temporal tracking confirmation, and safety-interlocked traffic signal preemption prototype built on the **UVH-26** Indian urban traffic dataset and models (**AIM@IISc**).

> [!WARNING]
> **Prototype Scope Disclaimer:** This is a **prerecorded-video software prototype** (`uploads/road1.mp4`–`road4.mp4` on CPU ONNX Runtime). It has **not** been certified for direct physical control of real-world traffic signals. Hardware-in-the-loop testing, live-camera integration, independent safety validation, and regulatory certification would be required before any real-world deployment.

---

## 1. Overview & Key Capabilities

- **Four Independent Prerecorded Video Feeds:** Multi-threaded decoding across 4 roads (`road1.mp4` 640×360 @ 25 FPS, `road2.mp4` 3840×2160 @ 50 FPS, `road3.mp4` 360×640 @ 29.94 FPS, `road4.mp4` 480×864 @ 60 FPS) into bounded `LatestFrameBuffer(capacity=2)` queues.
- **Dual ONNX Inference (`detection/dual.py`):**
  - **Traffic YOLOv11-S** (`UVH-26-MV-YOLOv11-S.onnx`) at cadence `2` (`skip_traffic=True` during burst).
  - **Emergency-V1** (`best.onnx`) at cadence `1` (`100`: Ambulance, `101`: Fire Engine, `102`: Police Vehicle).
- **4-Tier Asymmetric Candidate Scheduler (`control/video_pipeline.py`):** Tier 0 hard starvation ceiling (`1.20s`), Tier 1 emergency candidate burst (up to `3` turns), Tier 2 ordinary starvation (`0.80s`), Tier 3 fair round-robin (cap `2`).
- **Temporal Tracking (`tracking/emergency_tracker.py`):** `3-of-5` qualifying hits (`confidence >= 0.60`, IoU `> 0.30`), rolling-window aging on sub-threshold (`0.15 <= score < 0.60`) and miss frames, and `10`-miss unconfirmed pruning.
- **Safety-Interlocked Signal State Machine (`control/signal_state_machine.py`):** Enforces `GREEN -> YELLOW (>= 3.0s) -> ALL-RED (>= 2.0s) -> GREEN`, zero direct `GREEN -> GREEN` transitions, zero conflicting greens, and TTL-protected preemption (`control/decision_store.py`).
- **FastAPI Dashboard & Push SSE (`dashboard/api.py`, `dashboard/server.py`):** Live `/api/state` snapshots, per-road MJPEG streams, and monotonic-revision check-clear-recheck `/api/stream` SSE push updates.

---

## 2. System Architecture

```text
Video Decoders (Roads 1–4, independent threads & bounded buffers)
   │
   ▼
Inference Scheduler (4-tier asymmetric scheduler, cadence 1 Emergency / cadence 2 Traffic)
   │
   ▼
Traffic/Emergency Detection (YOLOv11-S + Emergency-V1 ONNX, geometric guard)
   │
   ▼
Tracking (SORT vehicle tracking + EmergencyTracker 3-of-5 sliding window)
   │
   ▼
EmergencyManager (veto override on valid APPROACHING >= 0.60)
   │
   ▼
DecisionStore (TTL handoff protection + cross-thread call_soon_threadsafe SSE push)
   │
   ▼
SignalStateMachine (YELLOW >= 3.0s, ALL-RED >= 2.0s)  ──►  Dashboard & SSE (/api/stream, /api/state)
```

---

## 3. Full-Frame Emergency Bounding-Box Guard (`detection/dual.py`)

Step 7A identified that `best.onnx` occasionally emits full-frame Police Vehicle (`cat=102`) false positives on `uploads/road1.mp4` (`~99.5%–99.7%` of native frame area). Step 10 added `MAX_EMERGENCY_BOX_AREA_RATIO = 0.85` (`is_valid_emergency_geometry`) after native coordinate mapping/clamping and **before** candidate-hint activation (`_road_high_freq_until`) or downstream Emergency-V1 output:
- Rejects non-finite (`NaN`/`inf`), zero/negative area, invalid frame dimensions, and oversized emergency boxes (`area_ratio > 0.85`); leaves normal Traffic YOLO untouched.
- **Tested Road 1 outcome:** Rejects `375/375` `>=0.15` (`23/23` `>=0.60`) oversized false boxes on `road1.mp4`, yielding **`0` false confirmations / preemption requests / `YELLOW` initiations**.
- **Important empirical limitation:** On `road4.mp4` (`480x864` vertical frame), genuine close-up ambulance frames `470..524` reach `area_ratio = 0.8529..0.9823` and were also rejected by `0.85`, reducing Road 4 live Loop-1 confirmation from `5/5` (`9633bff`) to `0/5` (`0.85`). This does **not** guarantee zero false positives on arbitrary traffic video; empirical separation (`Road 4 max = 0.9823` vs `Road 1 min >=0.60 = 0.9957`) indicates `0.985–0.99` is needed in a future approved threshold adjustment.

---

## 4. Benchmark & Verification Summary

### Step 7 Pre-Step 10 Historical Benchmark Results (`6e63d08`, Mode B)
- **Loop-1 Confirmation:** `10/10` (`100%`) `optimized_on` vs `3/10` (`30%`) `control_off` (and `0/10` in Step 3 pre-Step 5 baseline).
- **Median `T0 -> T2` Confirmation:** `935.5 ms` (`optimized_on`) vs `1,688.0 ms` (`control_off` `n=4`, `6/10` timeouts).
- **Mean `T3 -> T4` SSE Delivery:** `3.10 ms` (`optimized_on`) vs `43.64 ms` (`control_off`).
- **Safety Qualification:** `0` conflicting `GREEN` phases and `0` false emergency `GREEN` grants across all 20 Step 7 trials; however, `2` false Road 1 `APPROACHING` confirmations in `optimized_on_01`/`02` triggered false preemption requests and initiated `YELLOW` (`_next_road=1`), which were retargeted in-place to Road 4 before `ALL-RED`.

### Step 10 Empirical Measurements (`feature/step10-complete-working-project`, `MAX_EMERGENCY_BOX_AREA_RATIO = 0.85`)
- **Road 1 full 383-frame ONNX scan:** `375` oversized `>=0.15` (`23` `>=0.60`) rejected, **`0` false confirmations / preemption requests / `YELLOW`s / `GREEN` grants**.
- **Road 4 full 606-frame ONNX scan:** `37` qualifying detections accepted (`frames 441..469`, `485..497`, `525..529`, `579`), **`34` `>=0.60` (`36` total) close-up detections in `frames 470..524` (`0.8529..0.9823`) rejected** (`PARTIAL`).
- **5-Trial Latency Parity (`9633bff` vs Step 10 `0.85`):** `pre_guard` = `5/5` (`100%`) Loop-1 confirmed (with `2` Road 1 `YELLOW`s); `post_guard` = `0/5` (`0%`) confirmed within 25s -> **`DEGRADATION_OBSERVED`**.
- **Live E2E (`32s`):** `0` Road 1 false confirmations/preemptions, `/api/state` `HTTP 200`, `0` conflicting greens / direct `GREEN->GREEN`, `min YELLOW=3.012s`, `min ALL-RED=2.032s`, clean shutdown; Road 4 preemption **`TIMEOUT`** under `0.85`.
- **Regression Suite:** See [STEP10_REGRESSION_RESULTS.json](file:///audit/emergency_optimization/STEP10_REGRESSION_RESULTS.json) (`377` collected, `377` passed, `0` failed).

---

## 5. Quickstart (Python 3.14+ / Windows PowerShell & Cross-Platform)

1. **Create virtual environment & install locked dependencies:**
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-lock.txt
   ```
   ```bash
   # Linux / macOS
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-lock.txt
   ```
2. **Provision external video and model assets** per [ASSET_SETUP.md](ASSET_SETUP.md) and verify SHA-256 hashes:
   ```powershell
   python scripts/verify_assets.py
   ```
3. **Run the regression test suite:**
   ```powershell
   python -m pytest tests -q
   ```
4. **Start the Dashboard & Four-Road Pipeline:**
   ```powershell
   $env:UVH26_IMMEDIATE_EMERGENCY_PUBLICATION="true"
   $env:UVH26_EMERGENCY_CANDIDATE_BURST="true"
   $env:UVH_MODE="PRODUCTION"
   python dashboard/server.py
   ```
   Open `http://127.0.0.1:8000` (API state: `/api/state`, live SSE: `/api/stream`).

---

## Attribution & Dataset License (AIM@IISc UVH-26)

Vehicle detection models are built on the **UVH-26 dataset** released by **AIM@IISc** ([arXiv:2511.02563](https://arxiv.org/abs/2511.02563), [Hugging Face Dataset](https://huggingface.co/datasets/iisc-aim/UVH-26)). Licensed under **Apache License 2.0** (Ultralytics YOLO dependencies under **GNU AGPL v3.0**).
