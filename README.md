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

Step 7A identified that `best.onnx` occasionally emits full-frame Police Vehicle (`cat=102`) false positives on `uploads/road1.mp4` (`~99.57%–99.72%` of native frame area). Step 10B sets `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99` (`is_valid_emergency_geometry`) after native coordinate mapping/clamping and **before** candidate-hint activation (`_road_high_freq_until`) or downstream Emergency-V1 output:
- Rejects non-finite (`NaN`/`inf`), zero/negative area, invalid frame dimensions, and oversized emergency boxes (`area_ratio > 0.99`); leaves normal Traffic YOLO untouched.
- **Empirical separation (`0.99` recalibration):** Road 4's genuine close-up ambulance detections peak at `area_ratio = 0.9823` (`frames 470..524`), whereas Road 1's `23` `>= 0.60` `cat=102` hallucinations span `0.9957..0.9972` (separation margin `0.0134`).
- **Measured Gate A ONNX outcome:** Rejects `280` oversized boxes (`all 23 >= 0.60` + `257 < 0.60`) on `road1.mp4` (`0` false confirmations / preemptions / `YELLOW`s), while preserving **`71/71` qualifying detections (`0` rejected)** on `road4.mp4`. This empirical boundary does **not** guarantee zero false positives on arbitrary unseen traffic footage outside this dataset.

---

## 4. Benchmark & Verification Summary

### Step 7 Historical Reference (`6e63d08`, Mode B)
- **Loop-1 Confirmation:** `10/10` (`100%`) `optimized_on` vs `3/10` (`30%`) `control_off`.
- **Median `T0 -> T2` Confirmation:** `935.5 ms` (`optimized_on`) vs `1,688.0 ms` (`control_off`).
- **Mean `T3 -> T4` SSE Delivery:** `3.10 ms` (`optimized_on`) vs `43.64 ms` (`control_off`).

### Step 10B Empirical Verification (`feature/step10-complete-working-project`, `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99`)
- **Road 1 full 383-frame ONNX scan:** `280` oversized boxes rejected (`23/23 >= 0.60`), `0` accepted `>= 0.60`, **`0` false confirmations / preemption requests / `YELLOW`s / `GREEN` grants** ([STEP10_ROAD1_FALSE_POSITIVE_RESULTS.json](audit/emergency_optimization/STEP10_ROAD1_FALSE_POSITIVE_RESULTS.json)).
- **Road 4 full 606-frame ONNX scan:** **`71/71` qualifying detections accepted (`0` rejected)** across `frames 441..579` (`70` `cat=100`, `1` `cat=101`), `3` confirmed tracks (`450`, `487`, `507`), visually verified `TRUE_POSITIVE` ([STEP10_ROAD4_DETECTION_RESULTS.json](audit/emergency_optimization/STEP10_ROAD4_DETECTION_RESULTS.json)).
- **Sequential 5-Trial Latency Parity (`9633bff` vs Step 10B `0.99`):** `pre_guard` = `5/5` (`100%`) Epoch 1 confirmed (with `3` Road 1 false confirmations, `75` preemption reqs, `2` Road 1 emergency `YELLOW`s); `post_guard` = **`5/5` (`100%`) Epoch 1 confirmed before EOF** (`T2_to_first_eof = 1,405.95..2,214.53 ms`), **`0` timeouts**, **`0` Road 1 confirmations / preemptions / emergency `YELLOW`s**, median `T0 -> T2 = 743.8 ms` (`+210.4 ms` vs pre `533.4 ms`, CPU `n=5` variance) -> **`NO_MATERIAL_DEGRADATION_OBSERVED`** ([STEP10_LATENCY_PARITY_REPORT.md](audit/emergency_optimization/STEP10_LATENCY_PARITY_REPORT.md)).
- **Live 4-Road E2E (`40.0 s`) & Pre-Existing Limitation:** Full Road 1 protection, `/api/state`, `/api/stream` (`2.75 ms` `T3 -> T4`), `0` direct `GREEN -> GREEN`, `0` conflicting greens, `min YELLOW = 3.003 s`, `min ALL-RED = 2.034 s`, and clean port shutdown passed. However, transition auditing uncovered a pre-existing mid-`YELLOW` cancellation defect (`7` occurrences in `pre_guard`, `7` in `post_guard`, `1` in Live E2E Epoch 3) where `EmergencyTracker` transitions `APPROACHING -> CROSSED` (`frames_since_match > 5`) before `3.0 s` `YELLOW` expires and `SignalStateMachine` overwrites `_next_road = 4` back to `NORMAL_PRIORITY`; accordingly `main` merge and `v1.1.0-uvh26-prototype` are **held** ([STEP10_FINAL_RELEASE_REPORT.md](audit/emergency_optimization/STEP10_FINAL_RELEASE_REPORT.md)).
- **Regression Suite:** See [STEP10_REGRESSION_RESULTS.json](audit/emergency_optimization/STEP10_REGRESSION_RESULTS.json) (`377` collected, `377` passed, `0` failed, `0` skipped; `7/7` assets verified).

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
