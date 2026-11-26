# STEP 10 LIVE FOUR-ROAD E2E VERIFICATION REPORT

**Branch:** `feature/step10-complete-working-project` (`MAX_EMERGENCY_BOX_AREA_RATIO = 0.85`)  
**Trial ID:** `live_e2e_01` (`32.0s` observation horizon, isolated ephemeral port)  

---

## 1. Observed End-to-End Evidence

- **Routes Verified:** `/api/state` (`HTTP 200`, 31 snapshots, all 9 keys present) and `/api/stream` (connected via independent `httpx` client).
- **Four-Road Pipeline Active:** Decoded frames across all 4 roads (`R1=802` ep.3, `R2=1596` ep.1, `R3=965` ep.3, `R4=1921` ep.4).
- **Road 1 False-Positive Elimination (`PASS`):** `74` raw `>=0.15` Road 1 detections reduced to `8` sub-threshold `<=0.85` hints -> **`0` Road 1 confirmations, `0` preemption requests, `0` false `YELLOW` initiations**.
- **Road 4 Preemption & Recovery (`TIMEOUT`):** `T1` detected at frame `535` (`conf=0.6011`), `T2 = null` (blocked from `3-of-5` confirmation because close-up frames `470..524` were rejected by `0.85`). Observed FSM transitions (`6` transitions) were `NORMAL_PRIORITY` 15s cycles.
- **Signal Safety (`PASS`):** `0` direct `GREEN -> GREEN`, `0` conflicting greens, `min YELLOW = 3.012s`, `min ALL-RED = 2.032s`.
- **Clean Shutdown (`PASS`):** Ephemeral port closed after shutdown (`port_closed_after_shutdown = True`).

Full raw capture: [STEP10_LIVE_E2E_VERIFICATION.json](file:///audit/emergency_optimization/STEP10_LIVE_E2E_VERIFICATION.json).
