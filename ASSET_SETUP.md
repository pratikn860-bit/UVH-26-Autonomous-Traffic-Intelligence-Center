# UVH-26 External Asset Setup Guide

Large prerecorded video streams and ONNX model weights are intentionally excluded from Git via `.gitignore` to keep the repository lightweight and source-complete.

---

## 1. Excluded Assets & Expected Locations

| Relative Path | Size (bytes) | SHA-256 | Purpose |
|---|---:|---|---|
| `uploads/road1.mp4` | 1,012,431 | `fd14479af08056839abe9d23d3adc795886d11ac20cc79bc8512fe080afb2e7e` | Road 1 stream (`640x360`, 25 FPS) |
| `uploads/road2.mp4` | 137,573,187 | `142e720aff8c8f6791d345d5d3afd86b6bfd81e654b4cf73d95f7f673f2032dd` | Road 2 4K stream (`3840x2160`, 50 FPS) |
| `uploads/road3.mp4` | 1,176,433 | `491b472490f97def781129a4894f72ced3e48fd482d4b46e8cece247c5c8f297` | Road 3 stream (`360x640`, 29.94 FPS) |
| `uploads/road4.mp4` | 2,228,447 | `e985a48a66708f629b53635dac4a7c159573e1bb221dbbc5d264f28ccc41d263` | Road 4 ambulance stream (`480x864`, 60 FPS) |
| `weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx` | 37,851,458 | `c41ae5b0bd1803bc0b896c749225b06e7748a5e481f029381bbacb1c6563e1bf` | YOLOv11-S traffic detector |
| `weights/emergency/best.onnx` | 37,833,798 | `d98e94d34030c944f461f339052e5fd04d3a9a267778fc065e6b8986ffc65663` | Emergency-V1 ONNX detector |
| `weights/emergency/best.pt` | 19,181,274 | `43450bd7999582a4f7a31585625e9ab975734fd0a4ae8cfe904584dd27966d24` | Emergency-V1 PyTorch model (required by regression test `test_emergency_detector_startup`) |

---

## 2. Provisioning & Verification

Copy the authorized asset bundle into `uploads/` and `weights/` inside your cloned repository, then verify integrity:

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
python scripts\verify_assets.py
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
python scripts/verify_assets.py
```

## 3. Behavior When Assets Are Absent
- `scripts/verify_assets.py` exits with code `1` and lists any missing or hash-mismatched files.
- `dashboard/server.py` / `DualInferenceDetector` will fail to open missing video streams or raise `FileNotFoundError` / ONNX Runtime load errors if `best.onnx` or `UVH-26-MV-YOLOv11-S.onnx` are absent.

## 4. Running After Provisioning
```powershell
$env:UVH26_IMMEDIATE_EMERGENCY_PUBLICATION="true"
$env:UVH26_EMERGENCY_CANDIDATE_BURST="true"
$env:UVH_MODE="PRODUCTION"
python dashboard/server.py
```
And to run the full test suite:
```powershell
python -m pytest tests -q
```
