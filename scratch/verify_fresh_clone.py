"""
scratch/verify_fresh_clone.py
=============================
Executes Phase I Fresh-Clone Verification in an isolated temporary directory
outside the original repo, writing FRESH_CLONE_VERIFICATION_RESULTS.json.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_JSON = os.path.join(REPO_ROOT, "FRESH_CLONE_VERIFICATION_RESULTS.json")

REQUIRED_IMPORTS = [
    "control.video_pipeline",
    "control.main_loop",
    "control.signal_state_machine",
    "control.decision_store",
    "detection.dual",
    "detection.factory",
    "tracking.emergency_tracker",
    "tracking.sort_tracker",
    "dashboard.api",
    "dashboard.server",
]

ASSETS = [
    "uploads/road1.mp4",
    "uploads/road2.mp4",
    "uploads/road3.mp4",
    "uploads/road4.mp4",
    "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx",
    "weights/emergency/best.onnx",
    "weights/emergency/best.pt",
]


def run_cmd(cmd, cwd, env=None, timeout=600):
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    return {
        "returncode": p.returncode,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "stdout_tail": "\n".join(p.stdout.splitlines()[-25:]) if p.stdout else "",
        "stderr_tail": "\n".join(p.stderr.splitlines()[-15:]) if p.stderr else "",
    }


def main() -> int:
    clone_dir = os.path.join(tempfile.gettempdir(), f"uvh26_fresh_clone_{int(time.time())}")
    print(f"1. Cloning feature/uvh26-reproducible-packaging into {clone_dir} ...")
    cl = run_cmd(
        ["git", "clone", "--branch", "feature/uvh26-reproducible-packaging", "--single-branch", REPO_ROOT, clone_dir],
        cwd=tempfile.gettempdir(),
    )
    if cl["returncode"] != 0:
        print("CLONE FAILED:", cl)
        return 1

    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=clone_dir, text=True).strip()
    print(f"   Cloned HEAD: {head_sha}")

    # 2. Provision external assets by copying from original workspace
    print("2. Provisioning external assets into fresh clone ...")
    for rel in ASSETS:
        src = os.path.join(REPO_ROOT, rel)
        dst = os.path.join(clone_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    # 3. Create clean venv & install requirements-lock.txt
    venv_dir = os.path.join(clone_dir, ".venv")
    print("3. Creating clean .venv and installing requirements-lock.txt ...")
    vc = run_cmd([sys.executable, "-m", "venv", venv_dir], cwd=clone_dir)
    if vc["returncode"] != 0:
        print("VENV FAILED:", vc)
        return 1

    vpy = os.path.join(venv_dir, "Scripts", "python.exe")
    pip_res = run_cmd([vpy, "-m", "pip", "install", "-r", "requirements-lock.txt"], cwd=clone_dir, timeout=900)
    print(f"   pip install exit={pip_res['returncode']} in {pip_res['elapsed_sec']}s")

    # 4. Verify assets
    print("4. Running scripts/verify_assets.py ...")
    asset_res = run_cmd([vpy, "scripts/verify_assets.py"], cwd=clone_dir)
    print(f"   verify_assets exit={asset_res['returncode']}")

    # 5. Verify required imports
    print("5. Verifying required imports ...")
    import_results = {}
    for mod in REQUIRED_IMPORTS:
        r = run_cmd([vpy, "-c", f"import {mod}; print('OK')"], cwd=clone_dir)
        import_results[mod] = (r["returncode"] == 0)
    print("   All imports OK:", all(import_results.values()))

    # 6. Run test collection & full pytest suite
    print("6. Running pytest collection and full suite in fresh clone ...")
    coll_res = run_cmd([vpy, "-m", "pytest", "tests", "--collect-only", "-q"], cwd=clone_dir)
    pytest_res = run_cmd([vpy, "-m", "pytest", "tests", "-q", "--tb=short"], cwd=clone_dir, timeout=300)
    print("   pytest summary:", pytest_res["stdout_tail"].splitlines()[-3:])

    # Parse counts
    passed = failed = skipped = collected = 0
    for line in coll_res["stdout_tail"].splitlines():
        if "collected" in line:
            for i, tok in enumerate(line.split()):
                if tok == "tests" or tok == "collected":
                    try:
                        collected = int(line.split()[0])
                    except Exception:
                        pass
    for line in pytest_res["stdout_tail"].splitlines():
        parts = line.replace(",", "").split()
        for i, tok in enumerate(parts):
            if tok == "passed" and i > 0:
                passed = int(parts[i - 1])
            elif tok == "failed" and i > 0:
                failed = int(parts[i - 1])
            elif tok == "skipped" and i > 0:
                skipped = int(parts[i - 1])

    # 7. Verify application startup on ephemeral port (never port 8000)
    print("7. Verifying application startup on ephemeral port ...")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    test_port = sock.getsockname()[1]
    sock.close()

    startup_code = f"""
import threading, time, uvicorn, httpx
from dashboard.server import start_system
from dashboard.api import app
pipe, ctrl_thread = start_system(mode="PRODUCTION")
cfg = uvicorn.Config(app, host="127.0.0.1", port={test_port}, log_level="error")
srv = uvicorn.Server(cfg)
t = threading.Thread(target=srv.run, daemon=True)
t.start()
dl = time.monotonic() + 10.0
while not srv.started and time.monotonic() < dl:
    time.sleep(0.05)
r = httpx.get("http://127.0.0.1:{test_port}/api/state", timeout=5.0)
print("STATUS_CODE", r.status_code, "KEYS", sorted(r.json().keys()))
srv.should_exit = True
pipe.stop()
t.join(timeout=3.0)
"""
    env_app = os.environ.copy()
    env_app["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"] = "true"
    env_app["UVH26_EMERGENCY_CANDIDATE_BURST"] = "true"
    startup_res = run_cmd([vpy, "-c", startup_code], cwd=clone_dir, env=env_app, timeout=60)
    print("   startup exit=", startup_res["returncode"], startup_res["stdout_tail"])

    # 8. Git cleanliness check in fresh clone
    git_clean_res = run_cmd(["git", "status", "--short"], cwd=clone_dir)

    py_ver = subprocess.check_output([vpy, "-c", "import platform; print(platform.python_version())"], cwd=clone_dir, text=True).strip()

    all_ok = (
        pip_res["returncode"] == 0
        and asset_res["returncode"] == 0
        and all(import_results.values())
        and pytest_res["returncode"] == 0
        and startup_res["returncode"] == 0
        and "STATUS_CODE 200" in startup_res["stdout_tail"]
        and git_clean_res["stdout_tail"].strip() == ""
    )

    report = {
        "fresh_clone_dir": clone_dir,
        "fresh_clone_commit": head_sha,
        "python_version": py_ver,
        "dependency_install": {"returncode": pip_res["returncode"], "elapsed_sec": pip_res["elapsed_sec"]},
        "asset_verification": {"returncode": asset_res["returncode"], "output": asset_res["stdout_tail"]},
        "import_checks": import_results,
        "pytest": {
            "collected": collected or (passed + failed + skipped),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "returncode": pytest_res["returncode"],
            "elapsed_sec": pytest_res["elapsed_sec"],
            "summary": pytest_res["stdout_tail"].splitlines()[-1] if pytest_res["stdout_tail"] else "",
        },
        "app_startup": {
            "port": test_port,
            "returncode": startup_res["returncode"],
            "stdout": startup_res["stdout_tail"],
        },
        "git_status_after_run": git_clean_res["stdout_tail"],
        "git_clean": git_clean_res["stdout_tail"].strip() == "",
        "overall_status": "SOURCE_PACKAGING_COMPLETE" if all_ok else "FRESH_CLONE_VERIFICATION_FAILED",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    # Clean up temporary clone directory after recording results
    shutil.rmtree(clone_dir, ignore_errors=True)
    print("\nFRESH_CLONE_STATUS:", report["overall_status"])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
