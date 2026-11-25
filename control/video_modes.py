"""
control/video_modes.py
======================
Execution modes for the UVH-26 system, defining the timing behavior.
"""

from typing import Literal

# Modes:
# REALTIME_MODE: Runs at wall-clock speed, uses RealtimeClock.
# REPLAY_MODE: Runs deterministically based on video timestamps, uses SimulationClock.
# OFFLINE_FAST_MODE: Processes frames ASAP, but timestamps strictly follow SimulationClock.
ExecutionMode = Literal["REALTIME_MODE", "REPLAY_MODE", "OFFLINE_FAST_MODE"]

REALTIME_MODE: ExecutionMode = "REALTIME_MODE"
REPLAY_MODE: ExecutionMode = "REPLAY_MODE"
OFFLINE_FAST_MODE: ExecutionMode = "OFFLINE_FAST_MODE"
