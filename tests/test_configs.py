"""
tests/test_configs.py
=====================
Configuration pinning tests to prevent silent drift of parameters in Phase 5 and beyond.
"""

import math
from configs.constants import ROAD_LOAD_WEIGHTS, EMERGENCY_CLASS_OFFSET
import yaml
import os

def load_yaml(filename):
    path = os.path.join(os.path.dirname(__file__), "..", "configs", filename)
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def test_constants_pinning():
    # ROAD_LOAD_WEIGHTS
    assert ROAD_LOAD_WEIGHTS == {
        'pce': 0.35,
        'queue': 0.25,
        'waiting': 0.20,
        'congestion': 0.20
    }
    
    # EMERGENCY_CLASS_OFFSET
    assert EMERGENCY_CLASS_OFFSET == 100

def test_signal_timing_pinning():
    """Prove the Phase 7 engineering decisions for green bounds are preserved."""
    data = load_yaml("signal_timing.yaml")
    signal = data['signal']
    
    # These are Phase 7 engineering decisions (Approved 2026-08-24), NOT Phase 0 values
    assert signal['green_min_sec'] == 15.0
    assert signal['green_max_sec'] == 15.0
    
    # These are frozen Phase 0 values
    assert signal['yellow_sec'] == 3.0
    assert signal['all_red_clearance_sec'] == 2.0

def test_pce_mapping_pinning():
    from tracking.road_metrics import PCE_MAPPING
    assert PCE_MAPPING == {
        0: 1.0,  # Hatchback
        1: 1.0,  # Sedan
        2: 1.0,  # SUV
        3: 1.0,  # MUV
        4: 3.0,  # Bus
        5: 3.0,  # Truck
        6: 0.75, # Three-wheeler
        7: 0.5,  # Two-wheeler
        8: 1.5,  # LCV
        9: 2.0, # Mini-bus
        10: 2.0, # Tempo-traveller
        11: 0.2, # Bicycle
        12: 1.5,  # Van
        13: 1.0  # Others
    }

def test_emergency_category_mapping_pinning():
    """Prove the canonical mapping from integer category_id to human-readable strings."""
    from schemas.contracts import EMERGENCY_CATEGORY_MAPPING
    
    assert EMERGENCY_CATEGORY_MAPPING[100] == "ambulance"
    assert EMERGENCY_CATEGORY_MAPPING[101] == "fire_engine"
    assert EMERGENCY_CATEGORY_MAPPING[102] == "police"
    assert len(EMERGENCY_CATEGORY_MAPPING) == 3

def test_health_thresholds_pinning():
    data = load_yaml("health_thresholds.yaml")
    health = data['health']
    
    assert health['camera_timeout_sec'] == 60.0
    assert health['max_consecutive_model_failures'] == 5
    assert health['critical_model_name'] == "yolov11s"
    assert health['emergency_event_ttl_sec'] == 15.0
    assert health['degraded_drop_rate_threshold'] == 0.15
    assert health['frame_drop_rate_window'] == 300
    assert health['degraded_queue_stall_sec'] == 5.0
    assert health['queue_max_capacity'] == 100
    assert health['degraded_decision_stall_sec'] == 60.0

def test_control_pinning():
    data = load_yaml("control.yaml")
    control = data['control']
    
    assert control['control_loop_hz'] == 20.0
    assert control['traffic_state_ttl_sec'] == 2.0
    assert control['score_hysteresis_margin'] == 0.1
    assert control['max_consecutive_priority'] == 2



def test_models_pinning():
    data = load_yaml("models.yaml")
    backbones = data['backbones']['dual_inference']
    
    assert backbones['emergency_conf'] == 0.6
    assert backbones['traffic_conf'] == 0.25
    assert backbones['max_dim'] == 416
    assert backbones['x_model_validation_interval_frames'] == 30
    assert backbones['dense_scene_threshold'] == 0.8

def test_video_pipeline_pinning():
    """Prove the video pipeline configuration loads."""
    data = load_yaml("video_pipeline.yaml")
    assert data["pipeline"]["frame_buffer_capacity"] == 2
    assert data["pipeline"]["x_model_validation_interval_frames"] == 30
    assert data["pipeline"]["dense_scene_threshold"] == 0.8
