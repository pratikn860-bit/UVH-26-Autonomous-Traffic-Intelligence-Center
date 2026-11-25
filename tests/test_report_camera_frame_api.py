"""
tests/test_report_camera_frame_api.py
======================================
Confirms the single production signature exists for report_camera_frame and
no type-dispatch branch remains.
"""

import inspect
from system_health.health_monitor import HealthMonitor


def test_production_signature():
    """Confirms report_camera_frame has one unambiguous production signature."""
    sig = inspect.signature(HealthMonitor.report_camera_frame)
    params = list(sig.parameters.values())
    
    # Should be: self, timestamp, resolution=None, fps=0.0
    assert params[1].name == "timestamp"
    assert params[1].annotation == 'float' or params[1].annotation == inspect.Parameter.empty
    assert params[2].name == "resolution"
    assert params[3].name == "fps"
    
    # Should NOT have *args or **kwargs
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_varkwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    
    assert not has_varargs
    assert not has_varkwargs
