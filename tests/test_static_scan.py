import os
import glob

def test_get_stats_not_used_in_control_path():
    """Verify that get_stats() is not used anywhere in the control package.
    Only get_snapshot() is permitted for system behavior."""
    control_dir = os.path.join(os.path.dirname(__file__), "..", "control")
    
    violations = []
    for filepath in glob.glob(os.path.join(control_dir, "*.py")):
        with open(filepath, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if "get_stats" in line:
                    violations.append(f"{os.path.basename(filepath)}:{i+1}")
                    
    assert len(violations) == 0, f"get_stats() found in control path: {violations}. Use get_snapshot() instead."
