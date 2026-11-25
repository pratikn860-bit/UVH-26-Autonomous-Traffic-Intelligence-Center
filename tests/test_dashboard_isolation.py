"""
tests/test_dashboard_isolation.py
=================================
Ensures the dashboard layer is strictly isolated from core traffic control logic.
Proves the dashboard does not regenerate decisions, fairness, or emergency logic.

Checks ALL FOUR forbidden components:
  1. FairnessScheduler
  2. EmergencyManager
  3. SignalStateMachine
  4. RoadLoadEngine
"""

import os
import ast
import pytest


def find_imports(filepath):
    imports = set()
    with open(filepath, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
        
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                imports.add(n.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for n in node.names:
                imports.add(f"{module}.{n.name}")
    return imports


def check_no_unauthorized_invocations(filepath):
    """
    AST-walk the file and fail if it calls tick(), request_transition(),
    resolve_signal_decision(), or select_next_road() — state-mutating methods
    that the dashboard must never invoke.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
        
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ("tick", "request_transition", "resolve_signal_decision", "select_next_road"):
                    if "server.py" not in filepath:
                        pytest.fail(f"Unauthorized state mutation call '{node.func.attr}' found in {filepath}")


def test_dashboard_api_isolation():
    dashboard_api_path = os.path.join(os.path.dirname(__file__), "..", "dashboard", "api.py")
    assert os.path.exists(dashboard_api_path), "Dashboard API not found"
    
    imports = find_imports(dashboard_api_path)
    
    # ---- Check forbidden module imports (all 4 components) ----
    forbidden_modules = [
        "decision.fairness_scheduler",      # FairnessScheduler
        "decision.emergency_manager",       # EmergencyManager
        "control.signal_state_machine.SignalStateMachine",  # SignalStateMachine
        "decision.road_load",               # RoadLoadEngine
    ]
    
    for imp in imports:
        for forbidden in forbidden_modules:
            assert forbidden not in imp, f"Dashboard API imports forbidden module {forbidden}: found {imp}"
    
    # ---- Check forbidden class names in executable code (not comments) ----
    with open(dashboard_api_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    # Strip comments and docstrings — only check code lines
    code_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip pure comment lines and docstring delimiters
        if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
            continue
        code_lines.append(line)
    code_content = "".join(code_lines)
    
    forbidden_classes = [
        "FairnessScheduler",
        "EmergencyManager",
        "RoadLoadEngine",
    ]
    for cls_name in forbidden_classes:
        assert cls_name not in code_content, f"Dashboard API references forbidden class {cls_name} in executable code"
    
    # ---- Check forbidden direct method calls ----
    assert "select_next_road" not in code_content
    assert "resolve_signal_decision" not in code_content
    assert "request_transition" not in code_content
    assert "tick(" not in code_content
    
    # ---- AST-walk for unauthorized invocations ----
    check_no_unauthorized_invocations(dashboard_api_path)

