import pytest
import ast
import os
from unittest.mock import patch
from control.main_loop import control_loop
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from system_health.health_monitor import NullHealthMonitor
from analytics.logger import AnalyticsLogger

def test_static_hotpath_audit():
    """Test 21: zero synchronous DB calls in control hot path (static check)."""
    control_dir = os.path.join(os.path.dirname(__file__), "..", "control")
    
    forbidden_terms = ["sqlite3", "connect", "executemany", "INSERT", "commit"]
    
    for root, _, files in os.walk(control_dir):
        for file in files:
            if file.endswith(".py"):
                path = os.path.join(root, file)
                with open(path, "r") as f:
                    content = f.read()
                    
                # Basic string search
                for term in forbidden_terms:
                    if term in content:
                        pytest.fail(f"Found forbidden term '{term}' in {path}. Hot path must not contain DB logic.")
                        
                # AST check for imports
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for name in node.names:
                            if name.name == "sqlite3":
                                pytest.fail(f"Found sqlite3 import in {path}")
                    elif isinstance(node, ast.ImportFrom):
                        if node.module == "sqlite3":
                            pytest.fail(f"Found sqlite3 import in {path}")

def test_runtime_hotpath_instrumentation(tmp_path):
    """Test 21: zero synchronous DB calls in control hot path (runtime check)."""
    
    db_path = str(tmp_path / "test.db")
    logger = AnalyticsLogger(db_path, max_buffer_size=10, flush_batch_size=1)
    
    # Do not start logger to ensure no background threads accidentally trigger the mock
    
    clock = SimulationClock()
    ds = DecisionStore()
    hm = NullHealthMonitor()
    sm = SignalStateMachine()
    
    run_state = [True, False]
    
    with patch('sqlite3.connect') as mock_connect:
        control_loop(
            clock=clock, 
            decision_store=ds, 
            health_monitor=hm, 
            signal_controller=sm, 
            system_running=lambda: run_state.pop(0), 
            sleep_fn=lambda x: None,
            analytics_logger=logger
        )
        
        mock_connect.assert_not_called()
