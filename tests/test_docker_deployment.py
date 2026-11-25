"""
tests/test_docker_deployment.py
===============================
Functional validation tests for Docker deployment configuration, docker-compose syntax,
environment variable overrides, volume persistence pathways, and healthcheck contracts.
"""

import os
import yaml
import pytest
from fastapi.testclient import TestClient

from dashboard.api import app, inject_dependencies
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from system_health.health_monitor import HealthMonitor
from dashboard.server import start_system
from analytics.db import AnalyticsDB


def test_dockerfile_structure_and_semantics():
    """Verify Dockerfile contains required production deployment declarations."""
    dockerfile_path = os.path.join(os.path.dirname(__file__), "..", "Dockerfile")
    assert os.path.exists(dockerfile_path), "Dockerfile must exist in project root"
    
    with open(dockerfile_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
        
    # Check base image
    assert any(line.startswith("FROM python:") for line in lines), "Must use official Python base image"
    
    # Check non-root user creation and switch
    assert any("useradd" in line for line in lines), "Must create a dedicated non-root user"
    assert any(line.startswith("USER ") for line in lines), "Must switch to non-root user"
    
    # Check Port exposure
    assert any(line.startswith("EXPOSE 8000") for line in lines), "Must expose port 8000"
    
    # Check Healthcheck instruction
    assert any(line.startswith("HEALTHCHECK") for line in lines), "Must declare container HEALTHCHECK"
    
    # Check Entrypoint / CMD
    assert any('CMD ["python", "dashboard/server.py"]' in line or "dashboard/server.py" in line for line in lines), \
        "CMD must execute dashboard/server.py"


def test_docker_compose_structure_and_volumes():
    """Verify docker-compose.yml service definitions, healthcheck, and volume configuration."""
    compose_path = os.path.join(os.path.dirname(__file__), "..", "docker-compose.yml")
    assert os.path.exists(compose_path), "docker-compose.yml must exist in project root"
    
    with open(compose_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    assert "services" in config, "docker-compose must declare services"
    assert "traffic-controller" in config["services"], "Must declare traffic-controller service"
    
    svc = config["services"]["traffic-controller"]
    assert "8000:8000" in svc.get("ports", []), "Must map port 8000"
    
    # Check environment variables
    env = svc.get("environment", [])
    env_dict = {}
    for item in env:
        if "=" in item:
            k, v = item.split("=", 1)
            env_dict[k] = v
            
    assert env_dict.get("PORT") == "8000"
    assert env_dict.get("DATA_DIR") == "/app/data"
    assert env_dict.get("DB_PATH") == "/app/data/analytics.db"
    
    # Check persistent volumes
    volumes = svc.get("volumes", [])
    assert any("traffic_data:/app/data" in v for v in volumes), "Must mount persistent volume for /app/data"
    assert "volumes" in config and "traffic_data" in config["volumes"], "Must declare traffic_data top-level volume"


def test_dockerignore_rules():
    """Verify .dockerignore excludes temporary and build artifacts."""
    dockerignore_path = os.path.join(os.path.dirname(__file__), "..", ".dockerignore")
    assert os.path.exists(dockerignore_path), ".dockerignore must exist"
    
    with open(dockerignore_path, "r", encoding="utf-8") as f:
        ignored = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
        
    assert ".git" in ignored
    assert "__pycache__" in ignored
    assert ".pytest_cache" in ignored
    assert "data/*.db" in ignored


def test_healthcheck_endpoint_contract():
    """Functional test verifying the /api/state endpoint returns valid status for Docker healthcheck."""
    clock = SimulationClock()
    decision_store = DecisionStore(ttl_sec=2.0)
    health_monitor = HealthMonitor(maxlen=1000)
    signal_controller = SignalStateMachine(initial_road=1)
    
    inject_dependencies(clock, health_monitor, decision_store, signal_controller)
    client = TestClient(app)
    
    response = client.get("/api/state")
    assert response.status_code == 200
    data = response.json()
    assert "system_mode" in data
    assert "signal" in data
    assert "telemetry" in data


def test_start_system_with_custom_db_path(tmp_path):
    """Test start_system initializes AnalyticsLogger to custom mounted DB path."""
    test_db = str(tmp_path / "custom_data" / "analytics.db")
    
    pipeline, control_thread = start_system(mode="MOCK_ONLY", db_path=test_db)
    
    try:
        assert getattr(pipeline, "analytics_logger", None) is not None
        assert os.path.exists(os.path.dirname(test_db)), "Must create parent directory for custom db"
        
        # Verify schema is created
        db = AnalyticsDB(test_db)
        db.connect()
        rows = db.execute_query("SELECT name FROM sqlite_master WHERE type='table'")
        table_names = [r["name"] for r in rows]
        assert "road_state_log" in table_names
        assert "signal_transition_log" in table_names
    finally:
        if getattr(pipeline, "analytics_logger", None):
            pipeline.analytics_logger.stop()
        if pipeline is not None and getattr(pipeline, "is_running", False):
            pipeline.stop()
