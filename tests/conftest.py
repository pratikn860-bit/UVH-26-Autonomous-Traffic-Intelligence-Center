"""
tests/conftest.py
=================
Pytest-only fixture isolating legacy unauthenticated dashboard tests from Step 15 auth.

Production authentication remains fail-closed by default (UVH_DISABLE_AUTH is NEVER
set by runtime scripts or dashboard/server.py). Step 15 auth tests explicitly clear
UVH_DISABLE_AUTH to test full real authentication enforcement.
"""

import os
import pytest


@pytest.fixture(autouse=True)
def _legacy_test_auth_bypass(request, monkeypatch):
    """Enable test-only UVH_DISABLE_AUTH=1 for legacy tests unless module tests Step 15 auth."""
    module_name = os.path.basename(str(getattr(request.node, "fspath", "")))
    if module_name == "test_step15_dashboard_auth.py":
        monkeypatch.delenv("UVH_DISABLE_AUTH", raising=False)
    else:
        monkeypatch.setenv("UVH_DISABLE_AUTH", "1")
