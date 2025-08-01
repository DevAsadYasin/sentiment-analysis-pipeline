"""Test configuration and fixtures."""

import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)

@pytest.fixture
def sample_csv_data():
    """Sample CSV data for testing."""
    return """Text,Score
"This product is amazing!",5
"Terrible quality, disappointed.",1
"It's okay, nothing special.",3
"Excellent service and delivery!",5
"Worst purchase ever made.",1
"""

@pytest.fixture
def sample_csv_file(temp_dir, sample_csv_data):
    """Create a sample CSV file for testing."""
    csv_file = temp_dir / "sample.csv"
    csv_file.write_text(sample_csv_data)
    return csv_file

@pytest.fixture(autouse=True)
def reset_prometheus_registry():
    """Reset Prometheus registry before each test."""
    try:
        from prometheus_client import REGISTRY
        collectors = list(REGISTRY._collector_to_names.keys())
        for collector in collectors:
            try:
                REGISTRY.unregister(collector)
            except KeyError:
                pass
    except ImportError:
        pass
    
    yield
    
    try:
        from prometheus_client import REGISTRY
        collectors = list(REGISTRY._collector_to_names.keys())
        for collector in collectors:
            try:
                REGISTRY.unregister(collector)
            except KeyError:
                pass
    except ImportError:
        pass
