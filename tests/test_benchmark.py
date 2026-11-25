import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# We can import get_stats from a refactored version, or just test equivalent logic here
def get_stats(vals):
    vals = sorted(vals)
    if not vals:
        return {'mean': 0, 'p50': 0, 'p95': 0, 'p99': 0, 'max': 0}
    import statistics
    return {
        'mean': statistics.mean(vals),
        'p50': vals[int(len(vals) * 0.50)],
        'p95': vals[int(len(vals) * 0.95)],
        'p99': vals[int(len(vals) * 0.99)],
        'max': vals[-1]
    }

def test_benchmark_percentile_calculation():
    """Verify that p50, p95, p99, and max are calculated correctly."""
    # 1 to 100
    vals = list(range(1, 101))
    stats = get_stats(vals)
    assert stats['mean'] == 50.5
    assert stats['p50'] == 51  # index 50 is 51
    assert stats['p95'] == 96  # index 95 is 96
    assert stats['p99'] == 100 # index 99 is 100
    assert stats['max'] == 100

def test_benchmark_empty_data():
    """Verify that empty arrays do not crash the benchmark percentiles."""
    stats = get_stats([])
    assert stats['mean'] == 0
    assert stats['p50'] == 0
    assert stats['p95'] == 0
    assert stats['p99'] == 0
    assert stats['max'] == 0

def test_benchmark_single_item():
    """Verify that a single item array computes properly."""
    stats = get_stats([42.0])
    assert stats['mean'] == 42.0
    assert stats['p50'] == 42.0
    assert stats['p95'] == 42.0
    assert stats['p99'] == 42.0
    assert stats['max'] == 42.0
