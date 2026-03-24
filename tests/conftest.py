"""Test configuration and fixtures"""

import sys
import os
import pytest
import fakeredis
from pathlib import Path
from pyspark.sql import SparkSession

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


# ---------------------------------------------------------------------------
# Shared Spark session (session-scoped: one JVM for the whole test run)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def spark():
    """Shared SparkSession for all Spark-based tests."""
    session = (
        SparkSession.builder
        .appName("etl_tests")
        .master("local[1]")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


# ---------------------------------------------------------------------------
# Shared fakeredis client (function-scoped: fresh state per test)
# ---------------------------------------------------------------------------

@pytest.fixture()
def redis_client():
    """Isolated fakeredis client — no live Redis server required."""
    return fakeredis.FakeRedis(decode_responses=True)



# ---------------------------------------------------------------------------
# Other shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_records():
    """Sample records matching the YouTube trending schema shape."""
    return [
        {'id': 1, 'name': 'Apple',  'price': 1.20, 'category': 'Fruit'},
        {'id': 2, 'name': 'Banana', 'price': 0.50, 'category': 'Fruit'},
        {'id': 3, 'name': 'Carrot', 'price': 0.75, 'category': 'Vegetable'},
    ]


@pytest.fixture
def tmp_database(tmp_path):
    """Temporary SQLite database path."""
    return str(tmp_path / 'test.sqlite')


@pytest.fixture
def tmp_log_dir(tmp_path):
    """Temporary logs directory."""
    return str(tmp_path / 'logs')
