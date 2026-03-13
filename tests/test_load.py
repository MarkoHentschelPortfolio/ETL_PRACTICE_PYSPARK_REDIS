"""Tests for load module — empty-guard and write behaviour.

Full happy-path tests for save_to_parquet and upsert_to_jdbc live in
test_load_spark.py.  This file covers ValueError guards, append mode,
and the save_to_delta writer path.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from pyspark.sql import types as T
from src.load import save_to_parquet, save_to_delta

# spark fixture is provided by conftest.py (session-scoped)


@pytest.fixture
def sample_df(spark):
    data = [(1, "A", 10.0), (2, "B", 20.0), (3, "C", 30.0)]
    schema = T.StructType([
        T.StructField("id",    T.IntegerType(), True),
        T.StructField("name",  T.StringType(),  True),
        T.StructField("value", T.DoubleType(),  True),
    ])
    return spark.createDataFrame(data, schema=schema)


@pytest.fixture
def temp_dir():
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path)


# ---------------------------------------------------------------------------
# Empty-DataFrame guards
# ---------------------------------------------------------------------------

def test_save_to_parquet_empty_raises(spark, temp_dir):
    """save_to_parquet raises ValueError for an empty DataFrame."""
    empty = spark.createDataFrame([], T.StructType([T.StructField("id", T.IntegerType())]))
    with pytest.raises(ValueError, match="empty"):
        save_to_parquet(empty, path=f"{temp_dir}/out")


def test_save_to_delta_empty_raises(spark, temp_dir):
    """save_to_delta raises ValueError for an empty DataFrame."""
    empty = spark.createDataFrame([], T.StructType([T.StructField("id", T.IntegerType())]))
    with pytest.raises(ValueError, match="empty"):
        save_to_delta(empty, path=f"{temp_dir}/delta_out")


# ---------------------------------------------------------------------------
# Write behaviour
# ---------------------------------------------------------------------------

def test_save_to_parquet_round_trip(spark, sample_df, temp_dir):
    """Rows written to Parquet can be read back with the same count."""
    out = f"{temp_dir}/parquet_out"
    save_to_parquet(sample_df, path=out, mode='overwrite')
    assert spark.read.parquet(out).count() == sample_df.count()


def test_save_to_parquet_append_doubles_rows(spark, sample_df, temp_dir):
    """Two writes in append mode produce twice the original row count."""
    out = f"{temp_dir}/parquet_append"
    save_to_parquet(sample_df, path=out, mode='overwrite')
    save_to_parquet(sample_df, path=out, mode='append')
    assert spark.read.parquet(out).count() == sample_df.count() * 2
