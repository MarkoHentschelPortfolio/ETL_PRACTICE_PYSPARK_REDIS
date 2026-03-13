"""Unit tests for DataTransformer — apply_dtypes and edge cases.

The main happy-path tests (standardize, dedup, missing values, metadata,
full pipeline) live in test_transform_spark.py.
This file focuses on type coercion behaviour and boundary conditions.
"""

import pytest
from pyspark.sql import types as T
from src.transform import DataTransformer

# spark fixture is provided by conftest.py (session-scoped)


@pytest.fixture
def dtype_config():
    return {
        'dtype_map': {'rank': 'int', 'score': 'float', 'label': 'string'},
        'fill_map': {},
        'exclude_cols': [],
    }


def test_apply_dtypes_int_cast(spark, dtype_config):
    """Integer strings are cast to LongType."""
    df = spark.createDataFrame([("1",), ("42",)], ["rank"])
    result = DataTransformer(spark=spark, config=dtype_config).apply_dtypes(df)
    assert result.schema["rank"].dataType == T.LongType()


def test_apply_dtypes_empty_string_becomes_null(spark, dtype_config):
    """Empty strings in numeric columns become NULL rather than raising."""
    df = spark.createDataFrame([("1",), ("",), (None,)], ["rank"])
    result = DataTransformer(spark=spark, config=dtype_config).apply_dtypes(df)
    null_count = result.filter(result.rank.isNull()).count()
    assert null_count == 2  # empty string + None both become NULL


def test_apply_dtypes_float_cast(spark, dtype_config):
    """Float strings are cast to DoubleType."""
    df = spark.createDataFrame([("1.5",), ("99.9",)], ["score"])
    result = DataTransformer(spark=spark, config=dtype_config).apply_dtypes(df)
    assert result.schema["score"].dataType == T.DoubleType()


def test_apply_dtypes_unknown_column_skipped(spark, dtype_config):
    """Columns in dtype_map absent from the DataFrame are silently skipped."""
    df = spark.createDataFrame([("x",)], ["label"])
    # 'rank' and 'score' don't exist in df — should not raise
    result = DataTransformer(spark=spark, config=dtype_config).apply_dtypes(df)
    assert "label" in result.columns


def test_handle_missing_values_drop(spark):
    """drop strategy removes rows that contain any NULL."""
    config = {'fill_map': {}, 'dtype_map': {}, 'exclude_cols': []}
    df = spark.createDataFrame([(1, "a"), (2, None), (3, "c")], ["id", "name"])
    result = DataTransformer(spark=spark, config=config).handle_missing_values(df, strategy='drop')
    assert result.count() == 2


def test_add_metadata_hash_is_deterministic(spark):
    """Identical rows always produce the same meta_row_hash."""
    config = {'fill_map': {}, 'dtype_map': {}, 'exclude_cols': []}
    df = spark.createDataFrame([(1, "hello")], ["id", "name"])
    t = DataTransformer(spark=spark, config=config)
    h1 = t.add_metadata(df).select("meta_row_hash").collect()[0][0]
    h2 = t.add_metadata(df).select("meta_row_hash").collect()[0][0]
    assert h1 == h2


def test_add_metadata_md5_length(spark):
    """MD5 algorithm produces a 32-character hex string."""
    config = {'fill_map': {}, 'dtype_map': {}, 'exclude_cols': []}
    df = spark.createDataFrame([(1, "x")], ["id", "val"])
    result = DataTransformer(spark=spark, config=config).add_metadata(df, hash_algorithm='md5')
    assert len(result.select("meta_row_hash").collect()[0][0]) == 32
