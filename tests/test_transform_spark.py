"""Tests for PySpark transform module"""

import pytest
from pyspark.sql import types as T
from src.transform import DataTransformer
from chispa.dataframe_comparer import assert_df_equality

# spark fixture is provided by conftest.py (session-scoped)

@pytest.fixture
def sample_config():
    """Sample configuration for testing"""
    return {
        'fill_map': {
            'value': 0,
            'status': 'unknown'
        },
        'dtype_map': {
            'id': 'int',
            'value': 'float',
            'status': 'string'
        },
        'exclude_cols': ['temp_col']
    }


def test_standardize_columns(spark, sample_config):
    """Test column name standardization"""
    # Create sample data
    data = [
        (1, "Product Name", "Unit Price"),
        (2, "Another Item", "Category-Type")
    ]
    schema = T.StructType([
        T.StructField("ID", T.IntegerType(), True),
        T.StructField("Product Name", T.StringType(), True),
        T.StructField("Unit.Price", T.StringType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    transformer = DataTransformer(spark=spark, config=sample_config)
    
    # Transform
    df_std = transformer.standardize_columns(df)
    
    # Assert
    assert 'id' in df_std.columns
    assert 'product_name' in df_std.columns
    assert 'unit_price' in df_std.columns


def test_remove_duplicates(spark, sample_config):
    """Test removing duplicate rows"""
    data = [
        (1, "A"),
        (2, "B"),
        (2, "B"),
        (3, "C")
    ]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    transformer = DataTransformer(spark=spark, config=sample_config)
    
    # Remove duplicates
    df_clean = transformer.remove_duplicates(df)
    
    # Assert
    assert df_clean.count() == 3


def test_handle_missing_values(spark, sample_config):
    """Test handling missing values with fill strategy"""
    data = [
        (1, 10.0, "active"),
        (2, None, "pending"),
        (3, 30.0, None)
    ]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("value", T.DoubleType(), True),
        T.StructField("status", T.StringType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    transformer = DataTransformer(spark=spark, config=sample_config)
    
    # Handle missing values
    df_clean = transformer.handle_missing_values(df, strategy='fill_value')
    
    # Check that nulls are filled
    null_count = df_clean.filter(df_clean.value.isNull()).count()
    status_null_count = df_clean.filter(df_clean.status.isNull()).count()
    
    assert null_count == 0  # value nulls should be filled with 0
    assert status_null_count == 0  # status nulls should be filled with 'unknown'


def test_drop_columns(spark, sample_config):
    """Test dropping columns"""
    data = [(1, "A", "temp_data")]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True),
        T.StructField("temp_col", T.StringType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    transformer = DataTransformer(spark=spark, config=sample_config)
    
    # Drop columns
    df_clean = transformer.drop_columns(df)
    
    # Assert
    assert 'temp_col' not in df_clean.columns
    assert 'id' in df_clean.columns
    assert 'name' in df_clean.columns


def test_add_metadata(spark, sample_config):
    """Test adding metadata columns"""
    data = [
        (1, "A", 10.0),
        (2, "B", 20.0)
    ]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True),
        T.StructField("value", T.DoubleType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    transformer = DataTransformer(spark=spark, config=sample_config)
    
    # Add metadata
    df_meta = transformer.add_metadata(df, exclude_cols=['id'])
    
    # Assert
    assert 'meta_load_date' in df_meta.columns
    assert 'meta_row_hash' in df_meta.columns
    assert df_meta.count() == 2


def test_get_quality_report(spark, sample_config):
    """Test data quality report generation"""
    data = [
        (1, "A", 10.0),
        (2, "B", None),
        (3, "C", 30.0)
    ]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True),
        T.StructField("value", T.DoubleType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    transformer = DataTransformer(spark=spark, config=sample_config)
    
    # Get quality report
    report = transformer.get_quality_report(df)
    
    # Assert
    assert report['total_rows'] == 3
    assert report['total_columns'] == 3
    assert report['missing_values'] == 1  # One null in 'value'
    assert 'id' in report['columns']
    assert 'name' in report['columns']
    assert 'value' in report['columns']


def test_full_transform_pipeline(spark, sample_config):
    """Test complete transformation pipeline"""
    data = [
        (1, "Product A", 10.0),
        (2, "Product B", None),
        (2, "Product B", None),  # Duplicate
        (3, "Product C", 30.0)
    ]
    schema = T.StructType([
        T.StructField("ID", T.IntegerType(), True),
        T.StructField("Product.Name", T.StringType(), True),
        T.StructField("value", T.DoubleType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    transformer = DataTransformer(spark=spark, config=sample_config)
    
    # Run full transform
    df_result = transformer.transform(df, add_metadata=True)
    
    # Assert
    assert df_result.count() == 3  # Duplicate removed
    assert 'id' in df_result.columns  # Standardized
    assert 'product_name' in df_result.columns  # Standardized with dots removed
    assert 'meta_row_hash' in df_result.columns  # Metadata added
    assert 'meta_load_date' in df_result.columns  # Metadata added
