"""Tests for PySpark load module"""

import pytest
import tempfile
import shutil
from pathlib import Path
from pyspark.sql import types as T
from src.load import save_to_parquet, save_to_jdbc, upsert_to_jdbc

# spark fixture is provided by conftest.py (session-scoped)

@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing"""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_data(spark):
    """Create sample DataFrame for testing"""
    data = [
        (1, "Product A", 10.0, "hash1"),
        (2, "Product B", 20.0, "hash2"),
        (3, "Product C", 30.0, "hash3")
    ]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True),
        T.StructField("value", T.DoubleType(), True),
        T.StructField("meta_row_hash", T.StringType(), True)
    ])
    
    return spark.createDataFrame(data, schema=schema)


def test_save_to_parquet(spark, sample_data, temp_dir):
    """Test saving DataFrame to Parquet format"""
    output_path = f"{temp_dir}/test_parquet"
    
    # Save to Parquet
    save_to_parquet(sample_data, path=output_path, mode='overwrite')
    
    # Read back and verify
    df_read = spark.read.parquet(output_path)
    assert df_read.count() == 3
    assert set(df_read.columns) == set(sample_data.columns)


def test_save_to_parquet_with_partitioning(spark, temp_dir):
    """Test saving DataFrame to Parquet with partitioning"""
    data = [
        (1, "A", "2026-01-01"),
        (2, "B", "2026-01-01"),
        (3, "C", "2026-01-02")
    ]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True),
        T.StructField("date", T.StringType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    output_path = f"{temp_dir}/test_partitioned"
    
    # Save with partitioning
    save_to_parquet(df, path=output_path, mode='overwrite', partition_by=['date'])
    
    # Verify partitions exist
    partition_dirs = list(Path(output_path).glob("date=*"))
    assert len(partition_dirs) >= 2  # Should have at least 2 partitions


def test_save_to_parquet_compression(spark, sample_data, temp_dir):
    """Test saving DataFrame with different compression"""
    output_path = f"{temp_dir}/test_compressed"
    
    # Save with gzip compression
    save_to_parquet(sample_data, path=output_path, mode='overwrite', compression='gzip')
    
    # Verify file was created
    assert Path(output_path).exists()
    
    # Read back and verify data integrity
    df_read = spark.read.parquet(output_path)
    assert df_read.count() == sample_data.count()


def test_save_to_jdbc_sqlite(spark, sample_data, temp_dir):
    """Test saving DataFrame to SQLite via JDBC"""
    db_path = f"{temp_dir}/test.db"
    jdbc_url = f"jdbc:sqlite:{db_path}"
    
    # Save to JDBC
    save_to_jdbc(sample_data, jdbc_url=jdbc_url, table_name="test_table", mode='overwrite')
    
    # Verify database file was created
    assert Path(db_path).exists()
    
    # Read back and verify
    df_read = spark.read.jdbc(url=jdbc_url, table="test_table", properties={})
    assert df_read.count() == 3


def test_upsert_to_jdbc_new_table(spark, sample_data, temp_dir):
    """Test upserting DataFrame to a new table"""
    db_path = f"{temp_dir}/test_upsert.db"
    jdbc_url = f"jdbc:sqlite:{db_path}"
    
    # Upsert to new table (should create it)
    upsert_to_jdbc(sample_data, jdbc_url=jdbc_url, table_name="upsert_table", 
                   primary_key='meta_row_hash', spark=spark)
    
    # Read back and verify
    df_read = spark.read.jdbc(url=jdbc_url, table="upsert_table", properties={})
    assert df_read.count() == 3


def test_upsert_to_jdbc_existing_table(spark, temp_dir):
    """Test upserting DataFrame to an existing table"""
    db_path = f"{temp_dir}/test_upsert2.db"
    jdbc_url = f"jdbc:sqlite:{db_path}"
    
    # Initial data
    data1 = [
        (1, "Product A", 10.0, "hash1"),
        (2, "Product B", 20.0, "hash2")
    ]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True),
        T.StructField("value", T.DoubleType(), True),
        T.StructField("meta_row_hash", T.StringType(), True)
    ])
    
    df1 = spark.createDataFrame(data1, schema=schema)
    upsert_to_jdbc(df1, jdbc_url=jdbc_url, table_name="upsert_test", 
                   primary_key='meta_row_hash', spark=spark)
    
    # New data with one updated record and one new record
    data2 = [
        (2, "Product B Updated", 25.0, "hash2"),  # Updated
        (3, "Product C", 30.0, "hash3")            # New
    ]
    df2 = spark.createDataFrame(data2, schema=schema)
    upsert_to_jdbc(df2, jdbc_url=jdbc_url, table_name="upsert_test", 
                   primary_key='meta_row_hash', spark=spark)
    
    # Read back and verify
    df_result = spark.read.jdbc(url=jdbc_url, table="upsert_test", properties={})
    
    # Should have 3 records total (1 original, 1 updated, 1 new)
    assert df_result.count() == 3
    
    # Verify the updated record has new values
    updated_record = df_result.filter(df_result.meta_row_hash == "hash2").collect()[0]
    assert updated_record['name'] == "Product B Updated"
    assert updated_record['value'] == 25.0


def test_save_empty_dataframe_raises_error(spark, temp_dir):
    """Test that saving an empty DataFrame raises an error"""
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True)
    ])
    
    empty_df = spark.createDataFrame([], schema=schema)
    output_path = f"{temp_dir}/test_empty"
    
    # Should raise ValueError
    with pytest.raises(ValueError, match="Cannot save empty DataFrame"):
        save_to_parquet(empty_df, path=output_path)


def test_upsert_without_primary_key_raises_error(spark, temp_dir):
    """Test that upserting without primary key column raises an error"""
    data = [(1, "A"), (2, "B")]
    schema = T.StructType([
        T.StructField("id", T.IntegerType(), True),
        T.StructField("name", T.StringType(), True)
    ])
    
    df = spark.createDataFrame(data, schema=schema)
    db_path = f"{temp_dir}/test_error.db"
    jdbc_url = f"jdbc:sqlite:{db_path}"
    
    # Should raise ValueError because 'meta_row_hash' column doesn't exist
    with pytest.raises(ValueError, match="Primary key column"):
        upsert_to_jdbc(df, jdbc_url=jdbc_url, table_name="test", 
                      primary_key='meta_row_hash', spark=spark)
