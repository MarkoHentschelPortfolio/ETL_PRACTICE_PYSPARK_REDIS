"""Load module: Save data to various storage backends using PySpark"""

import logging
from typing import Optional
from pathlib import Path
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)


def save_to_delta(
    df: DataFrame,
    path: str,
    mode: str = 'overwrite',
    partition_by: Optional[list] = None,
    merge_schema: bool = True
) -> None:
    """
    Save DataFrame to Delta Lake format (best practice for PySpark).
    
    Args:
        df: Spark DataFrame to save
        path: File path or Delta table location
        mode: Save mode ('overwrite', 'append', 'error', 'ignore')
        partition_by: Optional list of columns to partition by
        merge_schema: Whether to merge schema on write
        
    Raises:
        ValueError: If DataFrame is empty
        Exception: If write operation fails
    """
    row_count = df.count()  # materialise once — reused for guard + log
    if row_count == 0:
        raise ValueError("Cannot save empty DataFrame")

    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        writer = df.write.format("delta").mode(mode)

        if merge_schema:
            writer = writer.option("mergeSchema", "true")

        if partition_by:
            writer = writer.partitionBy(*partition_by)

        writer.save(path)

        logger.info(f"Saved {row_count} rows to Delta table at {path}")

    except Exception as e:
        logger.error(f"Failed to save DataFrame to Delta format at {path}: {e}")
        raise


def save_to_parquet(
    df: DataFrame,
    path: str,
    mode: str = 'overwrite',
    partition_by: Optional[list] = None,
    compression: str = 'snappy'
) -> None:
    """
    Save DataFrame to Parquet format.
    
    Args:
        df: Spark DataFrame to save
        path: File path for Parquet files
        mode: Save mode ('overwrite', 'append', 'error', 'ignore')
        partition_by: Optional list of columns to partition by
        compression: Compression codec ('none', 'snappy', 'gzip', 'lzo', 'brotli', 'lz4', 'zstd')
        
    Raises:
        ValueError: If DataFrame is empty
        Exception: If write operation fails
    """
    row_count = df.count()  # materialise once — reused for guard + log
    if row_count == 0:
        raise ValueError("Cannot save empty DataFrame")

    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        writer = df.write.format("parquet").mode(mode).option("compression", compression)

        if partition_by:
            writer = writer.partitionBy(*partition_by)

        writer.save(path)

        logger.info(f"Saved {row_count} rows to Parquet at {path}")

    except Exception as e:
        logger.error(f"Failed to save DataFrame to Parquet at {path}: {e}")
        raise


def save_to_jdbc(
    df: DataFrame,
    jdbc_url: str,
    table_name: str,
    mode: str = 'overwrite',
    properties: Optional[dict] = None
) -> None:
    """
    Save DataFrame to database via JDBC.
    
    Args:
        df: Spark DataFrame to save
        jdbc_url: JDBC connection URL (e.g., 'jdbc:sqlite:data/mydb.sqlite')
        table_name: Target table name
        mode: Save mode ('overwrite', 'append', 'error', 'ignore')
        properties: JDBC connection properties (user, password, driver, etc.)
        
    Raises:
        ValueError: If DataFrame is empty
        Exception: If write operation fails
    """
    row_count = df.count()  # materialise once — reused for guard + log
    if row_count == 0:
        raise ValueError("Cannot save empty DataFrame")

    try:
        # Default properties for SQLite
        props = properties or {}
        if 'driver' not in props and 'sqlite' in jdbc_url.lower():
            props['driver'] = 'org.sqlite.JDBC'

        df.write.jdbc(url=jdbc_url, table=table_name, mode=mode, properties=props)

        logger.info(f"Saved {row_count} rows to {jdbc_url} table {table_name} (mode={mode})")

    except Exception as e:
        logger.error(f"Failed to save DataFrame to JDBC {jdbc_url} table {table_name}: {e}")
        raise


def upsert_to_jdbc(
    df: DataFrame,
    jdbc_url: str,
    table_name: str,
    primary_key: str = 'meta_row_hash',
    properties: Optional[dict] = None,
    spark: Optional[SparkSession] = None
) -> None:
    """
    Upsert DataFrame to database via JDBC using hash-based deduplication.
    
    This function performs an upsert operation by:
    1. Reading existing data from the table
    2. Identifying new and updated records based on primary_key (typically meta_row_hash)
    3. Deleting old records that will be updated
    4. Appending all records from the DataFrame
    
    Args:
        df: Spark DataFrame to save (must contain primary_key column)
        jdbc_url: JDBC connection URL
        table_name: Target table name
        primary_key: Column to use for deduplication (default: 'meta_row_hash')
        properties: JDBC connection properties
        spark: SparkSession instance (if None, uses df.sparkSession)
        
    Raises:
        ValueError: If DataFrame is empty or missing primary_key column
        Exception: If write operation fails
    """
    row_count = df.count()  # materialise once — reused for guard + log
    if row_count == 0:
        raise ValueError("Cannot save empty DataFrame")

    if primary_key not in df.columns:
        raise ValueError(f"Primary key column '{primary_key}' not found in DataFrame")
    
    try:
        spark = spark or df.sparkSession
        
        # Default properties
        props = properties or {}
        if 'driver' not in props and 'sqlite' in jdbc_url.lower():
            props['driver'] = 'org.sqlite.JDBC'
        
        # Try to read existing table
        try:
            existing_df = spark.read.jdbc(url=jdbc_url, table=table_name, properties=props)
            
            # Get hashes from new data
            new_hashes = df.select(primary_key).distinct()
            
            # Filter out existing records that match new hashes
            existing_df_filtered = existing_df.join(
                new_hashes,
                on=primary_key,
                how='left_anti'  # Keep only records NOT in new data
            )
            
            # Union filtered existing data with new data (upsert)
            result_df = existing_df_filtered.unionByName(df, allowMissingColumns=True)
            
            # Overwrite table with merged data
            result_df.write.jdbc(url=jdbc_url, table=table_name, mode='overwrite', properties=props)
            
            logger.info(f"Upserted {row_count} rows to {table_name}")
            
        except Exception as read_error:
            # Table doesn't exist or can't be read, just write the data
            logger.info(f"Table {table_name} doesn't exist or can't be read, creating new: {read_error}")
            df.write.jdbc(url=jdbc_url, table=table_name, mode='overwrite', properties=props)
            logger.info(f"Created table {table_name} with {row_count} rows")
        
    except Exception as e:
        logger.error(f"Failed to upsert DataFrame to {jdbc_url} table {table_name}: {e}")
        raise


def save_to_s3(
    df: DataFrame,
    s3_path: str,
    file_format: str = 'parquet',
    mode: str = 'overwrite',
    partition_by: Optional[list] = None
) -> None:
    """
    Save DataFrame to AWS S3.
    
    Args:
        df: Spark DataFrame to save
        s3_path: S3 path (e.g., 's3a://bucket-name/path/to/data')
        file_format: File format ('parquet', 'csv', 'json', 'delta')
        mode: Save mode ('overwrite', 'append', 'error', 'ignore')
        partition_by: Optional list of columns to partition by
        
    Raises:
        ValueError: If DataFrame is empty
        Exception: If write operation fails
    """
    row_count = df.count()  # materialise once — reused for guard + log
    if row_count == 0:
        raise ValueError("Cannot save empty DataFrame")

    try:
        writer = df.write.format(file_format).mode(mode)

        if partition_by:
            writer = writer.partitionBy(*partition_by)

        writer.save(s3_path)

        logger.info(f"Saved {row_count} rows to {s3_path} (format: {file_format})")

    except Exception as e:
        logger.error(f"Failed to save DataFrame to S3: {e}")
        raise


def read_from_s3(
    spark: SparkSession,
    s3_path: str,
    file_format: str = 'parquet'
) -> DataFrame:
    """
    Read data from S3 into DataFrame.
    
    Args:
        spark: SparkSession instance
        s3_path: S3 path (e.g., 's3a://bucket-name/path/to/data')
        file_format: File format ('parquet', 'csv', 'json', 'delta')
        
    Returns:
        Spark DataFrame
    """
    try:
        df = spark.read.format(file_format).load(s3_path)
        logger.info(f"Read data from {s3_path} (format: {file_format})")
        return df
        
    except Exception as e:
        logger.error(f"Failed to read from S3: {e}")
        raise
