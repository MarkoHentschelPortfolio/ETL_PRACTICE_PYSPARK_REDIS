"""Spark Session management module to configure and create SparkSession with best practices"""

import logging
from typing import Optional, Dict, Any
from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


def get_spark_session(
    app_name: str = "ETL_Kaggle_Data_PySpark",
    master: Optional[str] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    log_level: str = "WARN"
) -> SparkSession:
    """
    Create or retrieve SparkSession with optimized configurations.
    
    Args:
        app_name: Name of the Spark application
        master: Spark master URL (e.g., 'local[*]', 'spark://host:port')
                If None, uses default (local[*] for local mode)
        config_overrides: Additional Spark configurations to override defaults
        log_level: Spark log level (ALL, DEBUG, INFO, WARN, ERROR, FATAL, OFF)
        
    Returns:
        Configured SparkSession instance
        
    Best Practices Applied:
        - Adaptive Query Execution (AQE) enabled
        - Dynamic partition pruning enabled
        - Broadcast join threshold optimized
        - Memory management tuned
        - Shuffle partitions optimized for local/cluster mode
    """
    # Default optimized configurations
    default_configs = {
        # Adaptive Query Execution for dynamic optimization
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        "spark.sql.adaptive.skewJoin.enabled": "true",
        
        # Dynamic partition pruning
        "spark.sql.optimizer.dynamicPartitionPruning.enabled": "true",
        
        # Broadcast join threshold (10MB - adjust based on your data)
        "spark.sql.autoBroadcastJoinThreshold": "10485760",
        
        # Shuffle partitions (200 is default, adjust for data size)
        # For local mode with small data, use fewer partitions
        "spark.sql.shuffle.partitions": "10",
        
        # Memory management
        "spark.memory.fraction": "0.8",
        "spark.memory.storageFraction": "0.3",
        
        # Serialization
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        
        # Arrow optimization for pandas conversion (if needed)
        "spark.sql.execution.arrow.pyspark.enabled": "true",
        
        # Legacy time parser policy (for datetime handling)
        "spark.sql.legacy.timeParserPolicy": "LEGACY",
    }
    
    # Merge with any user-provided overrides
    if config_overrides:
        default_configs.update(config_overrides)
    
    # Build SparkSession
    builder = SparkSession.builder.appName(app_name)
    
    # Set master if provided (otherwise uses default)
    if master:
        builder = builder.master(master)
    else:
        # Default to local mode with all cores
        builder = builder.master("local[*]")
    
    # Apply configurations
    for key, value in default_configs.items():
        builder = builder.config(key, value)
    
    # Get or create session
    spark = builder.getOrCreate()
    
    # Set log level
    spark.sparkContext.setLogLevel(log_level)
    
    logger.info(f"SparkSession created: {app_name} on {spark.sparkContext.master}")
    logger.info(f"Spark version: {spark.version}")
    
    return spark


def stop_spark_session(spark: SparkSession) -> None:
    """
    Stop SparkSession gracefully.
    
    Args:
        spark: SparkSession instance to stop
    """
    if spark:
        app_name = spark.sparkContext.appName
        spark.stop()
        logger.info(f"SparkSession stopped: {app_name}")
