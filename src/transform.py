"""Transform module: Clean and normalize data using PySpark"""


import logging
from typing import Optional, List, Dict, Any
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T


logger = logging.getLogger(__name__)


class DataTransformer:
    """Handle data transformations with configurable settings using PySpark."""
    
    def __init__(self, spark: SparkSession, config: Optional[Dict[str, Any]] = None):
        """
        Initialize transformer with Spark session and optional config.
        
        Args:
            spark: SparkSession instance
            config: Configuration dict with fill_map, dtype_map, etc.
        """
        self.spark = spark
        self.config = config or {}
        self.fill_map = self.config.get('fill_map', {}) # initialize fill_map from config, default to empty dict if not provided
        self.dtype_map = self.config.get('dtype_map', {}) # initialize dtype_map from config, default to empty dict if not provided
        self.exclude_cols = self.config.get('exclude_cols', []) # initialize exclude_cols from config, default to empty list if not provided
        logger.info(f"DataTransformer initialized with config keys: {list(self.config.keys())}")
    
    def load_from_csv(self, filepath: str, header: bool = True, infer_schema: bool = True) -> DataFrame:
        """
        Load data from CSV file using PySpark.
        
        Args:
            filepath: Path to CSV file
            header: Whether CSV has header row (default: True -> first row = column names)
            infer_schema: Whether to infer schema automatically (default: True -> scan for data types)
            
        Returns:
            Spark DataFrame
        """
        try:
            df = self.spark.read.format("csv") \
                .option("header", str(header).lower()) \
                .option("inferSchema", str(infer_schema).lower()) \
                .option("multiLine", "true") \
                .option("escape", "\"") \
                .load(filepath) #lazy loading - no actual read happens until an action is called
            
            df.cache() # cache after load to optimize subsequent actions (count, dedup, null checks), reuse memory instead of re-reading CSV
            logger.info(f"Loaded {df.count()} records from {filepath}") # first action: materializes and populates the cache
            return df
            
        except Exception as e:
            logger.error(f"Failed to load CSV {filepath}: {e}")
            raise

    def standardize_columns(self, df: DataFrame) -> DataFrame:
        """
        Standardize column names to lowercase with underscores.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with standardized column names
        """
        # Replace dots, spaces, and dashes with underscores, then lowercase
        for col in df.columns:
            new_col = col.strip().lower().replace(' ', '_').replace('-', '_').replace('.', '_')
            if col != new_col:
                df = df.withColumnRenamed(col, new_col)
        
        logger.info(f"Standardized columns: {df.columns}")
        return df
    
    def drop_columns(self, df: DataFrame, columns: Optional[List[str]] = None) -> DataFrame:
        """
        Drop specified columns from DataFrame.
        
        Args:
            df: Input DataFrame
            columns: Optional list of columns to drop (uses config if not provided)
            
        Returns:
            DataFrame with columns dropped
        """
        columns = columns or self.exclude_cols
        
        if columns:
            # Only drop columns that actually exist
            cols_to_drop = [c for c in columns if c in df.columns]
            if cols_to_drop:
                df = df.drop(*cols_to_drop)
                logger.info(f"Dropped {len(cols_to_drop)} columns: {cols_to_drop}")
        
        return df
    
    def remove_duplicates(self, df: DataFrame, subset: Optional[List[str]] = None) -> DataFrame:
        """
        Remove duplicate rows.
        
        Args:
            df: Input DataFrame
            subset: Optional list of columns to consider for duplicates
            
        Returns:
            DataFrame with duplicates removed
        """
        before = df.count()
        df = df.dropDuplicates(subset=subset)
        after = df.count()
        logger.info(f"Removed {before - after} duplicates")
        return df
    
    def handle_missing_values(self, df: DataFrame, strategy: str = 'fill_value') -> DataFrame:
        """
        Handle missing values using config fill_map.
        
        Args:
            df: Input DataFrame
            strategy: 'drop' or 'fill_value'
            
        Returns:
            DataFrame with missing values handled
        """
        # Count nulls before — one aggregation job instead of N
        null_aggs = [F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]
        before = sum(df.select(null_aggs).collect()[0].asDict().values())

        if strategy == 'drop':
            df = df.dropna()
        elif strategy == 'fill_value' and self.fill_map:
            # Only fill for columns that exist in DataFrame and have non-None values
            valid_map = {
                col: val
                for col, val in self.fill_map.items()
                if col in df.columns and val is not None
            }
            if valid_map:
                df = df.fillna(valid_map)

        # Count nulls after — one aggregation job instead of N
        null_aggs = [F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]
        after = sum(df.select(null_aggs).collect()[0].asDict().values())
        logger.info(f"Handled missing: {before} → {after} nulls")
        return df
    
    def apply_dtypes(self, df: DataFrame, errors: str = 'coerce') -> DataFrame:
        """
        Apply dtype conversions using config dtype_map.
        
        Args:
            df: Input DataFrame
            errors: How to handle errors ('coerce' to set as null, 'raise' to fail)
            
        Returns:
            DataFrame with types applied
        """
        for col, target in self.dtype_map.items():
            if col not in df.columns:
                continue

            # Skip if Spark already inferred the correct type (avoids a no-op
            # plan step when inferSchema was used during CSV load).
            current = str(df.schema[col].dataType).lower()
            t = str(target).lower()
            already_correct = (
                (t in ('int', 'integer', 'bigint', 'long') and current in ('longtype', 'integertype'))
                or (t in ('float', 'float64', 'double') and current in ('doubletype', 'floattype'))
                or (t == 'string' and current == 'stringtype')
            )
            if already_correct:
                logger.debug(f"Skipping {col}: already {current}")
                continue

            try:
                if t in ('int', 'int64', 'integer'):
                    # Replace empty/null strings with NULL before casting to integer
                    df = df.withColumn(
                        col, 
                        F.when((F.col(col).isNull()) | (F.trim(F.col(col)) == ''), None)
                         .otherwise(F.trim(F.col(col)))
                         .cast(T.LongType())
                    )
                elif t in ('bigint', 'long'):
                    # Replace empty/null strings with NULL before casting to bigint
                    df = df.withColumn(
                        col, 
                        F.when((F.col(col).isNull()) | (F.trim(F.col(col)) == ''), None)
                         .otherwise(F.trim(F.col(col)))
                         .cast(T.LongType())
                    )
                elif t in ('float', 'float64'):
                    # Replace empty/null strings with NULL before casting to float
                    df = df.withColumn(
                        col,
                        F.when((F.col(col).isNull()) | (F.trim(F.col(col)) == ''), None)
                         .otherwise(F.trim(F.col(col)))
                         .cast(T.DoubleType())
                    )
                elif 'datetime' in t or t in ('date', 'timestamp'):
                    # Replace empty/null strings with NULL before converting to timestamp
                    df = df.withColumn(
                        col,
                        F.when((F.col(col).isNull()) | (F.trim(F.col(col)) == ''), None)
                         .otherwise(F.to_timestamp(F.trim(F.col(col))))
                    )
                elif t in ('string', 'str'):
                    df = df.withColumn(col, F.col(col).cast(T.StringType()))
                else:
                    # Generic cast attempt - replace empty/null strings for numeric types
                    if hasattr(T, f"{target}Type"):
                        target_type = getattr(T, f"{target}Type")()
                        # For numeric types, replace empty/null strings with NULL
                        if isinstance(target_type, (T.IntegerType, T.LongType, T.FloatType, 
                                                   T.DoubleType, T.DecimalType, T.ShortType, 
                                                   T.ByteType)):
                            df = df.withColumn(
                                col,
                                F.when((F.col(col).isNull()) | (F.trim(F.col(col)) == ''), None)
                                 .otherwise(F.trim(F.col(col)))
                                 .cast(target_type)
                            )
                        else:
                            df = df.withColumn(col, F.col(col).cast(target_type))
                
                logger.info(f"Converted {col} to {target}")
            except Exception as e:
                logger.warning(f"Failed to convert {col} to {target}: {e}")
        
        return df
    
    def add_metadata(
        self,
        df: DataFrame,
        exclude_cols: Optional[List[str]] = None,
        hash_algorithm: str = 'sha256'
    ) -> DataFrame:
        """
        Add metadata columns: meta_load_date and meta_row_hash.

        Row hashing is implemented with native Spark column expressions
        (F.sha2 / F.md5) instead of a Python UDF — no JVM→Python
        serialisation overhead per row.

        Args:
            df:            Input DataFrame
            exclude_cols:  Columns to exclude from hash calculation
            hash_algorithm: 'sha256' (default), 'md5', or 'sha512'

        Returns:
            DataFrame with metadata columns
        """
        # Add load timestamp
        df = df.withColumn('meta_load_date', F.current_timestamp())

        # Determine columns to hash
        exclude_cols = exclude_cols or []
        hash_cols = [c for c in df.columns if c not in exclude_cols and not c.startswith('meta_')]

        # Build a single concatenated string column, then hash natively.
        # NULL values are represented as the literal string 'NULL'.
        concat_col = F.concat_ws(
            '|',
            *[F.coalesce(F.col(c).cast(T.StringType()), F.lit('NULL')) for c in hash_cols]
        )

        if hash_algorithm == 'md5':
            hash_col = F.md5(concat_col)
        elif hash_algorithm == 'sha512':
            hash_col = F.sha2(concat_col, 512)
        else:  # sha256 (default) or anything else
            if hash_algorithm not in ('sha256',):
                logger.warning(f"Unsupported hash_algorithm '{hash_algorithm}', falling back to sha256")
            hash_col = F.sha2(concat_col, 256)

        df = df.withColumn('meta_row_hash', hash_col)

        logger.info(f"Added metadata: meta_load_date and meta_row_hash (algorithm: {hash_algorithm})")
        return df
    
    def transform(self, df: DataFrame, add_metadata: bool = True) -> DataFrame:
        """
        Run full transformation pipeline.
        
        Args:
            df: Input DataFrame
            add_metadata: Whether to add metadata columns (default: True)
            
        Returns:
            Transformed DataFrame
        """
        df = self.standardize_columns(df)
        df = self.drop_columns(df)  # Drop excluded columns early
        df = self.remove_duplicates(df)
        df = self.handle_missing_values(df)
        df = self.apply_dtypes(df)
        
        if add_metadata:
            # Exclude 'id' column (surrogate key that changes per extraction)
            # from hash calculation to enable proper duplicate detection
            df = self.add_metadata(df, exclude_cols=['id'])
        
        row_count = df.count()
        logger.info(f"Transformation complete: {row_count} rows")
        return df
    
    def get_quality_report(self, df: DataFrame) -> dict:
        """
        Generate data quality report.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with quality metrics
        """
        total_rows = df.count()
        total_columns = len(df.columns)

        # Count nulls per column — one aggregation job instead of N
        null_aggs = [F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]
        null_counts = df.select(null_aggs).collect()[0].asDict()
        total_nulls = sum(null_counts.values())
        
        # Calculate missing percentage
        missing_percentage = (total_nulls / (total_rows * total_columns) * 100) if total_rows > 0 else 0
        
        return {
            'total_rows': total_rows,
            'total_columns': total_columns,
            'missing_values': total_nulls,
            'missing_percentage': missing_percentage,
            'columns': df.columns,
            'dtypes': {field.name: str(field.dataType) for field in df.schema.fields},
            'null_counts': null_counts,
        }

