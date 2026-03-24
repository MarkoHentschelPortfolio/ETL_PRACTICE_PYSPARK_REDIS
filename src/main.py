import sys
import shutil
from pathlib import Path
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.spark_session import get_spark_session, stop_spark_session
from src.extract import KaggleExtractor
from src.transform import DataTransformer
from src.load import save_to_parquet, save_to_redis
from config.config import DATA_CONFIGS, REDIS_CONFIG

# Load environment variables
load_dotenv()

# Initialize Spark session with best practices
spark = get_spark_session(
    app_name="ETL_PySpark",
    master="local[*]",  # Use all available cores
    config_overrides={
        "spark.sql.shuffle.partitions": "20",  # Increased for large datasets (4.8M+ rows)
        "spark.driver.memory": "8g",           # Increased from 4g for YouTube dataset
        "spark.executor.memory": "8g",         # Increased from 4g for YouTube dataset
        "spark.local.dir": "data/.spark-temp",              # Avoid tmpfs quota on /tmp
        "spark.sql.debug.maxToStringFields": "200"             # Suppress plan truncation warning
    },
    log_level="WARN" # filter out INFO logs for cleaner output on this practice usecase, adjust as needed
)

try:
    # Kaggle Extractor setup
    extractor = KaggleExtractor()

    # ETL Pipeline for each data source
    for source_name, config in DATA_CONFIGS.items():
        try:
            print(f"\n=== PROCESSING {source_name.upper()} ===")
            
            # EXTRACT - Download Kaggle dataset directory and load specific CSV
            dataset_id = config.get('dataset_id')
            file_path = config.get('file_path', '')
            
            if not dataset_id:
                print(f"✗ Skipping {source_name}: No dataset_id in config")
                continue
            
            # Download full dataset to get directory path
            print(f"Downloading dataset: {dataset_id}")
            dataset_dir = extractor.download_dataset(dataset_id)
            print(f"✓ Dataset downloaded to: {dataset_dir}")
            
            # Construct full path to specific CSV file within the dataset if file_path is provided, otherwise find first CSV in directory
            # This handles both single-file and multi-file datasets gracefully, with clear logging for missing files or multiple files
            if file_path:
                full_csv_path = str(Path(dataset_dir) / file_path)
                if not Path(full_csv_path).exists():
                    print(f"✗ File not found: {full_csv_path}")
                    continue
            else:
                # If no file_path specified, find first CSV in directory
                csv_files = list(Path(dataset_dir).glob("*.csv"))
                if not csv_files:
                    print(f"✗ No CSV files found in {dataset_dir}")
                    continue
                full_csv_path = str(csv_files[0])
                print(f"Using first CSV found: {Path(full_csv_path).name}")
            
            # Copy raw file to data/raw/ for local backup and consistent access (best practice)
            csv_path = config['raw_data_file']
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(full_csv_path, csv_path)
            print(f"✓ Copied raw data to {csv_path}")
            
            # TRANSFORM - Load CSV with PySpark
            transformer = DataTransformer(spark=spark, config=config)
            df = transformer.load_from_csv(csv_path)
            df = transformer.transform(df)
            
            # Quality check
            report = transformer.get_quality_report(df)
            print(f"✓ {source_name}: {report['total_rows']} rows, {report['missing_values']} nulls")

            # LOAD - Save to staging parquet
            staging_path = f"data/staging/{source_name}"
            save_to_parquet(df, path=staging_path, mode='overwrite', compression='snappy')
            print(f"✓ Staged to {staging_path}")

        except Exception as e:
            print(f"✗ Failed {source_name}: {e}")

    # PROCESS - Build analytics-ready datasets from staged YouTube Trending parquet files
    youtube_staging = Path("data/staging/youtube_trending")

    if youtube_staging.exists():
        print("\n=== PROCESSING ANALYTICS ===")
        try:
            from src.process import YouTubeTrendingProcessor
            processor = YouTubeTrendingProcessor(
                spark=spark,
                staging_path='data/staging/youtube_trending',
                analytics_path='data/processed',
                output_format='parquet',
            )

            tables = processor.run()
            for name, df in tables.items():
                print(f"✓ {name}: {df.count()} rows")
            print()

            # LOAD → REDIS — write hot analytics tables to Redis for fast access
            print("=== LOADING TO REDIS ===")
            redis_tables = [
                "agg_tag_country_engagement",
                "agg_country_day_summary",
                "f_youtube_trending",
            ]
            for table_name in redis_tables:
                if table_name not in tables:
                    print(f"  ⚠ {table_name} not found in processor output, skipping")
                    continue
                try:
                    n_keys = save_to_redis(
                        df=tables[table_name],
                        table_name=table_name,
                        host=REDIS_CONFIG["host"],
                        port=REDIS_CONFIG["port"],
                        db=REDIS_CONFIG["db"],
                        ttl=REDIS_CONFIG["ttl"],
                    )
                    print(f"✓ {table_name}: {n_keys} keys written to Redis")
                except Exception as redis_err:
                    print(f"✗ Redis load failed for {table_name}: {redis_err}")
            print()

        except Exception as e:
            print(f"✗ Failed analytics processing: {e}\n")
    else:
        print("\n=== SKIPPING ANALYTICS ===")
        print("Run the ETL pipeline first to populate data/staging/youtube_trending\n")

finally:
    # Always stop Spark session when done (best practice)
    print("\n=== CLEANING UP ===")
    stop_spark_session(spark)
    print("✓ Spark session stopped")
