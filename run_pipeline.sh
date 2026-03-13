#!/bin/bash
# PySpark ETL Pipeline Runner
# Sets up Java environment and runs the pipeline

export JAVA_HOME=/home/linuxbrew/.linuxbrew/opt/openjdk@17
export PATH=$JAVA_HOME/bin:$PATH

echo "Java version:"
java -version
echo ""
echo "Starting PySpark ETL pipeline..."
echo "==============================="
/home/marko/etl_practice_pyspark/venv/bin/python -m src.main
