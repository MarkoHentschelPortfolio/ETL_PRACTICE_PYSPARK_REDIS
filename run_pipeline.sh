#!/bin/bash
# PySpark ETL Pipeline Runner
# Sets up Java environment and runs the pipeline

export JAVA_HOME=/home/linuxbrew/.linuxbrew/opt/openjdk@17
export PATH=$JAVA_HOME/bin:$PATH

echo "Java version:"
java -version
echo ""

# ---------------------------------------------------------------------------
# Redis health check — fail fast if the server is not reachable
# ---------------------------------------------------------------------------
REDIS_HOST="${REDIS_HOST:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"

echo "Checking Redis at ${REDIS_HOST}:${REDIS_PORT} …"
if ! redis-cli -h "${REDIS_HOST}" -p "${REDIS_PORT}" PING | grep -q "PONG"; then
    echo "ERROR: Redis is not reachable at ${REDIS_HOST}:${REDIS_PORT}."
    echo "Start Redis before running the pipeline:"
    echo "  docker run -d -p 6379:6379 redis   # using Docker"
    echo "  sudo systemctl start redis          # using systemd"
    exit 1
fi
echo "✓ Redis is up"
echo ""

echo "Starting PySpark ETL pipeline..."
echo "==============================="
/home/marko/etl_practice_pyspark_redis/venv/bin/python -m src.main

