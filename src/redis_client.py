"""Redis client module: connection management with pooling and health check."""

import logging
from typing import Optional

import redis
from redis import Redis, ResponseError
from redis.connection import ConnectionPool
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_pool: Optional[ConnectionPool] = None


def get_client(
    host: str = "localhost",
    port: int = 6379,
    db: int = 0,
    decode_responses: bool = True,
    socket_timeout: float = 5.0,
) -> Redis:
    """
    Return a Redis client backed by a module-level connection pool.

    A single ConnectionPool is created on the first call and reused on
    subsequent calls (same host/port/db).  This avoids the overhead of
    opening a new TCP connection for every operation.

    Args:
        host:             Redis server hostname or IP (default: localhost).
        port:             Redis server port (default: 6379).
        db:               Redis logical database index (default: 0).
        decode_responses: Return str instead of bytes (default: True).
        socket_timeout:   Seconds before a socket operation times out.

    Returns:
        A connected Redis client instance.

    Raises:
        redis.exceptions.ConnectionError: If the server is unreachable.
    """
    global _pool

    if _pool is None:
        _pool = ConnectionPool(
            host=host,
            port=port,
            db=db,
            decode_responses=decode_responses,
            socket_timeout=socket_timeout,
            socket_connect_timeout=socket_timeout,
            max_connections=20,
        )
        logger.info("Redis connection pool created (%s:%s db=%s)", host, port, db)

    client = Redis(connection_pool=_pool)
    return client


def ping(client: Redis) -> bool:
    """
    Verify the Redis connection is alive.

    Args:
        client: A Redis client instance.

    Returns:
        True if the server responds to PING, False otherwise.
    """
    try:
        result = client.ping()
        return bool(result)
    except RedisError as exc:
        logger.warning("Redis ping failed: %s", exc)
        return False
