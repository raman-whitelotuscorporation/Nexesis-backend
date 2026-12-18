import os


class settings:
    # App
    APP_VERSION = os.getenv("APP_VERSION", "0.0.0")
    DEVELOP = os.getenv("DEVELOP", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    JSON_FORMAT = os.getenv("JSON_FORMAT", "false").lower() == "true"

    # Postgres
    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
    POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_DB = os.getenv("POSTGRES_DB", "whitelotus")

    # API
    API_ROOT = os.getenv("API_ROOT", "/api")
    ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "*")

    # RabbitMQ
    RABBIT_URL           = os.getenv("RABBIT_URL", "amqp://guest:guest@rabbit:5672/?frameMax=131072")
    MAX_THREADS          = int(os.getenv("MAX_THREADS", "5"))
    EXCHANGE_SESSION     = os.getenv("EXCHANGE_SESSION",     "wl_session_exchange")
    EXCHANGE_TYPE_SESSION = os.getenv("EXCHANGE_TYPE_SESSION", "direct")
    QUEUE_SESSION        = os.getenv("QUEUE_SESSION",        "wl_session_queue")
    EXCHANGE_REST_API    = os.getenv("EXCHANGE_REST_API",    "wl_rest_api_exchange")
    USER_MEMORY_ENABLED_DEFAULT = os.getenv("USER_MEMORY_ENABLED_DEFAULT", "true").lower() == "true"
    # Ceiling for stored facts per user (keep equal to the chat service value; default 50).
    USER_MEMORY_HARD_MAX = min(500, max(1, int(os.getenv("USER_MEMORY_HARD_MAX", "50"))))
    USER_MEMORY_MAX_ACTIVE = min(USER_MEMORY_HARD_MAX, max(1, int(os.getenv("USER_MEMORY_MAX_ACTIVE", "50"))))
    MEMORY_RETRIEVAL_ENABLED = os.getenv("MEMORY_RETRIEVAL_ENABLED", "true").lower() == "true"
    MEMORY_PROCEDURES_ENABLED = os.getenv("MEMORY_PROCEDURES_ENABLED", "true").lower() == "true"
    try:
        MEMORY_EMBEDDING_TIMEOUT_SECONDS = min(3, max(1, int(os.getenv("MEMORY_EMBEDDING_TIMEOUT_SECONDS", "3"))))
    except (TypeError, ValueError):
        MEMORY_EMBEDDING_TIMEOUT_SECONDS = 3
