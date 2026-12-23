import os


class settings:
    APP_VERSION = os.getenv("APP_VERSION", "0.0.0")
    DEVELOP = os.getenv("DEVELOP", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    JSON_FORMAT = os.getenv("JSON_FORMAT", "false").lower() == "true"

    # Postgres
    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
    POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_DB = os.getenv("POSTGRES_DB", "nexesis")

    # JWT
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change-me-in-production")
    JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
    REFRESH_TOKEN_EXPIRE_DAYS = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))

    # OAuth token encryption (Fernet key — generate with: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
    TOKEN_ENCRYPTION_KEY = os.getenv("TOKEN_ENCRYPTION_KEY", "")

    # Internal service secret — used by integrations service to call /oauth/token/{provider}/raw
    INTERNAL_SECRET = os.getenv("INTERNAL_SECRET", "change-me-internal-secret")
    DEFAULT_TENANT_ID = os.getenv("DEFAULT_TENANT_ID", "default")
    DEFAULT_USER_TIMEZONE = os.getenv("DEFAULT_USER_TIMEZONE", "").strip()

    # API
    API_ROOT = os.getenv("API_ROOT", "/api")
    ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "*")

    # RabbitMQ
    RABBIT_URL         = os.getenv("RABBIT_URL", "amqp://guest:guest@rabbit:5672/?frameMax=131072")
    MAX_THREADS        = int(os.getenv("MAX_THREADS", "5"))
    EXCHANGE_USER      = os.getenv("EXCHANGE_USER",      "wl_user_exchange")
    EXCHANGE_TYPE_USER = os.getenv("EXCHANGE_TYPE_USER", "direct")
    QUEUE_USER         = os.getenv("QUEUE_USER",         "wl_user_queue")
    EXCHANGE_REST_API  = os.getenv("EXCHANGE_REST_API",  "wl_rest_api_exchange")
    EXCHANGE_NOTIFY    = os.getenv("EXCHANGE_NOTIFY",    "wl_notify_exchange")
