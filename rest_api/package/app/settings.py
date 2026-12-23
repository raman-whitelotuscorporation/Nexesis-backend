import os


def env_bool(name: str, default: bool = False) -> bool:
    return str(os.getenv(name, str(default))).lower() == "true"


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


class settings:
    APP_VERSION  = os.getenv("APP_VERSION", "0.0.0")
    APP_ENV      = os.getenv("APP_ENV", "development")
    DEVELOP      = env_bool("DEVELOP", False)
    LOG_LEVEL    = os.getenv("LOG_LEVEL", "INFO")
    JSON_FORMAT  = env_bool("JSON_FORMAT", False)
    API_ROOT     = os.getenv("API_ROOT", "/api")
    ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "*")

    # JWT
    JWT_SECRET_KEY              = os.getenv("JWT_SECRET_KEY", "change-me-in-production")
    INTERNAL_SECRET             = os.getenv("INTERNAL_SECRET", "change-me-internal-secret")
    DEFAULT_TENANT_ID           = os.getenv("DEFAULT_TENANT_ID", "default")
    DEFAULT_USER_TIMEZONE       = os.getenv("DEFAULT_USER_TIMEZONE", "").strip()
    JWT_ALGORITHM               = os.getenv("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES = env_int("ACCESS_TOKEN_EXPIRE_MINUTES", 60)
    REFRESH_TOKEN_EXPIRE_DAYS   = env_int("REFRESH_TOKEN_EXPIRE_DAYS", 7)

    # Exchange names
    EXCHANGE_REST_API     = "wl_rest_api_exchange"
    EXCHANGE_USER         = "wl_user_exchange"
    EXCHANGE_SESSION      = "wl_session_exchange"
    EXCHANGE_CHAT         = "wl_chat_exchange"
    EXCHANGE_RAG          = "wl_rag_exchange"
    EXCHANGE_RAG_INGEST   = os.getenv("EXCHANGE_RAG_INGEST", "wl_rag_ingest_exchange")
    EXCHANGE_INTEGRATIONS = "wl_integrations_exchange"

    # Internal service URLs
    CHAT_SERVICE_URL         = os.getenv("CHAT_SERVICE_URL",         "http://chat:8001")
    SESSION_SERVICE_URL      = os.getenv("SESSION_SERVICE_URL",      "http://session:8002")
    HEALTH_SERVICE_URL       = os.getenv("HEALTH_SERVICE_URL",       "http://health:8003")
    RAG_SERVICE_URL          = os.getenv("RAG_SERVICE_URL",          "http://rag:8004")
    USER_SERVICE_URL         = os.getenv("USER_SERVICE_URL",         "http://user:8005")
    INTEGRATIONS_SERVICE_URL = os.getenv("INTEGRATIONS_SERVICE_URL", "http://integrations:8006")

    LIMITER_REDIS_URI    = os.getenv("LIMITER_REDIS_URI", "redis://redis:6379/5")
    RATE_LIMITER_ENABLED = env_bool("RATE_LIMITER_ENABLED", True)
    CHAT_RATE_LIMIT      = env_int("CHAT_RATE_LIMIT", 20)
    CHAT_RATE_WINDOW     = env_int("CHAT_RATE_WINDOW", 60)

    # Auth abuse protection (separate from the chat limiter above)
    AUTH_PROTECTION_ENABLED = env_bool("AUTH_PROTECTION_ENABLED", True)
    LOGIN_IP_LIMIT          = env_int("LOGIN_IP_LIMIT", 30)     # per 5 minutes
    REGISTER_IP_LIMIT       = env_int("REGISTER_IP_LIMIT", 5)   # per hour
    REFRESH_IP_LIMIT        = env_int("REFRESH_IP_LIMIT", 60)   # per minute
    LOCKOUT_MAX_PER_IP      = env_int("LOCKOUT_MAX_PER_IP", 5)
    LOCKOUT_MAX_PER_ACCOUNT = env_int("LOCKOUT_MAX_PER_ACCOUNT", 20)
    LOCKOUT_WINDOW_SECONDS  = env_int("LOCKOUT_WINDOW_SECONDS", 900)
    TURNSTILE_SECRET_KEY    = os.getenv("TURNSTILE_SECRET_KEY", "").strip()

    # Redis
    REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
    OTP_EXPIRE_MINUTES = env_int("OTP_EXPIRE_MINUTES", 10)
    INGEST_STAGING_ROOT = os.getenv("INGEST_STAGING_ROOT", "/data/ingest")
    DOCUMENT_STORAGE_BACKEND = os.getenv("DOCUMENT_STORAGE_BACKEND", "postgres").strip().lower()
    MAX_DOCUMENT_SIZE_MB = env_int("MAX_DOCUMENT_SIZE_MB", 20)
    DOCUMENT_INGEST_TIMEOUT_SECONDS = env_int("DOCUMENT_INGEST_TIMEOUT_SECONDS", 600)
    EXTRACT_INCLUDE_HIDDEN_XLSX_SHEETS = env_bool("EXTRACT_INCLUDE_HIDDEN_XLSX_SHEETS", False)

    # Sentry
    SENTRY_ENABLED = env_bool("SENTRY_ENABLED", False)
    SENTRY_URL     = os.getenv("SENTRY_URL", "")

    # S3
    AWS_REGION            = os.getenv("AWS_REGION", "ap-south-1")
    S3_BUCKET_NAME        = os.getenv("S3_BUCKET_NAME", "")
    AWS_ACCESS_KEY_ID     = os.getenv("AWS_ACCESS_KEY_ID", "")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    AWS_ENDPOINT_URL      = os.getenv("AWS_ENDPOINT_URL", "")  # empty = real AWS, set for MinIO
