import os


class settings:
    ALLOW_DEFAULT_TENANT_FALLBACK = os.getenv("ALLOW_DEFAULT_TENANT_FALLBACK", "false").strip().lower() == "true"
    APP_VERSION = os.getenv("APP_VERSION", "0.0.0")
    DEVELOP = os.getenv("DEVELOP", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    JSON_FORMAT = os.getenv("JSON_FORMAT", "false").lower() == "true"

    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
    POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_DB = os.getenv("POSTGRES_DB", "whitelotus")

    PGVECTOR_DSN = os.getenv("PGVECTOR_DSN", "postgresql://postgres:postgres@postgres:5432/whitelotus")
    PGVECTOR_TABLE = os.getenv("PGVECTOR_TABLE", "document_chunks")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    EMBED_DIM = int(os.getenv("EMBED_DIM", "384"))
    EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", "8"))
    RAG_FINAL_K = int(os.getenv("RAG_FINAL_K", "5"))
    RAG_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "150"))
    RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "30"))
    RAG_RERANK_ENABLED = os.getenv("RAG_RERANK_ENABLED", "false").lower() == "true"
    RAG_RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    RAG_RERANK_TOP_K = int(os.getenv("RAG_RERANK_TOP_K", "5"))
    RAG_CACHE_ENABLED = os.getenv("RAG_CACHE_ENABLED", "true").lower() == "true"
    RAG_CACHE_TTL = int(os.getenv("RAG_CACHE_TTL", "300"))
    RAG_TIMEOUT = float(os.getenv("RAG_TIMEOUT", "8.0"))
    RAG_DOC_TRGM_THRESHOLD = float(os.getenv("RAG_DOC_TRGM_THRESHOLD", "0.38"))
    RAG_MIN_SEMANTIC_SCORE = float(os.getenv("RAG_MIN_SEMANTIC_SCORE", "0.30"))
    RAG_MIN_LEXICAL_SCORE = float(os.getenv("RAG_MIN_LEXICAL_SCORE", "0.05"))
    MAX_DOCUMENT_SELECTION = int(os.getenv("MAX_DOCUMENT_SELECTION", "8"))
    MAX_DOCUMENT_SIZE_MB = int(os.getenv("MAX_DOCUMENT_SIZE_MB", "20"))
    MAX_DOCUMENT_SIZE_BYTES = MAX_DOCUMENT_SIZE_MB * 1024 * 1024
    DOCUMENT_INGEST_TIMEOUT_SECONDS = int(os.getenv("DOCUMENT_INGEST_TIMEOUT_SECONDS", "1800"))
    DB_POOL_SIZE = max(1, int(os.getenv("DB_POOL_SIZE", "1")))
    DB_MAX_OVERFLOW = max(0, int(os.getenv("DB_MAX_OVERFLOW", "1")))
    DB_POOL_TIMEOUT_SECONDS = max(1, int(os.getenv("DB_POOL_TIMEOUT_SECONDS", "5")))
    VECTOR_POOL_MIN_SIZE = max(1, int(os.getenv("VECTOR_POOL_MIN_SIZE", "1")))
    VECTOR_POOL_MAX_SIZE = max(VECTOR_POOL_MIN_SIZE, int(os.getenv("VECTOR_POOL_MAX_SIZE", "1")))

    RABBIT_URL = os.getenv("RABBIT_URL", "amqp://guest:guest@rabbit:5672/?frameMax=131072")
    REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
    INGEST_STAGING_ROOT = os.getenv("INGEST_STAGING_ROOT", "/data/ingest")
    DOCUMENT_STORAGE_BACKEND = os.getenv("DOCUMENT_STORAGE_BACKEND", "postgres").strip().lower()
    MAX_THREADS = int(os.getenv("MAX_THREADS", "2"))
    EXCHANGE_RAG = os.getenv("EXCHANGE_RAG", "wl_rag_exchange")
    EXCHANGE_TYPE_RAG = os.getenv("EXCHANGE_TYPE_RAG", "direct")
    QUEUE_RAG = os.getenv("QUEUE_RAG", "wl_rag_queue")
    # Large document ingestion is isolated from latency-sensitive RAG RPCs.
    EXCHANGE_RAG_INGEST = os.getenv("EXCHANGE_RAG_INGEST", "wl_rag_ingest_exchange")
    QUEUE_RAG_INGEST = os.getenv("QUEUE_RAG_INGEST", "wl_rag_ingest_queue")
    EXCHANGE_REST_API = os.getenv("EXCHANGE_REST_API", "wl_rest_api_exchange")
    EXCHANGE_NOTIFY = os.getenv("EXCHANGE_NOTIFY", "wl_notify_queue")
    EXCHANGE_USER = os.getenv("EXCHANGE_USER", "wl_user_queue")

    # Internal service authentication secret — must match the value used by
    # all services that publish messages to the RAG exchange.
    INTERNAL_SECRET = os.getenv("INTERNAL_SECRET", "change-me-internal-secret")
    # When true, RAG rejects messages that are missing or carry an invalid
    # HMAC signature. Set to false during a rolling deploy to warn-only.
    RAG_SIG_REQUIRED = os.getenv("RAG_SIG_REQUIRED", "false").strip().lower() == "true"

    AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
    S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "")
    AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    AWS_ENDPOINT_URL = os.getenv("AWS_ENDPOINT_URL", "")
