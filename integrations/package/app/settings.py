import os


class settings:
    APP_VERSION = os.getenv("APP_VERSION", "0.0.0")
    DEVELOP     = os.getenv("DEVELOP", "false").lower() == "true"
    LOG_LEVEL   = os.getenv("LOG_LEVEL", "INFO")
    JSON_FORMAT = os.getenv("JSON_FORMAT", "false").lower() == "true"

    POSTGRES_USER     = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST     = os.getenv("POSTGRES_HOST", "postgres")
    POSTGRES_PORT     = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_DB       = os.getenv("POSTGRES_DB", "whitelotus")

    REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
    CACHE_TTL = int(os.getenv("INTEGRATIONS_CACHE_TTL", "60"))
    CHAT_SERVICE_URL = os.getenv("CHAT_SERVICE_URL", "http://chat:8001")

    # Internal service URLs
    USER_SERVICE_URL = os.getenv("USER_SERVICE_URL", "http://user:8005")
    RAG_SERVICE_URL  = os.getenv("RAG_SERVICE_URL",  "http://rag:8004")
    FRONTEND_URL     = os.getenv("FRONTEND_URL", "http://localhost:3000/app")

    # Internal service secret (must match user service INTERNAL_SECRET)
    INTERNAL_SECRET = os.getenv(
        "INTERNAL_SECRET",
        "" if os.getenv("APP_ENV", "development").casefold() in {"prod", "production"}
        else "change-me-internal-secret",
    )
    DEFAULT_TENANT_ID = os.getenv("DEFAULT_TENANT_ID", "default")
    EXCHANGE_RAG = "wl_rag_exchange"
    EXCHANGE_INTEGRATIONS = "wl_integrations_exchange"

    # JWT verification (must match rest_api gateway values)
    JWT_SECRET_KEY = os.getenv(
        "JWT_SECRET_KEY",
        "" if os.getenv("APP_ENV", "development").casefold() in {"prod", "production"}
        else "change-me-in-production",
    )
    JWT_ALGORITHM  = os.getenv("JWT_ALGORITHM", "HS256")

    # Jira
    JIRA_BASE_URL        = os.getenv("JIRA_BASE_URL", "")
    JIRA_EMAIL           = os.getenv("JIRA_EMAIL", "")
    JIRA_API_TOKEN       = os.getenv("JIRA_API_TOKEN", "")
    JIRA_DEFAULT_PROJECT = os.getenv("JIRA_DEFAULT_PROJECT", "")
    JIRA_CLIENT_ID       = os.getenv("JIRA_CLIENT_ID", "")
    JIRA_CLIENT_SECRET   = os.getenv("JIRA_CLIENT_SECRET", "")
    JIRA_REDIRECT_URI    = os.getenv("JIRA_REDIRECT_URI", "http://localhost:8006/api/integrations-svc/jira/callback")

    # Slack
    SLACK_BOT_TOKEN       = os.getenv("SLACK_BOT_TOKEN", "")
    SLACK_DEFAULT_CHANNEL = os.getenv("SLACK_DEFAULT_CHANNEL", "#general")
    SLACK_CLIENT_ID       = os.getenv("SLACK_CLIENT_ID", "")
    SLACK_CLIENT_SECRET   = os.getenv("SLACK_CLIENT_SECRET", "")
    SLACK_REDIRECT_URI    = os.getenv("SLACK_REDIRECT_URI", "http://localhost:8006/api/integrations-svc/slack/callback")
    SLACK_SEARCH_MAX_CHANNELS = min(20, max(1, int(os.getenv("SLACK_SEARCH_MAX_CHANNELS", "10"))))
    SLACK_SEARCH_MESSAGES_PER_CHANNEL = min(100, max(1, int(os.getenv("SLACK_SEARCH_MESSAGES_PER_CHANNEL", "50"))))

    # Microsoft Teams
    TEAMS_CLIENT_ID       = os.getenv("TEAMS_CLIENT_ID", "")
    TEAMS_CLIENT_SECRET   = os.getenv("TEAMS_CLIENT_SECRET", "")
    TEAMS_TENANT_ID       = os.getenv("TEAMS_TENANT_ID", "")
    TEAMS_REDIRECT_URI    = os.getenv("TEAMS_REDIRECT_URI", "http://localhost:8006/api/integrations-svc/teams/callback")
    TEAMS_SEARCH_MAX_TEAMS = min(20, max(1, int(os.getenv("TEAMS_SEARCH_MAX_TEAMS", "10"))))
    TEAMS_SEARCH_MAX_CHANNELS_PER_TEAM = min(50, max(1, int(os.getenv("TEAMS_SEARCH_MAX_CHANNELS_PER_TEAM", "10"))))
    TEAMS_SEARCH_MESSAGES_PER_CHANNEL = min(100, max(1, int(os.getenv("TEAMS_SEARCH_MESSAGES_PER_CHANNEL", "50"))))

    # Gmail OAuth
    GMAIL_CLIENT_ID     = os.getenv("GMAIL_CLIENT_ID", "")
    GMAIL_CLIENT_SECRET = os.getenv("GMAIL_CLIENT_SECRET", "")
    GMAIL_REFRESH_TOKEN = os.getenv("GMAIL_REFRESH_TOKEN", "")  # global fallback for env-var mode
    GMAIL_SENDER_EMAIL  = os.getenv("GMAIL_SENDER_EMAIL", "")
    GMAIL_REDIRECT_URI  = os.getenv("GMAIL_REDIRECT_URI", "http://localhost:8006/api/integrations-svc/gmail/callback")
    GOOGLE_CAL_REDIRECT_URI = os.getenv("GOOGLE_CAL_REDIRECT_URI", "http://localhost:8006/api/integrations-svc/google_cal/callback")
    GOOGLE_DRIVE_REDIRECT_URI = os.getenv("GOOGLE_DRIVE_REDIRECT_URI", "http://localhost:8006/api/integrations-svc/google_drive/callback")

    # Webhook secrets (used to verify inbound payloads)
    JIRA_WEBHOOK_SECRET   = os.getenv("JIRA_WEBHOOK_SECRET", "")
    SLACK_SIGNING_SECRET  = os.getenv("SLACK_SIGNING_SECRET", "")
    TEAMS_WEBHOOK_SECRET  = os.getenv("TEAMS_WEBHOOK_SECRET", "")
    JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN", "")
    SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN", "")
    # MCP / OAuth
    MCP_SERVER_URL       = os.getenv("MCP_SERVER_URL", "")
    MCP_AUTH_SERVER_URL  = os.getenv("MCP_AUTH_SERVER_URL", "")
    GMAIL_MCP_REDIRECT_URI = os.getenv("GMAIL_MCP_REDIRECT_URI", "")
    # Lifetime of the NexesisAI access token handed to MCP clients (60s..24h).
    MCP_ACCESS_TOKEN_TTL_SECONDS = max(60, min(86400, int(os.getenv("MCP_ACCESS_TOKEN_TTL_SECONDS", "3600"))))
    # Comma-separated EXACT redirect URIs an MCP client may use. Anything else is rejected.
    MCP_ALLOWED_REDIRECT_URIS = os.getenv(
        "MCP_ALLOWED_REDIRECT_URIS",
        "https://claude.ai/api/mcp/auth_callback,https://claude.com/api/mcp/auth_callback",
    )

    # CORS
    ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "http://localhost:3000")

    # Google Calendar
    GOOGLE_CAL_CLIENT_ID = os.getenv("GOOGLE_CAL_CLIENT_ID", "")
    GOOGLE_CAL_CLIENT_SECRET = os.getenv("GOOGLE_CAL_CLIENT_SECRET", "")
    # Google Drive
    GOOGLE_DRIVE_CLIENT_ID = os.getenv("GOOGLE_DRIVE_CLIENT_ID", "")
    GOOGLE_DRIVE_CLIENT_SECRET = os.getenv("GOOGLE_DRIVE_CLIENT_SECRET", "")






