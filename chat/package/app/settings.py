import os

def env_bool(name: str, default: bool = False) -> bool:
    return str(os.getenv(name, str(default))).lower() == "true"


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


class settings:
    APP_VERSION = os.getenv("APP_VERSION", "0.0.0")
    DEVELOP = os.getenv("DEVELOP", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    JSON_FORMAT = os.getenv("JSON_FORMAT", "false").lower() == "true"

    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
    POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_DB = os.getenv("POSTGRES_DB", "whitelotus")

    # D5 FIX: Ollama local inference base URL
    OLLAMA_BASE_URL        = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # Documentation site base URL — injected into product-help prompts so the
    # LLM always uses the real URL, never an invented one.
    # Dev default: http://localhost:3001  (docs container)
    # Prod: set DOCS_BASE_URL=https://54.81.1.130.nip.io/docs in .env.prod
    DOCS_BASE_URL          = os.getenv("DOCS_BASE_URL", "http://localhost:3001").rstrip("/")

    # Remote LLM only. Keep the service CPU/RAM-light for t2.small.
    LLM_PROVIDER          = os.getenv("LLM_PROVIDER", "openrouter")
    LLM_API_KEY           = os.getenv("LLM_API_KEY", "")
    # MODEL_NAME and every MODEL_NAME_* serve the respond step only; planning uses PLANNER_MODEL.
    MODEL_NAME            = os.getenv("MODEL_NAME", "qwen/qwen3.5-9b")
    # LiteLLM Auto Router is opt-in. When a tier model is omitted, it falls back
    # to MODEL_NAME so existing deployments keep working without new env vars.
    AUTO_ROUTER_ENABLED   = env_bool("AUTO_ROUTER_ENABLED", False)
    MODEL_NAME_SIMPLE     = os.getenv("MODEL_NAME_SIMPLE", MODEL_NAME).strip() or MODEL_NAME
    MODEL_NAME_MEDIUM     = os.getenv("MODEL_NAME_MEDIUM", MODEL_NAME).strip() or MODEL_NAME
    MODEL_NAME_COMPLEX    = os.getenv("MODEL_NAME_COMPLEX", MODEL_NAME).strip() or MODEL_NAME
    AUTO_ROUTER_MODEL_ALIAS = os.getenv("AUTO_ROUTER_MODEL_ALIAS", "whitelotus-auto").strip() or "whitelotus-auto"
    # The agent (planner) model decides one step at a time through native tool calling.
    # It is called directly through LiteLLM and never goes through the answer Auto Router.
    PLANNER_MODEL = os.getenv("PLANNER_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
    # Tried exactly once when the primary agent model fails. Empty disables the fallback.
    PLANNER_FALLBACK_MODEL = os.getenv("PLANNER_FALLBACK_MODEL", "").strip()
    # Tried once when the answer model fails BEFORE it streamed any text (so the user
    # never sees duplicated output). Empty disables the fallback.
    RESPOND_FALLBACK_MODEL = os.getenv("RESPOND_FALLBACK_MODEL", "").strip()
    # Log provider-reported token usage (prompt / completion / cached) per LLM call and
    # per agent turn. Metadata only: never prompt or answer text.
    LLM_USAGE_LOG_ENABLED = env_bool("LLM_USAGE_LOG_ENABLED", True)
    # Mark the stable prompt prefix (system prompt + history) with cache_control
    # breakpoints. Only enable for providers/models that support them (for example
    # Anthropic models via OpenRouter); providers with automatic prefix caching
    # need no markers.
    PROMPT_CACHE_CONTROL_ENABLED = env_bool("PROMPT_CACHE_CONTROL_ENABLED", False)
    OPENROUTER_BASE_URL   = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    MAX_TOKENS             = int(os.getenv("MAX_TOKENS", "2048"))
    # Grounded answers over tool/document evidence should be low-variance.
    LLM_TEMPERATURE        = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    # The respond step writes only from evidence, so its temperature is capped.
    RESPOND_TEMPERATURE    = min(0.2, max(0.0, env_float("RESPOND_TEMPERATURE", 0.2)))
    # Answer-generation reasoning control (OpenRouter only): low | medium | high.
    OPENROUTER_REASONING_EFFORT = os.getenv("OPENROUTER_REASONING_EFFORT", "").strip().lower()
    # Reasoning effort for the agent model. gpt-oss rejects "none", so none/minimal map to low.
    PLANNER_REASONING_EFFORT = os.getenv("PLANNER_REASONING_EFFORT", "low").strip().lower()
    if PLANNER_REASONING_EFFORT in {"none", "minimal", "off", ""}:
        PLANNER_REASONING_EFFORT = "low"
    if PLANNER_REASONING_EFFORT not in {"low", "medium", "high"}:
        PLANNER_REASONING_EFFORT = "low"
    # Completion budget for reasoning plus one tool call; finish_reason=length is retried
    # once with +50% before the turn fails explicitly.
    PLANNER_MAX_TOKENS = max(512, env_int("PLANNER_MAX_TOKENS", 3000))
    VERIFIER_MAX_TOKENS    = int(os.getenv("VERIFIER_MAX_TOKENS", "260"))
    LLM_TIMEOUT            = float(os.getenv("LLM_TIMEOUT", "45.0"))
    VERIFIER_TIMEOUT       = float(os.getenv("VERIFIER_TIMEOUT", "20.0"))
    ANSWER_VERIFICATION_ENABLED = env_bool("ANSWER_VERIFICATION_ENABLED", True)
    MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
    # Extra, older messages loaded only to build a short extractive digest of
    # earlier topics (see agent/history_context.py). 0 disables the digest.
    HISTORY_DIGEST_EXTRA_MESSAGES = max(0, int(os.getenv("HISTORY_DIGEST_EXTRA_MESSAGES", "40")))
    # Character budget for the saved-result view shown to the answering model.
    SAVED_RESULTS_CHARS = max(1000, int(os.getenv("SAVED_RESULTS_CHARS", "9000")))
    LEDGER_MAX_ENTRIES = max(5, env_int("LEDGER_MAX_ENTRIES", 30))
    LEDGER_MAX_PAGE_ITEMS = max(5, env_int("LEDGER_MAX_PAGE_ITEMS", 60))
    LEDGER_MAX_SHOWN_IDS = max(50, env_int("LEDGER_MAX_SHOWN_IDS", 500))
    AGENT_CONTEXT_CHARS = max(1000, int(os.getenv("AGENT_CONTEXT_CHARS", "9000")))
    # Retained for operator reference; no longer used as a per-message cap.
    # The general_qa path now enforces an aggregate history budget derived from
    # CONTEXT_WINDOW - MAX_TOKENS - SYSTEM_PROMPT_TOKENS - 20 (margin).
    MAX_HISTORY_MSG_CHARS = env_int("MAX_HISTORY_MSG_CHARS", 0)  # unused; kept for env compat
    # Model context window in tokens. Used to derive MAX_CONTEXT_BUDGET.
    # Default 4096 supports the tool/general_qa paths with MT=1200 and the
    # fixed SYSTEM_PROMPT + P0/P1 overhead reserve (startup minimum 3301).
    # Per-turn prompt size is bounded by agent/context_budget.py (token-budgeted history
    # plus fit_messages_to_budget() inside the agent loop).
    # Set to the actual model context window for large-context providers,
    # e.g. CONTEXT_WINDOW=131072 for Nemotron 550B on OpenRouter.
    CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "131072"))
    # Per-model windows. The planner and the answer model can differ (for example a
    # 131k planner with a 32k answer model). 0/unset means "same as CONTEXT_WINDOW".
    # The shared conversation context is sized for the SMALLER of the two.
    PLANNER_CONTEXT_WINDOW_OVERRIDE = max(0, int(os.getenv("PLANNER_CONTEXT_WINDOW", "0") or 0))
    RESPOND_CONTEXT_WINDOW_OVERRIDE = max(0, int(os.getenv("RESPOND_CONTEXT_WINDOW", "0") or 0))
    PLANNER_CONTEXT_WINDOW = PLANNER_CONTEXT_WINDOW_OVERRIDE or CONTEXT_WINDOW  # resolved at import (validation/logs)
    RESPOND_CONTEXT_WINDOW = RESPOND_CONTEXT_WINDOW_OVERRIDE or CONTEXT_WINDOW
    # ── Token-budgeted conversation context (agent/context_budget.py) ─────────
    # History is sent as real chat messages, newest first, until this budget is
    # spent. The budget is min(cap, fraction of the model window minus reserves).
    CONTEXT_HISTORY_MAX_TOKENS = max(1000, env_int("CONTEXT_HISTORY_MAX_TOKENS", 24000))
    CONTEXT_INPUT_FRACTION = min(0.9, max(0.1, env_float("CONTEXT_INPUT_FRACTION", 0.55)))
    # Reserve for system prompt, tool schemas and the current turn's tool results.
    CONTEXT_OVERHEAD_TOKENS = max(500, env_int("CONTEXT_OVERHEAD_TOKENS", 8000))
    # The newest N messages are never clipped; older ones are head+tail clipped.
    CONTEXT_RECENT_VERBATIM_MESSAGES = max(2, env_int("CONTEXT_RECENT_VERBATIM_MESSAGES", 6))
    CONTEXT_OLDER_MESSAGE_MAX_TOKENS = max(100, env_int("CONTEXT_OLDER_MESSAGE_MAX_TOKENS", 1500))
    # Shares of the history budget reserved for the summary and retrieved turns.
    CONTEXT_SUMMARY_SHARE = min(0.5, max(0.05, env_float("CONTEXT_SUMMARY_SHARE", 0.15)))
    CONTEXT_RETRIEVED_SHARE = min(0.5, max(0.0, env_float("CONTEXT_RETRIEVED_SHARE", 0.15)))
    # Hard ceiling on the whole prompt inside one agent turn (fraction of window,
    # minus the completion budget). Oldest tool results are compacted to fit.
    CONTEXT_INTURN_MAX_FRACTION = min(0.95, max(0.3, env_float("CONTEXT_INTURN_MAX_FRACTION", 0.85)))
    # Rows loaded from the database per turn; the token budget decides what is used.
    HISTORY_LOAD_MESSAGES = max(10, env_int("HISTORY_LOAD_MESSAGES", 300))
    # Semantic retrieval over older turns of the same conversation.
    MESSAGE_INDEX_ENABLED = env_bool("MESSAGE_INDEX_ENABLED", True)
    CONTEXT_RETRIEVAL_ENABLED = env_bool("CONTEXT_RETRIEVAL_ENABLED", True)
    CONTEXT_RETRIEVAL_TOP_K = min(20, max(1, env_int("CONTEXT_RETRIEVAL_TOP_K", 6)))
    CONTEXT_RETRIEVAL_MIN_SIMILARITY = min(0.95, max(0.0, env_float("CONTEXT_RETRIEVAL_MIN_SIMILARITY", 0.30)))
    CONTEXT_RETRIEVAL_TIMEOUT_SECONDS = min(5.0, max(0.2, env_float("CONTEXT_RETRIEVAL_TIMEOUT_SECONDS", 2.5)))
    # Short or elliptical messages ("and the budget?") embed poorly on their own, so
    # the retrieval query is extended with the previous user message(s). Length-based
    # only (no language-specific rules).
    CONTEXT_RETRIEVAL_SHORT_QUERY_CHARS = max(0, env_int("CONTEXT_RETRIEVAL_SHORT_QUERY_CHARS", 80))
    # Also search the user's OTHER conversations (cross-chat recall). Off by default:
    # only conversations that were active after the index existed are searchable.
    CONTEXT_RETRIEVAL_CROSS_SESSION = env_bool("CONTEXT_RETRIEVAL_CROSS_SESSION", False)
    # True: users who turned memory off are neither indexed nor searched.
    MESSAGE_INDEX_HONORS_MEMORY_OPTOUT = env_bool("MESSAGE_INDEX_HONORS_MEMORY_OPTOUT", True)
    # Summary compaction.
    #   budget (default): messages stay verbatim until the verbatim history reaches
    #     HIGH_WATER of its token budget; then the OLDEST are folded into the summary
    #     until LOW_WATER is reached. The window start only moves at a fold, so the
    #     prompt prefix is append-only (prompt-cache friendly) and the summary never
    #     repeats what the model still sees verbatim.
    #   tail: legacy behaviour (fold everything older than the last TAIL messages
    #     once COMPACT_MIN_MESSAGES have piled up).
    CONTEXT_COMPACTION_MODE = os.getenv("CONTEXT_COMPACTION_MODE", "budget").strip().lower()
    CONTEXT_COMPACT_HIGH_WATER = min(1.0, max(0.5, env_float("CONTEXT_COMPACT_HIGH_WATER", 0.9)))
    CONTEXT_COMPACT_LOW_WATER = min(0.8, max(0.1, env_float("CONTEXT_COMPACT_LOW_WATER", 0.5)))
    # Lexical (keyword) recall from the user's OTHER conversations: rolling summaries, and the last
    # few messages of chats too short to have one. Needs no embedding index, so it works for every
    # existing chat. Scoped to tenant/user, honors the memory opt-out. (The semantic equivalent is
    # CONTEXT_RETRIEVAL_CROSS_SESSION above.)
    CROSS_SESSION_CONTEXT_ENABLED = env_bool("CROSS_SESSION_CONTEXT_ENABLED", True)
    CROSS_SESSION_CONTEXT_TOP_K = min(3, max(1, env_int("CROSS_SESSION_CONTEXT_TOP_K", 2)))
    CROSS_SESSION_CONTEXT_SCAN_LIMIT = min(100, max(10, env_int("CROSS_SESSION_CONTEXT_SCAN_LIMIT", 50)))
    CROSS_SESSION_CONTEXT_MAX_TOKENS = min(1200, max(100, env_int("CROSS_SESSION_CONTEXT_MAX_TOKENS", 450)))
    CONVERSATION_SUMMARY_VERBATIM_TAIL = max(2, env_int("CONVERSATION_SUMMARY_VERBATIM_TAIL", 12))
    CONVERSATION_SUMMARY_COMPACT_MIN_MESSAGES = max(2, env_int("CONVERSATION_SUMMARY_COMPACT_MIN_MESSAGES", 12))
    MEMORY_TTL = max(3600, env_int("MEMORY_TTL", 604800))
    CONVERSATION_SUMMARY_ENABLED = env_bool("CONVERSATION_SUMMARY_ENABLED", True)
    CONVERSATION_SUMMARY_MIN_TURNS = max(1, env_int("CONVERSATION_SUMMARY_MIN_TURNS", 4))
    CONVERSATION_SUMMARY_TIMEOUT_SECONDS = max(2.0, env_float("CONVERSATION_SUMMARY_TIMEOUT_SECONDS", 25.0))
    CONVERSATION_SUMMARY_FAILURE_COOLDOWN_SECONDS = max(30.0, env_float("CONVERSATION_SUMMARY_FAILURE_COOLDOWN_SECONDS", 300.0))
    CONVERSATION_SUMMARY_MAX_CHARS = max(800, env_int("CONVERSATION_SUMMARY_MAX_CHARS", 9000))
    CONVERSATION_SUMMARY_MAX_MESSAGES = max(6, env_int("CONVERSATION_SUMMARY_MAX_MESSAGES", 64))
    USER_MEMORY_ENABLED_DEFAULT = env_bool("USER_MEMORY_ENABLED_DEFAULT", True)
    # Absolute ceiling for stored facts per user (all memory code reads this one value).
    # Default stays 50; raise both knobs together to keep more durable facts.
    USER_MEMORY_HARD_MAX = min(500, max(1, env_int("USER_MEMORY_HARD_MAX", 50)))
    USER_MEMORY_MAX_ACTIVE = min(USER_MEMORY_HARD_MAX, max(1, env_int("USER_MEMORY_MAX_ACTIVE", 50)))
    USER_MEMORY_CONTEXT_MAX_ITEMS = max(1, min(20, env_int("USER_MEMORY_CONTEXT_MAX_ITEMS", 20)))
    USER_MEMORY_CONTEXT_MAX_CHARS = max(400, env_int("USER_MEMORY_CONTEXT_MAX_CHARS", 1800))
    MEMORY_RETRIEVAL_ENABLED = env_bool("MEMORY_RETRIEVAL_ENABLED", True)
    MEMORY_EPISODE_WRITE_ENABLED = env_bool("MEMORY_EPISODE_WRITE_ENABLED", True)
    MEMORY_PROCEDURES_ENABLED = env_bool("MEMORY_PROCEDURES_ENABLED", True)
    MEMORY_CONTEXT_TOKEN_BUDGET = min(4096, max(1, env_int("MEMORY_CONTEXT_TOKEN_BUDGET", 600)))
    MEMORY_SEMANTIC_TOP_K = min(50, max(1, env_int("MEMORY_SEMANTIC_TOP_K", 8)))
    MEMORY_EPISODIC_TOP_K = min(20, max(1, env_int("MEMORY_EPISODIC_TOP_K", 3)))
    MEMORY_PROCEDURAL_TOP_K = min(20, max(1, env_int("MEMORY_PROCEDURAL_TOP_K", 2)))
    MEMORY_EMBEDDING_TIMEOUT_SECONDS = min(3, max(1, env_int("MEMORY_EMBEDDING_TIMEOUT_SECONDS", 3)))
    MEMORY_JOB_POLL_SECONDS = min(15.0, max(1.0, env_float("MEMORY_JOB_POLL_SECONDS", 3.0)))
    # Concurrent workers draining the durable post-turn queue (per chat-service process). Jobs of
    # one conversation are always processed one at a time; different conversations in parallel.
    MEMORY_JOB_WORKERS = min(8, max(1, env_int("MEMORY_JOB_WORKERS", 2)))
    MEMORY_JOB_MAX_ATTEMPTS = min(10, max(1, env_int("MEMORY_JOB_MAX_ATTEMPTS", 5)))
    MEMORY_JOB_LEASE_SECONDS = min(900, max(60, env_int("MEMORY_JOB_LEASE_SECONDS", 180)))
    MEMORY_RETRIEVAL_DEADLINE_SECONDS = min(10.0, max(0.5, env_float("MEMORY_RETRIEVAL_DEADLINE_SECONDS", 4.0)))
    MEMORY_EPISODE_WINDOW = min(500, max(1, env_int("MEMORY_EPISODE_WINDOW", 500)))
    MEMORY_EPISODE_RETENTION_DAYS = min(3650, max(1, env_int("MEMORY_EPISODE_RETENTION_DAYS", 180)))

    # Hybrid tool router. The master flag and mode both default to safe/off;
    # invalid modes are normalized to off rather than accidentally enforcing.
    TOOL_ROUTER_ENABLED = env_bool("TOOL_ROUTER_ENABLED", False)
    TOOL_ROUTER_MODE = os.getenv("TOOL_ROUTER_MODE", "off").strip().lower()
    if TOOL_ROUTER_MODE not in {"off", "shadow", "enforce"}:
        TOOL_ROUTER_MODE = "off"
    TOOL_ROUTER_MAX_CANDIDATES = min(32, max(1, env_int("TOOL_ROUTER_MAX_CANDIDATES", 8)))
    # Quality-first: when the authorized catalog is this small or smaller, skip routing and give
    # the planner every tool. A small schema is cheap (and prompt-cached) compared with the cost of
    # a wrong shortlist. Set 0 to always route.
    # "plugin": pick the connector(s) a request is about and expose ALL of their tools (robust:
    # the planner chooses the operation). "tool": legacy per-tool shortlist (cheaper, can hide the
    # right tool). Unknown/ambiguous requests always fail open to every authorized tool.
    TOOL_ROUTER_GRANULARITY = os.getenv("TOOL_ROUTER_GRANULARITY", "plugin").strip().lower()
    if TOOL_ROUTER_GRANULARITY not in {"plugin", "tool"}:
        TOOL_ROUTER_GRANULARITY = "plugin"
    TOOL_ROUTER_MAX_PLUGINS = min(6, max(1, env_int("TOOL_ROUTER_MAX_PLUGINS", 3)))
    TOOL_ROUTER_MIN_TOOLS = max(0, env_int("TOOL_ROUTER_MIN_TOOLS", 40))
    TOOL_ROUTER_HIGH_THRESHOLD = min(1.0, max(0.0, env_float("TOOL_ROUTER_HIGH_THRESHOLD", 0.82)))
    TOOL_ROUTER_MEDIUM_THRESHOLD = min(
        TOOL_ROUTER_HIGH_THRESHOLD,
        max(0.0, env_float("TOOL_ROUTER_MEDIUM_THRESHOLD", 0.65)),
    )
    TOOL_ROUTER_MIN_MARGIN = min(1.0, max(0.0, env_float("TOOL_ROUTER_MIN_MARGIN", 0.10)))
    # Empty means the optional classifier is unavailable and routing fails open.
    # Operators must explicitly choose a small model supported by their provider.
    TOOL_ROUTER_CLASSIFIER_MODEL = os.getenv("TOOL_ROUTER_CLASSIFIER_MODEL", "").strip()
    TOOL_ROUTER_CLASSIFIER_TIMEOUT_SECONDS = min(
        8.0, max(0.5, env_float("TOOL_ROUTER_CLASSIFIER_TIMEOUT_SECONDS", 4.0)),
    )
    MAX_SUBQUERIES = env_int("MAX_SUBQUERIES", 3)
    MAX_EVIDENCE_CHUNKS = env_int("MAX_EVIDENCE_CHUNKS", 8)
    MAX_EVIDENCE_CHARS = env_int("MAX_EVIDENCE_CHARS", 24000)
    DOCUMENT_CONTEXT_MAX_CHARS = env_int("DOCUMENT_CONTEXT_MAX_CHARS", 36000)
    # Larger default batches = fewer map calls (faster, fewer rate-limit hits, better
    # cross-section coherence). document_ops still clamps this to the real window.
    MAX_DOCUMENT_OPERATION_BATCH_CHARS = env_int("MAX_DOCUMENT_OPERATION_BATCH_CHARS", 24000)
    # Output budget for each document map/reduce call. Reasoning models spend part of
    # this on hidden chain-of-thought, so 700 frequently produced an empty reply.
    DOCUMENT_MAP_MAX_TOKENS = max(256, env_int("DOCUMENT_MAP_MAX_TOKENS", 1400))
    DOCUMENT_MAP_CONCURRENCY = max(1, env_int("DOCUMENT_MAP_CONCURRENCY", 3))
    MAX_ACTIVE_CHAT_GENERATIONS = max(1, env_int("MAX_ACTIVE_CHAT_GENERATIONS", 2))
    MAX_WAITING_CHAT_GENERATIONS = max(0, env_int("MAX_WAITING_CHAT_GENERATIONS", 1))
    CHAT_QUEUE_WAIT_SECONDS = max(0.1, env_float("CHAT_QUEUE_WAIT_SECONDS", 5.0))
    # chars-per-token used by agent/token_estimate.py (see that module's docstring).
    TOKEN_ESTIMATE_CHARS_PER_TOKEN = float(os.getenv("TOKEN_ESTIMATE_CHARS_PER_TOKEN", "3.0"))
    DOCUMENT_CONTEXT_TIMEOUT = float(os.getenv("DOCUMENT_CONTEXT_TIMEOUT", "20.0"))
    # Agent loop bounds. A turn ends at whichever limit is reached first; the respond step
    # then discloses the limit and answers from the partial evidence.
    AGENT_MAX_ITERATIONS = max(1, env_int("AGENT_MAX_ITERATIONS", 8))
    MAX_EXECUTION_STEPS = max(1, env_int("MAX_EXECUTION_STEPS", 12))
    MAX_EXECUTION_WALL_SECONDS = max(1.0, float(os.getenv("MAX_EXECUTION_WALL_SECONDS", "90")))
    MAX_PARALLEL_STEPS = max(1, env_int("MAX_PARALLEL_STEPS", 4))
    EXECUTION_STEP_TIMEOUT_SECONDS = max(0.1, float(os.getenv("EXECUTION_STEP_TIMEOUT_SECONDS", "30")))
    # Per-goal broadening attempts after an empty or failed result, and per-call
    # argument self-corrections after a validation or grounding rejection.
    AGENT_MAX_REFORMULATIONS = max(0, env_int("AGENT_MAX_REFORMULATIONS", 2))
    AGENT_MAX_ARGUMENT_RETRIES = max(0, env_int("AGENT_MAX_ARGUMENT_RETRIES", 3))
    PROVIDER_MAX_RETRIES = max(0, env_int("PROVIDER_MAX_RETRIES", 2))
    PROVIDER_RETRY_BASE_SECONDS = max(0.0, float(os.getenv("PROVIDER_RETRY_BASE_SECONDS", "0.25")))
    PROVIDER_RETRY_MAX_SECONDS = max(0.0, float(os.getenv("PROVIDER_RETRY_MAX_SECONDS", "2")))
    PROVIDER_CIRCUIT_FAILURE_THRESHOLD = max(1, env_int("PROVIDER_CIRCUIT_FAILURE_THRESHOLD", 4))
    PROVIDER_CIRCUIT_OPEN_SECONDS = max(0.1, float(os.getenv("PROVIDER_CIRCUIT_OPEN_SECONDS", "30")))
    # One agent-model request, including reasoning, must finish within this many seconds.
    PLANNER_TIMEOUT = max(5.0, env_float("PLANNER_TIMEOUT", 60.0))
    LLM_CALL_ATTEMPTS = env_int("LLM_CALL_ATTEMPTS", 3)
    # Comma-separated fallback model IDs tried on the final attempt when the
    # primary model returns empty content. Empty = no fallback.
    LLM_FALLBACK_MODELS = os.getenv("LLM_FALLBACK_MODELS", "").strip()
    # When finish_reason=length, escalate max_tokens on retry up to this cap.
    # Default 8192 gives thinking models enough room for both CoT and answer.
    LLM_LENGTH_RETRY_MAX_TOKENS = env_int("LLM_LENGTH_RETRY_MAX_TOKENS", 8192)
    # Optional reasoning control for answer-generation calls (not the planner).
    # Values: none | off | low | medium | high | "" (empty = provider default / no change).
    # Set to "off" to disable hidden chain-of-thought on thinking models such as
    # qwen3.5-9b routed via OpenRouter, preventing reasoning-budget exhaustion.
    # MODEL_NAME_MEDIUM can also be set to a non-thinking model as an alternative.
    ANSWER_REASONING_MODE = os.getenv("ANSWER_REASONING_MODE", "").strip().lower()
    CONFIRMATION_TTL_SECONDS = max(1, env_int("CONFIRMATION_TTL_SECONDS", 900))
    MAX_DOCUMENT_SELECTION = env_int("MAX_DOCUMENT_SELECTION", 8)

    # RAG
    RAG_SERVICE_URL = os.getenv("RAG_SERVICE_URL", "http://rag:8004")

    # Integrations
    INTEGRATIONS_SERVICE_URL = os.getenv("INTEGRATIONS_SERVICE_URL", "http://integrations:8006")
    USER_SERVICE_URL = os.getenv("USER_SERVICE_URL", "http://user:8005")
    # D9 FIX: RAG_TOP_K default raised from 5 to 8 to match MAX_EVIDENCE_CHUNKS.
    # Previously RAG_TOP_K=5 (default) vs MAX_EVIDENCE_CHUNKS=8 meant the top-K
    # setting was the binding constraint; with env override RAG_TOP_K=10 the top 2
    # results were silently discarded. Aligning defaults prevents silent data loss.
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", "8"))
    RAG_TIMEOUT = float(os.getenv("RAG_TIMEOUT", "3.0"))
    INTERNAL_SECRET = os.getenv("INTERNAL_SECRET", "change-me-internal-secret")
    DEFAULT_TENANT_ID = os.getenv("DEFAULT_TENANT_ID", "default")
    DEFAULT_USER_TIMEZONE = os.getenv("DEFAULT_USER_TIMEZONE", "").strip()

    # Redis (rate limiting)
    REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
    RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"
    # When Redis is unavailable, protected writes are denied (reads still fail open).
    RATE_LIMIT_FAIL_CLOSED_WRITES = env_bool("RATE_LIMIT_FAIL_CLOSED_WRITES", True)

    # Default per-plugin tool call timeout (seconds); individual tools may override
    PLUGIN_CALL_TIMEOUT = int(os.getenv("PLUGIN_CALL_TIMEOUT", "30"))

    # Per-user per-plugin READ tool rate limit (calls/minute). 0 = disabled.
    INTEGRATION_READ_RATE_LIMIT = max(0, env_int("INTEGRATION_READ_RATE_LIMIT", 60))

    # Redis TTL for plugin connectivity status cache (seconds)

    # Maximum characters of a tool result passed to the LLM
    MAX_TOOL_RESULT_LEN = int(os.getenv("MAX_TOOL_RESULT_LEN", "12000"))
    # Planner-facing tool messages are compacted independently from the full
    # canonical result retained for grounding and the final response.
    AGENT_TOOL_RESULT_CONTEXT_CHARS = max(1000, min(12000, env_int("AGENT_TOOL_RESULT_CONTEXT_CHARS", 3600)))

    # Token budget for evidence/tool text assembled by tools.py (input to the LLM).
    # NOTE: conversation history is budgeted separately in agent/context_budget.py
    # (history_budget_tokens / inturn_budget_tokens) and the agent loop re-fits the
    # whole prompt with fit_messages_to_budget() before every planner call.
    #
    # Formula: CONTEXT_WINDOW - MAX_TOKENS - _PROMPT_OVERHEAD_TOKENS
    #
    # _PROMPT_OVERHEAD_TOKENS = 2100: legacy SYSTEM_PROMPT plus always-on
    # READ contract (P0/P1), HumanMessage framing, untrusted-block wrapper,
    # and safety margin.
    #
    # NOTE: This startup check is a necessary but not sufficient condition. Runtime
    # enforcement uses the calibrated estimator in agent/token_estimate.py: the
    # history window is token-budgeted and the agent loop compacts the oldest tool
    # results when the whole prompt would exceed the planner window.
    # Minimum viable CONTEXT_WINDOW at the startup-check level is 3301 tokens
    # when MAX_TOKENS=1200.
    #
    # Operators running large-context models must set CONTEXT_WINDOW to the
    # actual model context window (e.g. CONTEXT_WINDOW=131072 for Nemotron 550B).
    # The startup reserve is conservative; request-level READ modules reduce the
    # evidence/history room further according to the actual composed prompt.
    #
    # Explicit env override MAX_CONTEXT_BUDGET=N: capped to the derived available
    # value so it cannot exceed the context window. Set to 0 to use derivation.
    _PROMPT_OVERHEAD_TOKENS = 2100
    _raw_available = (
        int(os.getenv("CONTEXT_WINDOW", "131072"))
        - int(os.getenv("MAX_TOKENS", "2048"))
        - _PROMPT_OVERHEAD_TOKENS
    )
    if _raw_available < 1:
        raise ValueError(
            f"Context window configuration leaves no room for evidence. "
            f"CONTEXT_WINDOW={os.getenv('CONTEXT_WINDOW', '4096')} "
            f"MAX_TOKENS={os.getenv('MAX_TOKENS', '1200')} "
            f"overhead={_PROMPT_OVERHEAD_TOKENS} (SYSTEM_PROMPT + P0/P1 + framing): "
            f"available={_raw_available}. "
            f"Set CONTEXT_WINDOW >= {int(os.getenv('MAX_TOKENS', '1200')) + _PROMPT_OVERHEAD_TOKENS + 1} "
            f"or reduce MAX_TOKENS."
        )
    # LLM_LENGTH_RETRY_MAX_TOKENS must not exceed CONTEXT_WINDOW (leave at least
    # _PROMPT_OVERHEAD_TOKENS for input). Clamp silently at startup so operators
    # get a working service even with an oversized value.
    _length_retry_cap = env_int("LLM_LENGTH_RETRY_MAX_TOKENS", 8192)
    _cw = int(os.getenv("CONTEXT_WINDOW", "131072"))
    if _length_retry_cap >= _cw:
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "LLM_LENGTH_RETRY_MAX_TOKENS=%d >= CONTEXT_WINDOW=%d; "
            "clamping to %d.",
            _length_retry_cap, _cw, max(1, _cw - _PROMPT_OVERHEAD_TOKENS - 1),
        )
    _explicit = env_int("MAX_CONTEXT_BUDGET", 0)
    MAX_CONTEXT_BUDGET = min(_explicit, _raw_available) if _explicit > 0 else _raw_available

    # Leave room for planner input: the completion budget must not consume the window.
    if CONTEXT_WINDOW - PLANNER_MAX_TOKENS < 1:
        raise ValueError(
            f"CONTEXT_WINDOW={CONTEXT_WINDOW} - PLANNER_MAX_TOKENS={PLANNER_MAX_TOKENS} "
            "leaves no room for agent input. Reduce PLANNER_MAX_TOKENS or increase CONTEXT_WINDOW."
        )

    # Known context window limits for configured models (documented, not runtime-verified).
    # No provider API returns the actual context window at request time.
    # Operators must set CONTEXT_WINDOW to match the active model.
    # Emit a startup warning if CONTEXT_WINDOW exceeds the known limit.
    _KNOWN_CONTEXT_LIMITS: dict[str, int] = {
        "gpt-4o-mini": 128000,
        "gpt-4o": 128000,
        "gpt-4": 8192,
        "gpt-3.5-turbo": 16385,
        "nvidia/nemotron-3-ultra-550b-a55b:free": 131072,
        "nvidia/nemotron-3.5-super-vl:free": 131072,
        "qwen/qwen3.5-9b": 131072,
        "openai/gpt-oss-120b": 131072,
        "llama3.2:1b": 131072,
        "llama3.2:3b": 131072,
        # Qwen3.5-4B: documented context window is 32 768 tokens.
        # Operators must set CONTEXT_WINDOW<=32768 when using this model.
        "qwen3.5:4b": 32768,
    }
    _context_window_value = (
        RESPOND_CONTEXT_WINDOW_OVERRIDE or int(os.getenv("CONTEXT_WINDOW", "131072"))
    )
    _auto_router_enabled = env_bool("AUTO_ROUTER_ENABLED", False)
    if _auto_router_enabled:
        # Tier deployments are selected by the answer router; all are validated.
        # Keep the legacy model too because it is the fallback for omitted tiers.
        _legacy_model = os.getenv("MODEL_NAME", "nvidia/nemotron-3-ultra-550b-a55b:free")
        _configured_model_names = [
            ("MODEL_NAME", _legacy_model),
            ("MODEL_NAME_SIMPLE", os.getenv("MODEL_NAME_SIMPLE") or _legacy_model),
            ("MODEL_NAME_MEDIUM", os.getenv("MODEL_NAME_MEDIUM") or _legacy_model),
            ("MODEL_NAME_COMPLEX", os.getenv("MODEL_NAME_COMPLEX") or _legacy_model),
            ("PLANNER_MODEL", os.getenv("PLANNER_MODEL", "openai/gpt-oss-120b")),
        ]
    else:
        _legacy_model = os.getenv("MODEL_NAME", "nvidia/nemotron-3-ultra-550b-a55b:free")
        _configured_model_names = [
            ("MODEL_NAME", _legacy_model),
            ("MODEL_NAME_SIMPLE", os.getenv("MODEL_NAME_SIMPLE") or _legacy_model),
            ("MODEL_NAME_MEDIUM", os.getenv("MODEL_NAME_MEDIUM") or _legacy_model),
            ("MODEL_NAME_COMPLEX", os.getenv("MODEL_NAME_COMPLEX") or _legacy_model),
            ("PLANNER_MODEL", os.getenv("PLANNER_MODEL", "openai/gpt-oss-120b")),
        ]

    _planner_fallback = os.getenv("PLANNER_FALLBACK_MODEL", "").strip()
    if _planner_fallback:
        _configured_model_names.append(("PLANNER_FALLBACK_MODEL", _planner_fallback))
    _respond_fallback = os.getenv("RESPOND_FALLBACK_MODEL", "").strip()
    if _respond_fallback:
        _configured_model_names.append(("RESPOND_FALLBACK_MODEL", _respond_fallback))

    _seen_context_models: set[tuple[str, bool]] = set()
    for _model_env, _configured_model in _configured_model_names:
        _model_key = str(_configured_model or "").strip()
        if _model_key not in _KNOWN_CONTEXT_LIMITS:  # some table keys keep their provider prefix
            for _provider_prefix in ("openrouter/", "openai/", "ollama_chat/", "ollama/"):
                if _model_key.startswith(_provider_prefix):
                    _model_key = _model_key[len(_provider_prefix):]
                    break
        # Planner models run with the planner window, answer models with the answer window.
        _is_planner_model = _model_env in ("PLANNER_MODEL", "PLANNER_FALLBACK_MODEL")
        _window_name = "PLANNER_CONTEXT_WINDOW" if _is_planner_model else "CONTEXT_WINDOW"
        _window_value = PLANNER_CONTEXT_WINDOW if _is_planner_model else _context_window_value
        if not _model_key or (_model_key, _is_planner_model) in _seen_context_models:
            continue
        _seen_context_models.add((_model_key, _is_planner_model))
        _known_limit = _KNOWN_CONTEXT_LIMITS.get(_model_key)
        if _known_limit is not None and _window_value > _known_limit:
            raise ValueError(
                f"{_window_name}={_window_value} exceeds the documented context "
                f"limit of {_known_limit} tokens for {_model_env}='{_configured_model}'. "
                f"Set {_window_name}<={_known_limit}. The window must fit the smallest "
                "model it is used with (set RESPOND_CONTEXT_WINDOW / PLANNER_CONTEXT_WINDOW "
                "separately when the planner and answer models differ). If the model has a "
                "newer or custom context limit, update _KNOWN_CONTEXT_LIMITS accordingly."
            )
        if _known_limit is None:
            # Unknown model: warn rather than fail. Runtime token-budget guards
            # continue to use the configured shared CONTEXT_WINDOW.
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "%s='%s' is not in _KNOWN_CONTEXT_LIMITS; %s=%s will be "
                "used as-is. Set it no higher than this model's real context window.",
                _model_env, _configured_model, _window_name, _window_value,
            )

    if not os.getenv("PLANNER_FALLBACK_MODEL", "").strip():
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "PLANNER_FALLBACK_MODEL is empty: a planner-provider outage will fail every chat "
            "turn. Set PLANNER_FALLBACK_MODEL (and RESPOND_FALLBACK_MODEL) to a model that "
            "supports tool calling to enable one-shot failover."
        )

    # Validate LLM_PROVIDER at import time so an unsupported provider is
    # rejected before any request is served. warmup() swallows exceptions,
    # so a runtime-only check in get_llm() would not surface until the first
    # real provider call. The three supported values match llm_factory.get_llm().
    _SUPPORTED_PROVIDERS = {"openai", "openrouter", "ollama"}
    _configured_provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
    if _configured_provider not in _SUPPORTED_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER='{_configured_provider}' is not supported. "
            f"Supported providers: {sorted(_SUPPORTED_PROVIDERS)}. "
            "Set LLM_PROVIDER to one of the supported values in .env."
        )

    # Production-only: CONTEXT_WINDOW must be at least 8192 so the agent has
    # a usable evidence budget. Values below this produce near-empty context
    # windows after system prompt and output reserve are subtracted.
    _is_prod = os.getenv("DEVELOP", "false").lower() != "true"
    if _is_prod and int(os.getenv("CONTEXT_WINDOW", "131072")) < 8192:
        raise ValueError(
            f"CONTEXT_WINDOW={os.getenv('CONTEXT_WINDOW')} is too small for production. "
            "Set CONTEXT_WINDOW >= 8192 (recommended: match the actual model context window)."
        )
    # INTERNAL_SECRET must not be a placeholder in production.
    # In development (DEVELOP=true) a warning is emitted; in production startup is aborted.
    _internal_secret = os.getenv("INTERNAL_SECRET", "change-me-internal-secret")
    _internal_secret_placeholders = {
        "change-me-internal-secret", "", "secret", "changeme", "change-me-in-production",
    }
    _internal_secret_unsafe = (
        not _internal_secret.strip()
        or _internal_secret.strip().casefold() in _internal_secret_placeholders
    )
    if _internal_secret_unsafe:
        if os.getenv("DEVELOP", "false").lower() == "true":
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "INTERNAL_SECRET is set to a known placeholder value. "
                "Set a unique high-entropy value before any shared or production deployment."
            )
        else:
            raise ValueError(
                "INTERNAL_SECRET must be set to a unique, non-placeholder value in production. "
                "Set INTERNAL_SECRET to a high-entropy random string in your environment."
            )
        
    # Exchange names (used as destination/source in acall_service)
    EXCHANGE_REST_API     = "wl_rest_api_exchange"
    EXCHANGE_USER         = "wl_user_exchange"
    EXCHANGE_SESSION      = "wl_session_exchange"
    EXCHANGE_CHAT         = "wl_chat_exchange"
    EXCHANGE_RAG          = "wl_rag_exchange"
    EXCHANGE_INTEGRATIONS = "wl_integrations_exchange"
    EXCHANGE_NOTIFY       = "wl_notify_exchange"


