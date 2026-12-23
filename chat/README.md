# chat — Chat Service

Core AI service. Runs the 12-stage LangGraph agent pipeline, manages plugins,
and exposes the MCP server.

**Port:** `8001`

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/chat-svc/ping` | Health check |
| `POST` | `/api/chat-svc/stream` | Streaming chat (SSE) |

## Agent Pipeline (12 stages)

```
safety → context → intent → auth → tool_dispatch
→ llm → format_response → (generative bypass)
```

- `general_qa` → direct LLM, no RAG
- `search_knowledge_base` → ChromaDB → LLM
- `generate_flowchart` → Ollama Mermaid → `[MERMAID]...[/MERMAID]`
- `generate_image` → Pollinations.ai → `[IMAGE]...[/IMAGE]`
- `@Plugin` → integrations service → LLM

## Plugins

`@Gmail` `@GoogleDrive` `@GoogleCalendar` `@Jira` `@Slack` `@Teams`

## Development

```bash
make env
make run    # hot reload on :8001
make test
make lint
```

## Key files

```
package/app/
├── agent/
│   ├── agent.py    # stream_agent_response()
│   ├── graph.py    # LangGraph wiring
│   ├── nodes.py    # 12 pipeline nodes
│   ├── tools.py    # generate_flowchart, generate_image, search_knowledge_base
│   └── state.py    # AgentState TypedDict
├── handlers/
│   ├── chat_handlers.py  # Router
│   └── chat_stream.py    # POST /stream (extracted handler)
├── plugins/
│   ├── base.py       # BasePlugin
│   ├── registry.py   # Plugin registry
│   ├── startup.py    # Register all plugins
│   ├── email/
│   ├── google_cal/
│   ├── google_drive/
│   ├── jira/
│   ├── slack/
│   └── teams/
└── settings.py
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama endpoint |
| `MODEL_NAME` | `nexesis` | Ollama model name |
| `RAG_SERVICE_URL` | `http://rag:8004` | RAG service URL |
| `MAX_HISTORY_MESSAGES` | `6` | Messages loaded per request |

## Reasoning-model settings

Thinking models (e.g. `qwen/qwen3.5-9b` routed via OpenRouter as `MODEL_NAME_MEDIUM`) spend
part of their `max_tokens` budget on hidden chain-of-thought before emitting the visible answer.
With the default `MAX_TOKENS=2048` the entire budget can be consumed by reasoning, producing
an empty response (`finish_reason=length`).

Two mitigations (use either or both):

1. **Disable reasoning** — set `ANSWER_REASONING_MODE=off`. This sends
   `{"reasoning": {"exclude": true}}` to OpenRouter for every answer-generation call,
   guaranteeing the full token budget goes to the visible answer.
2. **Use a non-thinking model** — set `MODEL_NAME_MEDIUM` to a model that does not perform
   hidden chain-of-thought (e.g. `mistralai/mistral-7b-instruct`).

| Variable | Default | Description |
|---|---|---|
| `ANSWER_REASONING_MODE` | `""` (provider default) | Reasoning control for answer calls: `off` \| `low` \| `medium` \| `high` \| `""` |
| `LLM_LENGTH_RETRY_MAX_TOKENS` | `8192` | Max tokens cap when escalating on `finish_reason=length` |
| `LLM_FALLBACK_MODELS` | `""` | Comma-separated fallback model IDs tried on the final attempt |
