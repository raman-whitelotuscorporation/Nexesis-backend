<p align="center">
  <img src="https://raw.githubusercontent.com/raman-whitelotuscorporation/Nexesis-frontend/main/public/branding/client-logo.webp" alt="Nexesis logo" width="104" />
</p>
 
<h1 align="center">Nexesis</h1>

<p align="center">
  <strong>A unified AI assistant for conversations, knowledge-base retrieval, and connected work tools.</strong>
</p>

<p align="center">
  <a href="https://54.81.1.130.nip.io/docs/">Product & Engineering Documentation</a>
</p>

---

## Overview

**Nexesis** is an AI assistant application built around a browser-based chat workspace, an application-managed knowledge base, and integrations with productivity and collaboration platforms.

The application combines a **Next.js frontend** with a set of **Python services**. A FastAPI gateway provides the browser-facing API, the Chat service orchestrates assistant requests through LangGraph, and RabbitMQ connects the gateway to the User, Session, and RAG workers. PostgreSQL with pgvector provides relational and vector storage. The Integrations service contains provider clients, OAuth-related routes, webhook handlers, and an MCP endpoint.

The language-model provider and model are selected through server-side configuration. The repository's model factory contains provider paths for OpenRouter, OpenAI, and Ollama.

> **Implementation scope:** This README describes functionality and deployment structure found in the repository. The presence of an implementation does not, by itself, confirm that every provider workflow is configured, operational, or accepted for production. Runtime behavior depends on credentials, permissions, infrastructure, and end-to-end verification.

## Application preview

The following image is the application preview included in the repository.

![Nexesis chat workspace](https://raw.githubusercontent.com/raman-whitelotuscorporation/Nexesis-frontend/main/public/app-preview.png)

## Current capabilities

### Conversational assistant

- Browser-based chat interface with streamed assistant responses.
- Server-Sent Events (SSE) for chat status, response tokens, document-selection events, errors, and completion events.
- Conversation creation, session listing, session switching, title updates, history retrieval, and deletion.
- Chat history is loaded for the selected session and stored through the application's backend services.
- A LangGraph workflow coordinates safety checks, context loading, intent resolution, authorization, tool dispatch, model interaction, and response formatting.
- Model-provider selection is configurable through `LLM_PROVIDER`, `MODEL_NAME`, and the related environment settings.

### Knowledge base and retrieval

The application includes a knowledge-base interface and a separate RAG worker. The implemented paths cover text ingestion, file ingestion, document listing, retrieval, document-context access, document publishing state, and document deletion.

The file extractor in the REST API supports the following extensions:

`PDF`, `TXT`, `MD`, `CSV`, `TSV`, `JSON`, `XML`, `HTML`, `HTM`, `RTF`, `EML`, `DOCX`, `XLSX`, `PPTX`, `ODT`, `ODS`, `ODP`, `PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `TIF`, and `TIFF`.

Image uploads use OCR to extract text. OCR availability depends on the extraction runtime and its installed dependencies. Legacy binary Office formats (`DOC`, `XLS`, and `PPT`) are not included in the supported extension set.

The RAG implementation uses:

- PostgreSQL with the `pgvector` extension for vector storage.
- `fastembed` with the configured embedding model; the sample configuration uses `BAAI/bge-small-en-v1.5` with 384 dimensions.
- Configurable chunk size, overlap, retrieval limits, score thresholds, cache settings, and optional reranking.
- A configurable document-size limit. The sample environment file sets `MAX_DOCUMENT_SIZE_MB=20`; the effective value is configuration-dependent.
- Optional S3-compatible object storage when the relevant bucket and AWS/S3 settings are supplied.

### Accounts and sessions

The API and backend handlers contain flows for:

- User registration, login, token refresh, and logout.
- Authenticated profile retrieval and updates.
- Password changes.
- Conversation session creation, listing, retrieval, renaming, history retrieval, and deletion.
- Role-aware and tenant-aware request handling in the relevant service paths.

### Connected integrations

The repository contains provider modules and integration-service code for six platforms:

| Integration | Provider area represented in the code |
| --- | --- |
| **Gmail** | Email search and retrieval, inbox and thread access, drafts, and attachment-related operations. |
| **Google Drive** | File and folder discovery, search, metadata, content, and spreadsheet-reading operations. |
| **Google Calendar** | Calendar discovery and event retrieval, with event-management operations also present in the provider code. |
| **Jira** | Project discovery, issue search, and issue retrieval, with issue-creation code also present. |
| **Slack** | Channel discovery and channel-history retrieval, with message-posting code also present. |
| **Microsoft Teams** | Team, channel, member, and message-related operations, including message-search and message-posting code paths. |

The frontend contains an integration catalogue and OAuth connection flows for these providers. Actual capabilities depend on provider configuration, OAuth scopes, the connected identity, and the effective server-side permission policy. A provider appearing in the catalogue does not establish that it is connected or fully operational.

### Integration permissions and action boundaries

The Chat service has a central tool registry and a database-backed permission layer. The default category policy in the current implementation is:

| Tool category | Default permission result |
| --- | --- |
| `READ` | Allowed |
| `UTILITY` | Allowed |
| `WRITE` | Requires confirmation |
| `DESTRUCTIVE` | Requires confirmation |
| Unknown category | Denied |

A user-specific database override can change the default result. Permission lookup failures are handled as denial, and a plugin must be connected before its tool can be used.

**Important:** The provider code includes write-capable and destructive operations. The current implementation must therefore not be described as enforcing a blanket read-only integration policy. Review registered tools, OAuth scopes, user-specific permission overrides, and confirmation handling before enabling connected accounts in a production environment.

### Integration-service interfaces

The Integrations service contains more than the provider API clients. The inspected application also mounts:

- Provider integration and OAuth routes.
- Webhook routes for supported providers.
- An MCP endpoint and MCP health route.
- OAuth metadata and authorization-related endpoints for the MCP flow.

These interfaces require the corresponding provider and server configuration before they can be used.

## Architecture

Nexesis is split into HTTP-facing services and RabbitMQ-consuming workers.

```mermaid
flowchart TB
    USER[Browser user]
    FE[Next.js frontend]
    API[FastAPI REST API gateway\n:8000]

    subgraph HTTP[HTTP application services]
        CHAT[Chat service\nFastAPI + SSE\n:8001]
        INT[Integrations service\nFastAPI\n:8006]
    end

    subgraph MQ[Message-processing services]
        BROKER[(RabbitMQ)]
        UWORKER[User worker]
        SWORKER[Session worker]
        RWORKER[RAG worker]
    end

    subgraph DATA[Data and supporting infrastructure]
        DB[(PostgreSQL 16\n+ pgvector)]
        REDIS[(Redis 7)]
        S3[(Optional S3 storage)]
    end

    MODEL[Configured LLM provider]
    PROVIDERS[External productivity services]
    DOCS[Zensical documentation site]

    USER --> FE
    FE -->|HTTP API requests| API
    API -->|Chat requests and SSE stream| CHAT
    API -->|OAuth and integration routes| INT
    API <--> BROKER
    CHAT <--> BROKER
    BROKER --> UWORKER
    BROKER --> SWORKER
    BROKER --> RWORKER
    UWORKER --> DB
    SWORKER --> DB
    RWORKER --> DB
    CHAT --> DB
    API -.-> S3
    API --> REDIS
    CHAT --> MODEL
    CHAT --> INT
    INT --> PROVIDERS
```

### Service responsibilities

| Component | Runtime / technology | Responsibility |
| --- | --- | --- |
| **Frontend** | Next.js 14, React 18, TypeScript | Landing, sign-in, sign-up, chat workspace, knowledge-base interface, integrations catalogue, and settings screens. |
| **REST API gateway** | FastAPI | Browser-facing API routes, authentication boundary, request validation, service dispatch, proxy routing, CORS configuration, and optional Redis-backed rate limiting. |
| **Chat service** | FastAPI, LangGraph, LangChain | Chat streaming, agent workflow, model-provider integration, plugin registry, tool authorization, and tool dispatch. |
| **User service** | Python worker, RabbitMQ | User registration, authentication-related operations, profile operations, and user data handling. |
| **Session service** | Python worker, RabbitMQ | Conversation session and message-history operations. |
| **RAG service** | Python worker, FastEmbed, pgvector | Document ingestion, embeddings, vector persistence, retrieval, and document-related operations. |
| **Integrations service** | FastAPI, HTTP clients | Provider API clients, OAuth flows, webhooks, and MCP-related routes. |
| **Shared library** | Python package | Shared database models, messaging helpers, handlers, schemas, security utilities, logging, document extraction, and tenant-scope helpers. |
| **Documentation** | Zensical static site | Product, architecture, API, integration, security, engineering, deployment, testing, and operations documentation. |

The User, Session, and RAG entry points are RabbitMQ consumers in the inspected source. Although the Compose files contain port mappings for these containers, those mappings should not be interpreted as proof that these workers expose public HTTP APIs.

### Infrastructure dependencies

| Dependency | Compose image / implementation | Use in the repository |
| --- | --- | --- |
| PostgreSQL | `pgvector/pgvector:pg16` | Relational persistence and vector storage. |
| Redis | `redis:7` | Supporting cache and rate-limiting paths. |
| RabbitMQ | `rabbitmq:3.13-management` | Inter-service request/reply messaging and worker dispatch. |
| S3-compatible storage | AWS SDK configuration | Optional document-object storage when configured. |
| Language-model provider | OpenRouter, OpenAI, or Ollama adapter | Assistant model interaction. |

## Technology stack

| Area | Technology found in the repository |
| --- | --- |
| Frontend framework | Next.js 14.2, React 18 |
| Frontend language and styling | TypeScript, Tailwind CSS 3 |
| Backend language | Python 3.12 or later |
| API framework | FastAPI, Uvicorn, Pydantic 2 |
| Agent orchestration | LangGraph and LangChain integrations |
| Model adapters | OpenRouter, OpenAI, Ollama |
| Database | PostgreSQL 16, SQLAlchemy, asyncpg |
| Vector search | pgvector, FastEmbed |
| Messaging | RabbitMQ, aio-pika |
| Cache / rate limiting | Redis |
| Document extraction | pypdf, Office/OpenDocument parsers, Pillow, Tesseract OCR support |
| Documentation | Zensical |
| Local orchestration | Docker Compose |
| Production configuration | Docker Compose, Amazon ECR image references, Nginx, Certbot |

## Repository layout

```text
nexesis_ai/
├── frontend/                 # Next.js application
│   ├── public/               # Logo and application preview
│   └── src/                  # Routes, components, hooks, API client, and types
├── rest_api/                 # FastAPI gateway and browser-facing API routes
├── chat/                     # Chat service, LangGraph agent, and plugin registry
├── user/                     # User-management RabbitMQ worker
├── session/                  # Session and history RabbitMQ worker
├── rag/                      # Document and retrieval RabbitMQ worker
├── integrations/             # OAuth, provider clients, webhooks, and MCP routes
├── sharedlib/                # Shared Python implementation
├── docs/                     # Zensical documentation source and build
├── plugin/                   # Plugin metadata and agent skill resources
├── tests/                    # Backend, QA, and provider-oriented test suites
├── base_python_image/        # Shared Python base-image resources
├── nginx/                    # Nginx configuration
├── docker-compose.yaml       # Local backend and documentation stack
├── docker-compose.prod.yaml  # Production-oriented container topology
├── .gitlab-ci.yml            # GitLab build and deployment pipeline
└── .env.example              # Environment-variable template
```

## Getting started

### Prerequisites

For the containerized backend:

- Docker Engine or Docker Desktop.
- Docker Compose plugin (`docker compose`).
- Network access to download the container base images and Python dependencies.
- Credentials for the selected language-model provider.

For the frontend development server:

- Node.js 20 or later.
- npm.

For running Python services and tests outside Docker:

- Python 3.12 or later.
- `uv` for dependency and virtual-environment management.

### 1. Clone the repository

```bash
git clone https://gitlab.com/sunilkunkekar/nexesis_ai.git
cd nexesis_ai
```

### 2. Create the environment file

```bash
cp .env.example .env
```

Edit `.env` before starting the application. At minimum, review the following groups:

| Configuration group | Variables / purpose |
| --- | --- |
| Language model | `LLM_PROVIDER`, `LLM_API_KEY`, `MODEL_NAME`, `LLM_TIMEOUT`, and token/context settings. |
| Database | `POSTGRES_*` and `PGVECTOR_DSN`. |
| Messaging | `RABBIT_URL`, RabbitMQ credentials, exchanges, and queues. |
| Cache | `REDIS_URL`, `LIMITER_REDIS_URI`, and rate-limiter settings. |
| Application security | `JWT_SECRET_KEY`, `INTERNAL_SECRET`, `TOKEN_ENCRYPTION_KEY`, and token-expiry settings. |
| Integrations | Provider-specific client IDs, client secrets, API tokens, and registered redirect URIs. |
| Document storage | `MAX_DOCUMENT_SIZE_MB` and, when used, S3 bucket and AWS settings. |
| Frontend / documentation | Browser-accessible API and documentation URLs. |

The Chat model factory currently supports `LLM_PROVIDER` values `openrouter`, `openai`, and `ollama`. OpenRouter and OpenAI require a valid API key. For Ollama, configure `OLLAMA_BASE_URL` to an address reachable from the Chat container. The example environment file selects OpenRouter; the configured model ID must be available to the provider account.

Generate unique secrets for the deployment. Do not use the example JWT secret, token-encryption placeholder, or local database and RabbitMQ credentials in a production environment. The local Compose file contains development defaults; adjust the Compose configuration and the corresponding service connection settings together when changing local infrastructure credentials.

### 3. Build and start the local backend stack

```bash
docker compose up -d --build
```

The local Compose file starts PostgreSQL, Redis, RabbitMQ, the REST API gateway, Chat, User, Session, RAG, Integrations, and the documentation site. **It does not start the Next.js frontend.**

Check the container state and review service logs:

```bash
docker compose ps
docker compose logs -f rest_api chat integrations
```

### 4. Run database migrations

The User and Session images include Alembic migration scripts. Run them after the containers and database are available:

```bash
docker compose exec user /opt/app/migrate.sh
docker compose exec session /opt/app/migrate.sh
```

The RAG worker initializes its pgvector extension and vector table as part of its startup path. Review migration output and service logs before proceeding.

### 5. Configure and start the frontend

Create `frontend/.env.local` with local browser-accessible URLs:

```dotenv
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_DOCS_URL=http://localhost:3001
```

Then install dependencies and run the development server:

```bash
cd frontend
npm ci
npm run dev
```

Open the application at **http://localhost:3000**.

> **Frontend URL note:** The API client appends `/api/...` to `NEXT_PUBLIC_API_URL`, so set this variable to the API origin (for example, `http://localhost:8000`) rather than an origin that already ends in `/api`. `NEXT_PUBLIC_*` values are used by the browser bundle and are supplied as build arguments in the production frontend Dockerfile. Set the correct values for the target environment and rebuild the frontend when changing build-time values.

### 6. Open local services

| URL | Service |
| --- | --- |
| `http://localhost:3000` | Next.js application (after starting the frontend separately) |
| `http://localhost:3001` | Nexesis documentation site |
| `http://localhost:8000/api/health` | REST API gateway health endpoint |
| `http://localhost:8000/api/docs` | Gateway OpenAPI UI when `DEVELOP=true` |
| `http://localhost:15672` | RabbitMQ management interface in the local Compose configuration |

The Chat and Integrations FastAPI applications also have service-level routes. Their internal endpoints are not a substitute for the supported browser-facing gateway paths.

## API surface

The gateway exposes the browser-facing routes below. Request schemas, authentication behavior, and additional endpoints are documented in `docs/docs/api/` and the route implementation under `rest_api/package/app/api/`.

| Area | Method | Route | Purpose |
| --- | --- | --- | --- |
| Health | `GET` | `/api/health` | Gateway health response. |
| Authentication | `POST` | `/api/auth/register` | Register a user. |
| Authentication | `POST` | `/api/auth/login` | Authenticate a user. |
| Authentication | `POST` | `/api/auth/refresh` | Refresh authentication tokens. |
| Authentication | `POST` | `/api/auth/logout` | End the authenticated session. |
| Profile | `GET` | `/api/profile` | Retrieve the current profile. |
| Profile | `PUT` | `/api/profile` | Update profile fields. |
| Profile | `PUT` | `/api/profile/password` | Change the current password. |
| Chat | `POST` | `/api/chat/stream` | Submit a chat turn and receive an SSE response stream. |
| Sessions | `POST` | `/api/session` | Create a conversation session. |
| Sessions | `GET` | `/api/session/sessions` | List conversation sessions. |
| Sessions | `GET` | `/api/session/{session_id}/history` | Retrieve session history. |
| Sessions | `PATCH` | `/api/session/{session_id}` | Rename a session. |
| Sessions | `DELETE` | `/api/session/{session_id}` | Delete a session. |
| Knowledge base | `POST` | `/api/rag/ingest` | Ingest text into the knowledge base. |
| Knowledge base | `POST` | `/api/rag/ingest/file` | Extract and ingest an uploaded file. |
| Knowledge base | `GET` | `/api/rag/documents` | List available knowledge-base documents. |
| Knowledge base | `DELETE` | `/api/rag/document/{doc_id}` | Delete a document. |
| Knowledge base | `POST` | `/api/rag/document/{doc_id}/publish` | Change a document's published state. |
| Integrations | `GET` | `/api/integrations/status` | Retrieve connection status for providers. |

Authenticated routes require the application authentication context expected by the gateway. Use the API documentation and request schemas rather than relying on the table alone when building clients.

## Development and testing

Each backend service has its own `pyproject.toml`, lock file, and Makefile. From an individual service directory, the common development targets are:

```bash
make env       # Synchronize the service environment with uv
make test      # Run service tests with coverage, followed by Ruff
make lint      # Run Ruff checks
```

Example:

```bash
cd chat
make env
make test
make lint
```

The repository also contains broader test suites under `tests/backend/`, `tests/qa/`, and `tests/v1/`. These include agent regressions, API/contract checks, document workflows, and provider-oriented scenarios. Some suites require configured infrastructure, credentials, or a running application; consult the relevant test configuration before execution.

The User, Session, and RAG services are implemented as RabbitMQ workers. Use their worker entry points and the Compose configuration when developing those services; do not assume the FastAPI `uvicorn` command used by HTTP-facing services applies to every directory.

## Deployment and CI/CD

Two Compose configurations are included:

- **`docker-compose.yaml`** — local development stack. The frontend is run separately with npm.
- **`docker-compose.prod.yaml`** — production-oriented topology using service images referenced from Amazon ECR, a frontend container, the documentation container, Nginx, and Certbot.

The GitLab pipeline configuration defines service image build and publication jobs and a remote deployment job. It uses AWS ECR and SSH-based deployment settings. Configure the required CI/CD variables, runner, AWS access, ECR repository, deployment host, SSH key, and production environment before using that pipeline.

The existence of deployment files does not establish that a particular environment is production-ready. Review secrets, database and broker credentials, hostnames, TLS configuration, health checks, image tags, persistence, backups, and rollout behavior for the target deployment. The current pipeline's lint commands are non-blocking, so pipeline completion should not be treated as proof that all tests or quality checks have passed.

## Security and operational notes

- Keep `.env`, `.env.prod`, `frontend/.env.local`, OAuth client-secret files, provider tokens, and private keys out of source control.
- Replace example and local development credentials before any shared or production deployment.
- Use HTTPS for external access and register provider redirect URIs for the correct environment.
- Treat provider OAuth scopes and registered tool operations as security boundaries. Some provider implementations contain write and destructive actions.
- Review the effective permission policy and user-specific permission records. The default category policy requires confirmation for write and destructive tools; it is not equivalent to a blanket denial of those tools.
- Keep the gateway and internal worker infrastructure on appropriately restricted networks. Do not expose PostgreSQL, Redis, RabbitMQ, internal service ports, or management interfaces publicly without a deliberate security design.
- Configure `ALLOWED_HOSTS`, internal service secrets, JWT settings, token-encryption keys, and rate limiting for the deployment environment.
- Verify tenant and user isolation, access-token lifecycle, OAuth token handling, document visibility, and deletion behavior with the relevant tests before production use.

## Documentation

The repository's Zensical documentation source is under `docs/docs/`. The most relevant starting points are:

- [Product overview](docs/docs/product/overview.md)
- [Feature inventory](docs/docs/product/features.md)
- [Architecture overview](docs/docs/architecture/overview.md)
- [API overview](docs/docs/api/overview.md)
- [API endpoints](docs/docs/api/endpoints.md)
- [Integration overview](docs/docs/integrations/overview.md)
- [Security overview](docs/docs/security/overview.md)
- [Read-only integration policy](docs/docs/security/read-only-integration-policy.md)
- [Engineering setup](docs/docs/engineering/setup.md)
- [Deployment overview](docs/docs/deployment/overview.md)
- [Test strategy](docs/docs/testing/strategy.md)

---

<p align="center">
  <strong>Nexesis</strong><br />
  <sub>Product and engineering documentation maintained alongside the source code.</sub>
</p>
