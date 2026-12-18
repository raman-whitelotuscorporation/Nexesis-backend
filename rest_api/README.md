# rest_api — API Gateway

Single public-facing entry point for all Nexesis services.

**Port:** `8000`

## Responsibilities

- JWT authentication (Bearer token validation)
- Request proxying to downstream services
- CORS middleware
- Rate limiting (Redis-backed)
- Injects `X-User-Id` + `X-User-Role` headers for downstream trust

## Routes

| Prefix | Upstream |
|---|---|
| `/api/user` | `user:8005` |
| `/api/session` | `session:8002` |
| `/api/chat` | `chat:8001` |
| `/api/rag` | `rag:8004` |
| `/api/integrations` | `integrations:8006` |
| `/api/notify` | `notify:8007` |

## Public routes (no JWT required)

```
POST /api/user/register
POST /api/user/login
POST /api/user/refresh
GET  /api/user/ping
GET  /api/health
```

## Development

```bash
make run    # hot reload on :8000
make test
make lint
```

## Key files

```
package/app/
├── main.py          # FastAPI app + middleware stack
├── api/proxy.py     # Route table + httpx proxy
├── auth/middleware.py  # JWTAuthMiddleware
└── settings.py
```
