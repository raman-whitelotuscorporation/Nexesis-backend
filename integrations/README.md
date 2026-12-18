# integrations — Integrations Service

External tool integrations for the Nexesis plugin system.
All responses are Redis-cached (default TTL: 60s).

**Port:** `8006`

## Supported Integrations

| Tool | Endpoints |
|---|---|
| Gmail | `GET /gmail/auth` · `/gmail/callback` · `/gmail/inbox` · `/gmail/search` · `POST /gmail/send` |
| Google Drive | `GET /google_drive/auth` · `/google_drive/callback` · `/google_drive/files` · `/google_drive/search` |
| Google Calendar | `GET /google_cal/auth` · `/google_cal/callback` · `/google_cal/events` |
| Jira | `GET /jira/auth` · `/jira/callback` · `/jira/issues` · `/jira/issue/{key}` |
| Slack | `GET /slack/auth` · `/slack/callback` · `POST /slack/message` · `GET /slack/channels` · `/slack/history` |
| Teams | `GET /teams/auth` · `/teams/callback` · `POST /teams/message` · `GET /teams/channels` |

All endpoints are prefixed with `/api/integrations-svc/`.

## MCP Server

JSON-RPC 2.0 endpoint at `POST /mcp` — used by the chat agent pipeline.

## Development

```bash
make env
make run    # hot reload on :8006
make test
make lint
```

## Key files

```
package/app/
├── handlers/
│   └── integration_handlers.py  # OAuth handlers for all 6 integrations
├── managers/
│   ├── cache.py          # Redis JSON cache
│   ├── connections.py    # Plugin connection state
│   ├── jira_client.py
│   ├── slack_client.py
│   ├── gmail_client.py
│   ├── google_drive_client.py
│   ├── google_cal_client.py
│   └── teams_client.py
├── mcp/
│   └── server.py         # MCP JSON-RPC 2.0 server
└── settings.py
```

## Environment variables

| Variable | Description |
|---|---|
| `GMAIL_CLIENT_ID` + `GMAIL_CLIENT_SECRET` + `GMAIL_REDIRECT_URI` | Google OAuth credentials (shared by Gmail, Google Drive, Google Calendar) |
| `JIRA_CLIENT_ID` + `JIRA_CLIENT_SECRET` + `JIRA_REDIRECT_URI` | Jira OAuth 3LO credentials |
| `SLACK_CLIENT_ID` + `SLACK_CLIENT_SECRET` + `SLACK_REDIRECT_URI` + `SLACK_SIGNING_SECRET` | Slack OAuth v2 credentials |
| `TEAMS_CLIENT_ID` + `TEAMS_CLIENT_SECRET` + `TEAMS_TENANT_ID` + `TEAMS_REDIRECT_URI` | Microsoft Teams OAuth credentials |
