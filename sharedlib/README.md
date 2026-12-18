# sharedlib

Shared Python library used by all Nexesis services.

## Contents

```
sharedlib/
├── db/
│   ├── database.py     # Async SQLAlchemy engine + session factory
│   └── models.py       # ORM models: User, ChatSession, ChatMessage, Document
├── enum/
│   ├── role.py         # UserRole (ADMIN, MEMBER, VIEWER)
│   ├── intent.py       # IntentEnum — agent intent classification
│   ├── tool.py         # ToolEnum — all available tools
│   ├── plugin.py       # PluginEnum — @mention plugins
│   └── document.py     # DocumentStatus
├── exception/
│   └── exceptions.py   # ServiceException
├── api/
│   ├── exception.py    # CustomHTTPException
│   └── call_helper.py  # call_service_or_raise() async HTTP helper
├── schemas/
│   └── schemas.py      # Pydantic schemas shared across services
└── logging_config.py   # get_logging_config() — centralised logging setup
```

## Usage in services

Each service's `pyproject.toml` declares:

```toml
[tool.uv.sources]
sharedlib = { path = "../sharedlib", editable = true }
```

Then imports:

```python
from sharedlib.enum.role import UserRole
from sharedlib.enum.intent import IntentEnum
from sharedlib.api.exception import CustomHTTPException
from sharedlib.logging_config import get_logging_config
```
