from __future__ import annotations

import json
import logging
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """Emit one structured JSON record per log event for CloudWatch ingestion."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def get_logging_config(log_level: str, json_format: bool, api: bool = False):
    formatter = (
        {"()": JsonFormatter}
        if json_format
        else {
            "format": "[%(asctime)s] %(levelname)s in %(module)s - %(name)s: %(message)s",
        }
    )
    config = {
        "version": 1,
        "disable_existing_loggers": True,
        "formatters": {"default": formatter},
        "handlers": {
            "console": {
                "level": log_level,
                "class": "logging.StreamHandler",
                "formatter": "default",
            }
        },
    }

    service_loggers = {
        "main": {"level": log_level, "handlers": ["console"]},
        "app": {"level": log_level, "handlers": ["console"]},
        "package": {"level": log_level, "handlers": ["console"]},
        "sharedlib": {"level": log_level, "handlers": ["console"]},
    }

    api_loggers = {
        "multipart": {"level": "ERROR", "handlers": ["console"], "propagate": False},
        "main": {"level": log_level, "handlers": ["console"]},
        "app": {"level": log_level, "handlers": ["console"]},
        "package": {"level": log_level, "handlers": ["console"]},
        "uvicorn": {"handlers": ["console"], "level": log_level, "propagate": False},
        "uvicorn.error": {"handlers": ["console"], "level": log_level, "propagate": False},
        "uvicorn.access": {"handlers": ["console"], "level": log_level, "propagate": False},
        "sharedlib": {"level": log_level, "handlers": ["console"]},
    }

    config["loggers"] = api_loggers if api else service_loggers
    return config
