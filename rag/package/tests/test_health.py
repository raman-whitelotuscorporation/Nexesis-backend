"""Smoke test: the RAG service registers its message handlers.

The RAG service is a RabbitMQ listener (no ASGI app), so we check the handler registry.
"""
from sharedlib.base import BaseHandler
import package.app.handlers.rag_handlers  # noqa: F401


def test_rag_handler_registry_loads():
    BaseHandler.sub_classes.clear()
    BaseHandler.initialize()
    assert {"document_delete", "document_get_all"}.issubset(BaseHandler.sub_classes)
