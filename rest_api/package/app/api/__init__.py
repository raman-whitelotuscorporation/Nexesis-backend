"""
api/__init__.py — Single import point for ALL routers.
Mirrors reference project pattern: main.py iterates this to include all routers.
"""

from .base    import base_router
from .auth    import auth_router
from .profile import profile_router
from .admin   import admin_router
from .organizations import organization_router
from .chat    import chat_router
from .session import session_router
from .memory import memory_router
from .rag     import rag_router, document_file_router
from .proxy   import proxy_router

__all__ = [
    "base_router",
    "auth_router",
    "profile_router",
    "admin_router",
    "organization_router",
    "chat_router",
    "session_router",
    "memory_router",
    "rag_router",
    "document_file_router",
    "proxy_router",
]
