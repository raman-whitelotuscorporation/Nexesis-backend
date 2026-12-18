"""
api/base.py — Health check and root endpoints.
"""
from fastapi import APIRouter

base_router = APIRouter(tags=["base"])


@base_router.get("/health")
async def health():
    return {"status": "OK", "service": "whitelotus-gateway"}


@base_router.get("/")
async def root():
    return {"msg": "Nexesis Gateway", "status": "OK"}
