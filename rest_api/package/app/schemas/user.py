"""
schemas/user.py — User service request/response schemas.
Mirrors Devops_testing pattern:
  - PasswordField from common
  - model_config json_schema_extra examples on every request schema
  - Typed Optional fields on response schemas
  - LoginResponseSchema with user nested
"""
from __future__ import annotations
from typing import Optional
from pydantic import EmailStr, Field
from .common import BaseModel, PasswordField


# ── Request schemas ───────────────────────────────────────────────────────────

class RegisterRequestSchema(BaseModel):
    email: EmailStr
    display_name: str = Field(min_length=2, max_length=100)
    password: PasswordField
    organization_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    invite_token: Optional[str] = Field(default=None, min_length=20, max_length=128)
    captcha_token: Optional[str] = Field(default=None, max_length=2048)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "email": "user@example.com",
                "display_name": "John Doe",
                "password": "Password1!",
            }]
        }
    }


class LoginRequestSchema(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)
    captcha_token: Optional[str] = Field(default=None, max_length=2048)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "email": "user@example.com",
                "password": "Password1!",
            }]
        }
    }


class RefreshRequestSchema(BaseModel):
    refresh_token: str

    model_config = {
        "json_schema_extra": {
            "examples": [{"refresh_token": "<your_refresh_token>"}]
        }
    }


class PasswordResetConfirmSchema(BaseModel):
    code: str
    new_password: PasswordField

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "code": "123456",
                "new_password": "NewPassword1!",
            }]
        }
    }


class UpdateProfileRequestSchema(BaseModel):
    display_name: Optional[str] = Field(default=None, min_length=2, max_length=100)
    avatar_url: Optional[str] = Field(default=None, max_length=500)
    timezone: Optional[str] = Field(default=None, min_length=1, max_length=64)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "display_name": "Jane Doe",
                "avatar_url": "https://example.com/avatar.png",
            }]
        }
    }

class ChangePasswordRequestSchema(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: PasswordField

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "current_password": "OldPassword1!",
                "new_password": "NewPassword1!",
            }]
        }
    }


class UpdateRoleRequestSchema(BaseModel):
    role: str = Field(min_length=1, max_length=50)

    model_config = {
        "json_schema_extra": {
            "examples": [{"role": "ADMIN"}]
        }
    }


# ── Response schemas ──────────────────────────────────────────────────────────

class TokenResponseSchema(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class UserResponseSchema(BaseModel):
    user_id: str
    email: str
    display_name: str
    role: str
    is_active: bool
    auth_version: int = 0
    avatar_url: Optional[str] = None
    tenant_id: Optional[str] = "default"
    timezone: Optional[str] = None
    timezone_source: Optional[str] = "unknown"
    timezone_confirmed: Optional[bool] = False
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class LoginResponseSchema(BaseModel):
    """
    Returned by POST /api/auth/login
    destination=EXCHANGE_USER → user-svc login handler
    """
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserResponseSchema


class RegisterResponseSchema(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserResponseSchema
