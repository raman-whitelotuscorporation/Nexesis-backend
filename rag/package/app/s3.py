"""
rag/s3.py — Thin boto3 wrapper for S3 delete used during document deletion.
If S3_BUCKET_NAME is empty, all operations are no-ops (local/dev mode).
"""
from __future__ import annotations
import logging
import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from package.app.settings import settings
from sharedlib.document_delivery import content_disposition_header

logger = logging.getLogger(__name__)


def _client():
    kwargs: dict = dict(
        region_name=settings.AWS_REGION,
        aws_access_key_id=settings.AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY or None,
    )
    if settings.AWS_ENDPOINT_URL:
        kwargs["endpoint_url"] = settings.AWS_ENDPOINT_URL
    kwargs["config"] = Config(signature_version="s3v4")
    return boto3.client("s3", **kwargs)


def delete_file(s3_key: str) -> None:
    """Delete an object from S3. No-op if S3 not configured or key is empty."""
    if not settings.S3_BUCKET_NAME or not s3_key:
        return
    try:
        _client().delete_object(Bucket=settings.S3_BUCKET_NAME, Key=s3_key)
        logger.info("S3 delete OK: s3://%s/%s", settings.S3_BUCKET_NAME, s3_key)
    except (BotoCoreError, ClientError) as e:
        logger.warning("S3 delete failed key=%s: %s", s3_key, e)


class PresignError(Exception):
    """Raised with a short, user-safe reason when a presigned URL cannot be issued."""

def presigned_view_url(
    s3_key: str,
    filename: str,
    content_type: str | None = None,
    expires: int = 300,
    disposition: str = "inline",
) -> str:
    if not settings.S3_BUCKET_NAME:
        raise PresignError("S3_BUCKET_NAME is not set on the rag service")
    if not s3_key:
        raise PresignError("document has no stored file")
    params = {
        "Bucket": settings.S3_BUCKET_NAME,
        "Key": s3_key,
        "ResponseContentDisposition": content_disposition_header(disposition, filename),
    }
    if content_type:
        params["ResponseContentType"] = content_type
    try:
        return _client().generate_presigned_url("get_object", Params=params, ExpiresIn=expires)
    except Exception as e:
        logger.exception("S3 presign failed key=%s", s3_key)
        raise PresignError(f"could not sign the link ({type(e).__name__})") from e