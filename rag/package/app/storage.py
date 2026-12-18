"""Original document storage access for the isolated RAG ingestion worker."""
from __future__ import annotations

import logging

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from package.app.settings import settings

logger = logging.getLogger(__name__)


def download_s3_file(s3_key: str) -> bytes:
    if not settings.S3_BUCKET_NAME or not s3_key:
        raise ValueError("Original document is not available in configured S3 storage")
    kwargs: dict = {
        "region_name": settings.AWS_REGION,
        "aws_access_key_id": settings.AWS_ACCESS_KEY_ID or None,
        "aws_secret_access_key": settings.AWS_SECRET_ACCESS_KEY or None,
        "config": Config(
            connect_timeout=10,
            read_timeout=180,
            retries={"mode": "standard", "max_attempts": 3},
        ),
    }
    if settings.AWS_ENDPOINT_URL:
        kwargs["endpoint_url"] = settings.AWS_ENDPOINT_URL
    client = boto3.client("s3", **kwargs)
    try:
        response = client.get_object(Bucket=settings.S3_BUCKET_NAME, Key=s3_key)
        body = response["Body"]
        try:
            data = body.read(settings.MAX_DOCUMENT_SIZE_BYTES + 1)
        finally:
            body.close()
        if len(data) > settings.MAX_DOCUMENT_SIZE_BYTES:
            raise ValueError("Original document exceeds the configured document size limit")
        return data
    except (BotoCoreError, ClientError) as exc:
        logger.exception("RAG could not download original document from S3 key=%s", s3_key)
        raise RuntimeError("Original document could not be retrieved from S3") from exc


def delete_s3_file(s3_key: str) -> None:
    if not settings.S3_BUCKET_NAME or not s3_key:
        return
    kwargs: dict = {
        "region_name": settings.AWS_REGION,
        "aws_access_key_id": settings.AWS_ACCESS_KEY_ID or None,
        "aws_secret_access_key": settings.AWS_SECRET_ACCESS_KEY or None,
        "config": Config(connect_timeout=10, read_timeout=30, retries={"mode": "standard", "max_attempts": 2}),
    }
    if settings.AWS_ENDPOINT_URL:
        kwargs["endpoint_url"] = settings.AWS_ENDPOINT_URL
    try:
        boto3.client("s3", **kwargs).delete_object(Bucket=settings.S3_BUCKET_NAME, Key=s3_key)
    except (BotoCoreError, ClientError):
        logger.warning("RAG could not remove failed document object key=%s", s3_key, exc_info=True)
